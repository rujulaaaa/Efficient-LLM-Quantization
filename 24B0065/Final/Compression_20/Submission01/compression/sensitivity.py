"""How much the loss reacts to errors in each output channel (diagonal Fisher).

For a linear layer ``y = W x`` an error ``dW`` changes the loss by about

    0.5 * sum_t sum_r g[t, r]^2 * (dW[r] . x_t)^2,    g = dL / dy,

so each output row ``r`` gets a weight ``F[r] = mean_t g[t, r]^2``. GPTQ already
handles the ``x`` side through the Hessian ``X^T X``; ``F`` is the missing
output side, and it is what makes errors in different layers comparable.

The tied embedding is used twice: as the input table (sensitivity is the
gradient energy at the embedding output, summed over occurrences of the token)
and as the output head (sensitivity is ``mean_t (p[t, v] - y[t, v])^2``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from .checkpoint import CheckpointReader
from .quantize import LANGUAGE_PREFIX

TEXT_PREFIX = "model."


@dataclass
class Sensitivity:
    """Mean squared output gradients per token. Keys are checkpoint tensor names."""

    rows: dict[str, torch.Tensor]  # linear weight name -> [out_features]
    head: torch.Tensor  # [vocab]: mean_t (p - y)^2
    embedding_input: torch.Tensor  # [vocab]: sum over occurrences of |g|^2, per token
    tokens: int

    def save(self, path: Path) -> None:
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: Path) -> "Sensitivity":
        return cls(**torch.load(path))


def build_text_model(source: Path, reader: CheckpointReader, device: str, dtype: torch.dtype):
    """The language model alone, loaded tensor by tensor from the multimodal checkpoint."""
    config = AutoConfig.from_pretrained(source).text_config
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    state = {}
    for name in reader.names:
        if name.startswith(LANGUAGE_PREFIX):
            tensor = reader.get(name)
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.to(dtype)
            state[TEXT_PREFIX + name[len(LANGUAGE_PREFIX) :]] = tensor.to(device)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected:
        raise KeyError(f"Unexpected tensors: {unexpected[:5]}")
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
        missing = [name for name in missing if name != "lm_head.weight"]
    if missing:
        raise KeyError(f"Missing tensors: {missing[:5]}")

    # Non-persistent buffers are not in the checkpoint; rebuild them on device.
    rotary = model.model.rotary_emb
    model.model.rotary_emb = type(rotary)(model.config).to(device)
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise RuntimeError(f"Buffer {name} was not initialised")
    model.requires_grad_(False)
    return model.eval()


def _head_terms(logits: torch.Tensor, labels: torch.Tensor, chunk: int = 256):
    """Cross-entropy sum and ``sum_t (p - y)^2`` per vocabulary entry."""
    loss = logits.new_zeros((), dtype=torch.float32)
    energy = torch.zeros(logits.shape[-1], dtype=torch.float32, device=logits.device)
    for start in range(0, logits.shape[0], chunk):
        part = logits[start : start + chunk].float()
        target = labels[start : start + chunk]
        loss = loss + F.cross_entropy(part, target, reduction="sum")
        with torch.no_grad():
            probs = torch.softmax(part, dim=-1)
            energy += probs.pow(2).sum(0)
            picked = probs.gather(1, target[:, None]).squeeze(1)
            # (p - 1)^2 - p^2 = 1 - 2p for the observed token.
            energy.index_add_(0, target, 1.0 - 2.0 * picked)
    return loss, energy


def measure_sensitivity(
    source: Path,
    reader: CheckpointReader,
    sequences: list[torch.Tensor],
    device: str,
    dtype: torch.dtype = torch.float16,
) -> Sensitivity:
    model = build_text_model(source, reader, device, dtype)
    vocabulary = model.config.vocab_size

    linears = {
        f"{LANGUAGE_PREFIX}{name[len(TEXT_PREFIX):]}.weight": module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.startswith(f"{TEXT_PREFIX}layers.")
    }
    rows = {
        name: torch.zeros(module.out_features, dtype=torch.float64, device=device)
        for name, module in linears.items()
    }

    head = torch.zeros(vocabulary, dtype=torch.float64, device=device)
    embedding_input = torch.zeros(vocabulary, dtype=torch.float64, device=device)
    tokens = 0
    skipped = 0

    embed = model.model.embed_tokens
    pending: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def accumulate(grad: torch.Tensor) -> None:
            pending[name] = pending.get(name, 0) + grad.reshape(-1, grad.shape[-1]).double().pow(2).sum(0)

        def hook(_module, _inputs, output):
            if output.requires_grad:
                output.register_hook(accumulate)

        return hook

    handles = [module.register_forward_hook(make_hook(n)) for n, module in linears.items()]

    max_len = max(sequence.shape[1] for sequence in sequences)
    for index, sequence in enumerate(sequences):
        finite = False
        while not finite:
            ids = sequence[:, :max_len].to(device)
            labels = ids[0, 1:]
            try:
                # fp16 backward can overflow; retry the sample with a smaller loss scale.
                for scale in (1.0, 1 / 16, 1 / 256, 1 / 4096):
                    pending.clear()
                    inputs = embed(ids).detach().requires_grad_(True)
                    logits = model(inputs_embeds=inputs, use_cache=False).logits[0, :-1]
                    loss, head_energy = _head_terms(logits, labels)
                    del logits
                    (loss * scale).backward()
                    grad = inputs.grad[0, :-1].double() / scale
                    finite = bool(torch.isfinite(loss)) and bool(torch.isfinite(grad).all()) and all(
                        bool(torch.isfinite(value).all()) for value in pending.values()
                    )
                    if finite:
                        break
                break
            except torch.OutOfMemoryError:
                pending.clear()
                inputs = logits = loss = None
                torch.cuda.empty_cache()
                if max_len <= 128:
                    raise
                max_len //= 2
                print(f"[sensitivity] out of memory; sequences cut to {max_len} tokens", flush=True)
        if not finite:
            skipped += 1
            continue
        for name, value in pending.items():
            rows[name] += value / scale**2
        head += head_energy.double()
        embedding_input.index_add_(0, ids[0, :-1], grad.pow(2).sum(-1))
        tokens += labels.numel()
        if (index + 1) % 8 == 0:
            print(f"[sensitivity] {index + 1}/{len(sequences)} sequences", flush=True)

    for handle in handles:
        handle.remove()
    if tokens == 0:
        raise RuntimeError("Every sensitivity sample produced non-finite gradients")
    if skipped:
        print(f"[sensitivity] skipped {skipped} samples with non-finite gradients", flush=True)

    result = Sensitivity(
        rows={name: (value / tokens).float().cpu() for name, value in rows.items()},
        head=(head / tokens).float().cpu(),
        embedding_input=(embedding_input / tokens).float().cpu(),
        tokens=tokens,
    )
    del model
    torch.cuda.empty_cache()
    return result
