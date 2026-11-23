"""End-to-end tuning of step sizes and norms by distillation (no extra bytes).

A coded row decodes to ``W[r] = step[r] * B[r]`` where ``B`` is fixed by the
integer codes, so every row's step is a free, already stored parameter that
scales the row's output. The same holds for each vocabulary row of the tied
embedding (it scales both the input vector and the output logit). Together
with the RMSNorm weights these are trained to match the base model's
next-token distribution, with the integer codes frozen. Only the stored step
values change, so the checkpoint size does not.

Teacher distributions are computed first and kept as top-k log-probabilities
plus the remaining tail mass, so teacher and student never need to share a GPU.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM

from decompression.dequantize import decode_tensor

from .quantize import EMBEDDING_NAME, LANGUAGE_PREFIX
from .sensitivity import TEXT_PREFIX, build_text_model


@dataclass(frozen=True)
class TuneOptions:
    steps: int
    lr_scale: float
    lr_norm: float
    top_k: int
    position_chunk: int = 256


class _DictHandle:
    """Lets ``decode_tensor`` read from the in-memory output dictionary."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.tensors[name]


def _is_norm(name: str) -> bool:
    return name.endswith("norm.weight") and "conv" not in name


@torch.no_grad()
def teacher_targets(source, reader, sequences, device, top_k, chunk):
    """Top-k teacher log-probs and log tail mass for every predicted position."""
    model = build_text_model(source, reader, device, torch.float16)
    targets = []
    for sequence in sequences:
        hidden = model.model(input_ids=sequence.to(device), use_cache=False).last_hidden_state[0, :-1]
        indices, values, tails = [], [], []
        for start in range(0, hidden.shape[0], chunk):
            logits = model.lm_head(hidden[start : start + chunk]).float()
            logp = logits.log_softmax(-1)
            top = logp.topk(top_k, dim=-1)
            mass = top.values.exp().sum(-1).clamp_max(1 - 1e-6)
            indices.append(top.indices.to(torch.int32).cpu())
            values.append(top.values.cpu())
            tails.append(torch.log1p(-mass).cpu())
        targets.append((torch.cat(indices), torch.cat(values), torch.cat(tails)))
    del model
    torch.cuda.empty_cache()
    return targets


def _student(source, tensors: dict[str, torch.Tensor], entries: dict, device: str):
    """Text model built from the coded checkpoint as it currently stands."""
    config = AutoConfig.from_pretrained(source).text_config
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float16)
    handle = _DictHandle(tensors)
    state = {}
    for name, entry in entries.items():
        if not name.startswith(LANGUAGE_PREFIX):
            continue
        if entry["kind"] == "coded":
            tensor = decode_tensor(handle, name, entry["shape"], torch.float16)
        else:
            tensor = tensors[name]
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.to(torch.float16)
        state[TEXT_PREFIX + name[len(LANGUAGE_PREFIX) :]] = tensor.to(device)
    model.load_state_dict(state, strict=False, assign=True)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.model.rotary_emb = type(model.model.rotary_emb)(model.config).to(device)
    model.requires_grad_(False)
    return model


def _sparse_kl(student_logits, indices, values, tails):
    """KL between teacher and student over the top-k tokens plus one tail bucket."""
    logq = student_logits.log_softmax(-1)
    picked = logq.gather(1, indices.long())
    tail_q = torch.log1p(-picked.exp().sum(-1).clamp_max(1 - 1e-6))
    p = values.exp()
    kl = (p * (values - picked)).sum(-1) + tails.exp() * (tails - tail_q)
    return kl.sum()


def _chunk_loss(hidden, head_weight, vocab_scale, indices, values, tails):
    logits = (F.linear(hidden, head_weight).float() * vocab_scale)
    return _sparse_kl(logits, indices, values, tails)


def _training_loss(model, vocab_scale, sequence, target, max_len, chunk, device):
    ids = sequence[:, :max_len].to(device)
    count = ids.shape[1] - 1
    indices, values, tails = (t[:count].to(device) for t in target)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
    loss = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, count, chunk):
        end = start + chunk
        # Recomputed in backward so only one chunk of logits is alive at a time.
        loss = loss + checkpoint(
            _chunk_loss, hidden[start:end], model.lm_head.weight, vocab_scale,
            indices[start:end], values[start:end], tails[start:end], use_reentrant=False,
        )
    return loss / count


def tune_scales(source, reader, output, entries, sequences, options: TuneOptions, device: str, log):
    """Train row scales and norms; writes the results back into ``output``."""
    started = time.time()
    targets = teacher_targets(source, reader, sequences, device, options.top_k, options.position_chunk)
    log(f"[tune] teacher targets for {len(sequences)} sequences ({time.time() - started:.0f}s)")

    model = _student(source, output, entries, device)
    log(f"[tune] student built ({time.time() - started:.0f}s)")

    # Per-row output scales on every coded linear, and one per vocabulary row.
    scales: dict[str, nn.Parameter] = {}
    hooks = []
    modules = dict(model.named_modules())
    for name, entry in entries.items():
        if entry["kind"] != "coded" or name == EMBEDDING_NAME:
            continue
        module_name = TEXT_PREFIX + name[len(LANGUAGE_PREFIX) : -len(".weight")]
        module = modules[module_name]
        scale = nn.Parameter(torch.ones(module.out_features, device=device))
        scales[name] = scale

        def hook(_module, _inputs, out, scale=scale):
            return (out.float() * scale).to(out.dtype)

        hooks.append(module.register_forward_hook(hook))

    vocab_scale = nn.Parameter(torch.ones(model.config.vocab_size, device=device))
    scales[EMBEDDING_NAME] = vocab_scale
    hooks.append(model.model.embed_tokens.register_forward_hook(
        lambda _m, inputs, out: (out.float() * vocab_scale[inputs[0]][..., None]).to(out.dtype)
    ))

    norms = {
        name: param for name, param in model.named_parameters() if _is_norm(name)
    }
    masters = {name: param.detach().float().clone().requires_grad_(True) for name, param in norms.items()}
    for param in norms.values():
        param.requires_grad_(True)

    optimizer = torch.optim.Adam([
        {"params": list(scales.values()), "lr": options.lr_scale},
        {"params": list(masters.values()), "lr": options.lr_norm},
    ])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, options.steps) / options.steps))
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    loss_scale = 64.0
    good_steps = 0
    running = None
    max_len = max(sequence.shape[1] for sequence in sequences)
    for step in range(options.steps):
        index = step % len(sequences)
        try:
            loss = _training_loss(model, vocab_scale, sequences[index], targets[index], max_len,
                                  options.position_chunk, device)
            (loss * loss_scale).backward()
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            for param in norms.values():
                param.grad = None
            loss = None
            torch.cuda.empty_cache()
            if max_len <= 128:
                raise
            max_len //= 2
            log(f"[tune] out of memory; sequences cut to {max_len} tokens")
            continue

        finite = all(
            p.grad is None or torch.isfinite(p.grad).all() for p in list(scales.values()) + list(norms.values())
        )
        if finite:
            for name, param in norms.items():
                masters[name].grad = None if param.grad is None else param.grad.float() / loss_scale
            for param in scales.values():
                if param.grad is not None:
                    param.grad /= loss_scale
            optimizer.step()
            for name, param in norms.items():
                param.data.copy_(masters[name].data.to(param.dtype))
            good_steps += 1
            if good_steps % 50 == 0:
                loss_scale = min(loss_scale * 2, 1024.0)
        else:
            loss_scale /= 2
            good_steps = 0
        optimizer.zero_grad(set_to_none=True)
        for param in norms.values():
            param.grad = None
        schedule.step()

        value = loss.item()
        running = value if running is None else 0.95 * running + 0.05 * value
        if (step + 1) % 25 == 0 or step == 0:
            log(f"[tune] step {step + 1}/{options.steps} kl={value:.4f} avg={running:.4f} "
                f"scale={loss_scale:.0f} ({time.time() - started:.0f}s)")

    for hook in hooks:
        hook.remove()

    # Fold the learned scales into the stored steps; store tuned norms as float16.
    with torch.no_grad():
        for name, scale in scales.items():
            step_name = f"{name}.step"
            tuned = output[step_name].float() * scale.detach().float().cpu()
            output[step_name] = tuned.to(torch.float16).clamp_min(2.0**-24)
        for name, param in norms.items():
            stored = LANGUAGE_PREFIX + name[len(TEXT_PREFIX) :]
            output[stored] = param.detach().to(torch.float16).cpu().contiguous()
    del model
    torch.cuda.empty_cache()
    log(f"[tune] done ({time.time() - started:.0f}s)")
