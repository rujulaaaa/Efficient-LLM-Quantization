"""Track 1 / 10% submission: global one-shot unstructured magnitude pruning.

Method (see SCOPE.md for full derivation):
  - Prune only attention linears (q/k/v/o_proj) and MLP linears
    (gate/up/down_proj) -- 90.32% of total params. embed_tokens/lm_head
    (tied) and norm weights are left untouched.
  - A single global magnitude threshold is found (via binary search, since
    the ~3.6B pooled weights are too large for torch.quantile/sort) so that
    exactly `sparsity` fraction of the *scoped* weights are zeroed.
  - Pruned tensors are stored as a 1-bit-per-element keep-mask
    (numpy.packbits) plus the surviving bf16 values, which is what actually
    realizes a memory reduction on disk (zeroing alone does not).
  - Default `sparsity=0.1732` is the within-scope sparsity computed in
    SCOPE.md to hit a true ~10% reduction in total checkpoint bytes, after
    accounting for the bitmask's own storage overhead.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM

# Within-scope sparsity required for a ~10% *total* checkpoint size
# reduction -- derived in SCOPE.md (accounts for scope dilution + bitmask
# storage overhead). Not simply 0.10.
DEFAULT_SPARSITY = 0.1732

_PRUNABLE_RE = re.compile(
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
)


def _is_prunable(name: str) -> bool:
    """Attention/MLP linear weights only -- see SCOPE.md for justification."""
    return bool(_PRUNABLE_RE.search(name))


def _find_global_threshold(tensors: list[torch.Tensor], sparsity: float) -> float:
    """Binary-search a magnitude threshold hitting `sparsity` over pooled tensors.

    Pooling ~3.6B elements to sort directly (e.g. torch.quantile) is not
    feasible; instead binary-search the threshold value itself, counting
    elements below it on the fly per tensor.
    """
    total = sum(t.numel() for t in tensors)
    target_pruned = round(total * sparsity)
    if target_pruned <= 0:
        return -1.0  # prune nothing

    lo = 0.0
    hi = max(t.abs().max().item() for t in tensors)

    for _ in range(40):
        mid = (lo + hi) / 2
        pruned_count = sum(int((t.abs() < mid).sum().item()) for t in tensors)
        if pruned_count < target_pruned:
            lo = mid
        else:
            hi = mid
    return hi


def _pack_sparse(tensor: torch.Tensor, threshold: float) -> dict[str, Any]:
    """Encode a pruned tensor as a bit-packed keep-mask + surviving values."""
    flat = tensor.reshape(-1)
    keep_mask = (flat.abs() >= threshold).cpu().numpy()
    packed_mask = np.packbits(keep_mask)
    values = flat[torch.from_numpy(keep_mask)].to(torch.bfloat16).cpu().contiguous()
    return {
        "__sparse__": True,
        "shape": tuple(tensor.shape),
        "dtype": "bfloat16",
        "packed_mask": torch.from_numpy(packed_mask),
        "values": values,
    }


def _unpack_sparse(entry: dict[str, Any]) -> torch.Tensor:
    shape = entry["shape"]
    numel = 1
    for d in shape:
        numel *= d
    keep_mask = np.unpackbits(entry["packed_mask"].numpy())[:numel].astype(bool)
    out = torch.zeros(numel, dtype=torch.bfloat16)
    out[torch.from_numpy(keep_mask)] = entry["values"]
    return out.reshape(shape)


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str,
    sparsity: float = DEFAULT_SPARSITY,
) -> None:
    """Prune `model_name` via global magnitude thresholding and save it sparse.

    Parameters
    ----------
    model_name:
        HF model id or local path (e.g. ``Qwen/Qwen3-4B-Instruct-2507``).
    output_path:
        Where to write the compressed checkpoint (``torch.save`` file).
    sparsity:
        Fraction of *scoped* (attn+mlp linear) weights to zero out via a
        single global magnitude threshold. See SCOPE.md for how this maps
        to overall checkpoint size reduction.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    state_dict = model.state_dict()

    prunable_names = [n for n in state_dict if _is_prunable(n)]
    threshold = _find_global_threshold([state_dict[n] for n in prunable_names], sparsity)

    compressed: dict[str, Any] = {}
    for name, tensor in state_dict.items():
        if name in prunable_names:
            compressed[name] = _pack_sparse(tensor, threshold)
        else:
            compressed[name] = tensor.detach().cpu().contiguous()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "sparsity": sparsity,
            "threshold": threshold,
            "prunable_pattern": _PRUNABLE_RE.pattern,
            "state_dict": compressed,
        },
        out,
    )

    del model, state_dict, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Restore a pruned checkpoint from `convert_from_hf_checkpoint` to dense bf16."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    compressed = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    original = model.state_dict()

    restored: dict[str, torch.Tensor] = {}
    for name, orig_tensor in original.items():
        if name not in compressed:
            restored[name] = torch.zeros_like(orig_tensor)
            continue
        entry = compressed[name]
        if isinstance(entry, dict) and entry.get("__sparse__"):
            restored[name] = _unpack_sparse(entry).to(dtype=orig_tensor.dtype)
        else:
            restored[name] = entry.to(dtype=orig_tensor.dtype)

    model.load_state_dict(restored, strict=True)

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    del model, original, restored, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
