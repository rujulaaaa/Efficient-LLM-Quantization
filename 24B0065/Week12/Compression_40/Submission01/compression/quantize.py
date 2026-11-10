"""Weight quantization: bit plan, round-to-nearest, GPTQ, and bit packing.

GPTQ follows Frantar et al., "GPTQ: Accurate Post-Training Quantization for
Generative Pre-trained Transformers" (ICLR 2023), with activation ordering and
scales fixed before the column sweep ("static groups"), so a group's scale does
not depend on the order columns are processed in.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

LANGUAGE_PREFIX = "model.language_model."
EMBEDDING_NAME = f"{LANGUAGE_PREFIX}embed_tokens.weight"
LANGUAGE_LAYER_PREFIX = f"{LANGUAGE_PREFIX}layers."

# Per-head gate projections are tiny and feed the DeltaNet decay directly.
KEEP_SUBSTRINGS = ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "pos_embed")

# Smallest positive float16 value; keeps all-zero groups from dividing by zero.
MIN_SCALE = 2.0**-24


@dataclass(frozen=True)
class QuantSpec:
    """Symmetric integer format. ``group_size`` is the columns sharing a scale."""

    bits: int
    group_size: int

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1


@dataclass(frozen=True)
class QuantPlan:
    """Bit widths for each part of the checkpoint."""

    language_bits: int = 6
    embedding_bits: int = 8
    auxiliary_bits: int = 4
    group_size: int = 128

    def spec_for(self, name: str, shape: tuple[int, ...] | list[int]) -> QuantSpec | None:
        """Return the format for tensor ``name``, or ``None`` to store it as is."""
        if len(shape) != 2 or not name.endswith(".weight"):
            return None
        if any(part in name for part in KEEP_SUBSTRINGS):
            return None

        columns = shape[1]
        if name == EMBEDDING_NAME:
            spec = QuantSpec(self.embedding_bits, columns)  # one scale per row
        elif name.startswith(LANGUAGE_LAYER_PREFIX):
            spec = QuantSpec(self.language_bits, self.group_size)
        elif name.startswith(("model.visual.", "mtp.")):
            spec = QuantSpec(self.auxiliary_bits, self.group_size)
        else:
            return None

        values_per_word, _ = word_layout(spec.bits)
        if columns % spec.group_size or columns % values_per_word:
            return None
        return spec


def word_layout(bits: int) -> tuple[int, int]:
    """Return ``(values, bytes)`` of the smallest whole-byte word for ``bits``."""
    for num_bytes in (1, 2, 3):
        if (num_bytes * 8) % bits == 0:
            return num_bytes * 8 // bits, num_bytes
    raise ValueError(f"Unsupported bit width: {bits}")


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed codes ``[rows, cols]`` into ``uint8`` ``[rows, cols*bits/8]``."""
    rows, columns = codes.shape
    values_per_word, bytes_per_word = word_layout(bits)
    biased = (codes.to(torch.int32) + 2 ** (bits - 1)).reshape(rows, -1, values_per_word)

    word = torch.zeros_like(biased[..., 0])
    for position in range(values_per_word):
        word |= biased[..., position] << (position * bits)

    packed = [(word >> (8 * index)) & 0xFF for index in range(bytes_per_word)]
    packed = torch.stack(packed, dim=-1).to(torch.uint8)
    return packed.reshape(rows, columns * bits // 8).contiguous()


def group_scales(weight: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Absmax scale per group as float16 ``[rows, cols/group_size]``."""
    rows, columns = weight.shape
    groups = weight.float().reshape(rows, columns // spec.group_size, spec.group_size)
    scales = groups.abs().amax(dim=-1) / spec.qmax
    return scales.clamp_min(MIN_SCALE).to(torch.float16)


def expand_scales(scales: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    return scales.float().repeat_interleave(spec.group_size, dim=1)


def reconstruct(codes: torch.Tensor, scales: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Dequantized float32 weight, used to feed later layers during calibration."""
    return codes.float() * expand_scales(scales, spec)


def rtn_quantize(weight: torch.Tensor, spec: QuantSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest. Returns int8 codes and float16 scales."""
    weight = weight.float()
    scales = group_scales(weight, spec)
    codes = torch.round(weight / expand_scales(scales, spec))
    return codes.clamp_(-spec.qmax, spec.qmax).to(torch.int8), scales


def _inverse_cholesky(hessian: torch.Tensor, damping: float) -> torch.Tensor:
    """Upper Cholesky factor of ``H^-1``, raising damping until H is definite."""
    mean_diagonal = hessian.diagonal().mean()
    identity_index = torch.arange(hessian.shape[0], device=hessian.device)

    for _ in range(6):
        damped = hessian.clone()
        damped[identity_index, identity_index] += damping * mean_diagonal
        factor, info = torch.linalg.cholesky_ex(damped)
        if int(info) == 0:
            inverse = torch.cholesky_inverse(factor)
            factor, info = torch.linalg.cholesky_ex(inverse, upper=True)
            if int(info) == 0:
                return factor
        damping *= 10.0
    raise RuntimeError("Hessian is not positive definite even after damping")


def gptq_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    spec: QuantSpec,
    damping: float = 0.01,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight [rows, cols]`` given ``hessian = sum(x x^T) [cols, cols]``.

    Returns int8 codes and float16 scales in the original column order.
    """
    weight = weight.float()
    columns = weight.shape[1]
    scales = group_scales(weight, spec)

    hessian = hessian.clone()
    index = torch.arange(columns, device=hessian.device)
    # Inputs never seen in calibration get a unit diagonal. Their weights stay
    # (and are rounded normally) because other prompts may activate them.
    dead = hessian.diagonal() == 0
    hessian[index[dead], index[dead]] = 1.0

    order = torch.argsort(hessian.diagonal(), descending=True)
    work = weight[:, order].clone()
    column_scales = expand_scales(scales, spec)[:, order]
    inverse = _inverse_cholesky(hessian[order][:, order], damping)
    del hessian

    codes = torch.zeros_like(work)
    for start in range(0, columns, block_size):
        end = min(start + block_size, columns)
        block = work[:, start:end].clone()
        block_inverse = inverse[start:end, start:end]
        errors = torch.zeros_like(block)

        for column in range(end - start):
            values = block[:, column]
            step = column_scales[:, start + column]
            code = torch.round(values / step).clamp_(-spec.qmax, spec.qmax)
            codes[:, start + column] = code

            error = (values - code * step) / block_inverse[column, column]
            block[:, column:] -= error[:, None] * block_inverse[column, column:][None, :]
            errors[:, column] = error

        work[:, end:] -= errors @ inverse[start:end, end:]

    restored = torch.empty_like(codes)
    restored[:, order] = codes
    return restored.to(torch.int8), scales
