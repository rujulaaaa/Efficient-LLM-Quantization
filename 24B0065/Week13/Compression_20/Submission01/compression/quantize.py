"""Weight quantization: bit plan, rotation, codebooks, GPTQ, and bit packing.

Weights are stored as ``w = scale[group] * codebook[code]`` in a rotated basis.

* Rotation: a block Hadamard transform with random signs along the input
  dimension (QuIP, Chee et al. 2023; QuaRot, Ashkboos et al. 2024) removes
  outlier columns and leaves each group close to Gaussian.
* Codebook: Lloyd-Max levels for a unit Gaussian, shared by every tensor, which
  is the optimal scalar grid for that distribution.
* GPTQ (Frantar et al., ICLR 2023) with activation ordering and scales fixed
  before the column sweep, so a group's scale does not depend on column order.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

LANGUAGE_PREFIX = "model.language_model."
EMBEDDING_NAME = f"{LANGUAGE_PREFIX}embed_tokens.weight"
LANGUAGE_LAYER_PREFIX = f"{LANGUAGE_PREFIX}layers."
AUXILIARY_PREFIXES = ("model.visual.", "mtp.")

# Per-head gate projections are tiny and feed the DeltaNet decay directly.
KEEP_SUBSTRINGS = ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "pos_embed")

# Smallest positive float16 value; keeps all-zero groups from dividing by zero.
MIN_SCALE = 2.0**-24

SIGN_SEED = 6013
SCALE_CANDIDATES = torch.linspace(0.6, 1.4, 17).tolist()
ROW_CHUNK = 8192


@dataclass(frozen=True)
class QuantSpec:
    """One storage format. ``group_size`` is the columns sharing a scale."""

    bits: int
    group_size: int
    rotation_block: int = 0


@dataclass(frozen=True)
class QuantPlan:
    """Bit widths for each part of the checkpoint.

    ``high_bit_rule`` is a regular expression over tensor names. Language
    tensors that match use ``high_bits``, the rest use ``language_bits``.
    ``auxiliary_bits`` of 0 leaves the vision tower and MTP head out of the
    checkpoint; they are restored as zeros so the tensor layout stays complete.
    """

    language_bits: int = 3
    high_bits: int = 4
    high_bit_rule: str = r"mlp\.down_proj|self_attn|linear_attn\.out_proj"
    embedding_bits: int = 3
    embedding_hot_bits: int = 6
    embedding_hot_rows: int = 16384
    auxiliary_bits: int = 0
    group_size: int = 128
    rotation_block: int = 512

    def is_dropped(self, name: str) -> bool:
        return self.auxiliary_bits == 0 and name.startswith(AUXILIARY_PREFIXES)

    def spec_for(self, name: str, shape: tuple[int, ...] | list[int]) -> QuantSpec | None:
        """Return the format for tensor ``name``, or ``None`` to store it as is."""
        if len(shape) != 2 or not name.endswith(".weight"):
            return None
        if any(part in name for part in KEEP_SUBSTRINGS):
            return None

        if name == EMBEDDING_NAME:
            bits = self.embedding_bits
        elif name.startswith(LANGUAGE_LAYER_PREFIX):
            high = self.high_bit_rule and re.search(self.high_bit_rule, name)
            bits = self.high_bits if high else self.language_bits
        elif name.startswith(AUXILIARY_PREFIXES):
            bits = self.auxiliary_bits
        else:
            return None

        columns = shape[1]
        values_per_word, _ = word_layout(bits)
        block = self.rotation_block
        if columns % self.group_size or columns % values_per_word:
            return None
        return QuantSpec(bits, self.group_size, block if columns % max(block, 1) == 0 else 0)


def word_layout(bits: int) -> tuple[int, int]:
    """Return ``(values, bytes)`` of the smallest whole-byte word for ``bits``."""
    for num_bytes in (1, 2, 3):
        if (num_bytes * 8) % bits == 0:
            return num_bytes * 8 // bits, num_bytes
    raise ValueError(f"Unsupported bit width: {bits}")


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned codes ``[rows, cols]`` into ``uint8`` ``[rows, cols*bits/8]``."""
    rows, columns = codes.shape
    values_per_word, bytes_per_word = word_layout(bits)
    values = codes.to(torch.int32).reshape(rows, -1, values_per_word)

    word = torch.zeros_like(values[..., 0])
    for position in range(values_per_word):
        word |= values[..., position] << (position * bits)

    packed = [(word >> (8 * index)) & 0xFF for index in range(bytes_per_word)]
    packed = torch.stack(packed, dim=-1).to(torch.uint8)
    return packed.reshape(rows, columns * bits // 8).contiguous()


def gaussian_codebook(bits: int) -> torch.Tensor:
    """Lloyd-Max levels for a unit Gaussian, ascending, as float32."""
    grid = torch.linspace(-7.0, 7.0, 1 << 20, dtype=torch.float64)
    density = torch.exp(-0.5 * grid**2)
    levels = torch.linspace(-2.5, 2.5, 2**bits, dtype=torch.float64)
    for _ in range(300):
        bounds = (levels[1:] + levels[:-1]) / 2
        cell = torch.bucketize(grid, bounds)
        mass = torch.zeros_like(levels).index_add_(0, cell, density)
        moment = torch.zeros_like(levels).index_add_(0, cell, density * grid)
        levels = moment / mass
    levels = (levels - levels.flip(0)) / 2  # exact symmetry
    return levels.float()


_CODEBOOKS: dict[int, torch.Tensor] = {}


def codebook(bits: int, device: torch.device | str = "cpu") -> torch.Tensor:
    if bits not in _CODEBOOKS:
        _CODEBOOKS[bits] = gaussian_codebook(bits)
    return _CODEBOOKS[bits].to(device)


def nearest_code(normalized: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Index of the closest codebook level for each value."""
    return torch.bucketize(normalized, (levels[1:] + levels[:-1]) / 2)


def rotation_signs(columns: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SIGN_SEED + columns)
    return (torch.randint(0, 2, (columns,), generator=generator) * 2 - 1).to(torch.int8)


def hadamard_matrix(size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix; ``size`` must be a power of two."""
    if size & (size - 1):
        raise ValueError(f"Hadamard size must be a power of two, got {size}")
    matrix = torch.ones(1, 1, dtype=torch.float32, device=device)
    while matrix.shape[0] < size:
        matrix = torch.cat(
            [torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0
        )
    return matrix / math.sqrt(size)


def _block_hadamard(tensor: torch.Tensor, block: int) -> torch.Tensor:
    rows, columns = tensor.shape
    matrix = hadamard_matrix(block, tensor.device)
    return (tensor.reshape(rows, columns // block, block) @ matrix).reshape(rows, columns)


def rotate(weight: torch.Tensor, block: int) -> torch.Tensor:
    """Return ``W R`` for ``R = diag(signs) blockdiag(H)``."""
    if not block:
        return weight
    signs = rotation_signs(weight.shape[1]).to(weight.device, torch.float32)
    return _block_hadamard(weight * signs, block)


def unrotate(rotated: torch.Tensor, block: int) -> torch.Tensor:
    """Return ``W`` from ``W R``."""
    if not block:
        return rotated
    signs = rotation_signs(rotated.shape[1]).to(rotated.device, torch.float32)
    return _block_hadamard(rotated, block) * signs


def rotate_hessian(hessian: torch.Tensor, block: int) -> torch.Tensor:
    """Return ``R^T H R``, the Hessian seen by the rotated weight."""
    if not block:
        return hessian
    return rotate(rotate(hessian, block).T.contiguous(), block)


def search_scales(weight: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Per-group float16 scale with the lowest squared error on the codebook."""
    rows, columns = weight.shape
    levels = codebook(spec.bits, weight.device)
    output = torch.empty(rows, columns // spec.group_size, dtype=torch.float16, device=weight.device)

    for start in range(0, rows, ROW_CHUNK):
        groups = weight[start : start + ROW_CHUNK].float()
        groups = groups.reshape(groups.shape[0], -1, spec.group_size)
        base = groups.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(MIN_SCALE)

        best_error = torch.full_like(base, float("inf"))
        best_scale = base.clone()
        for factor in SCALE_CANDIDATES:
            scale = base * factor
            restored = levels[nearest_code(groups / scale, levels)] * scale
            error = (groups - restored).pow(2).sum(dim=-1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_scale = torch.where(better, scale, best_scale)
        output[start : start + ROW_CHUNK] = best_scale.squeeze(-1).to(torch.float16)
    return output.clamp_min(MIN_SCALE)


def expand_scales(scales: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    return scales.float().repeat_interleave(spec.group_size, dim=1)


def reconstruct(codes: torch.Tensor, scales: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Dequantized float32 weight in the original basis."""
    levels = codebook(spec.bits, codes.device)
    rotated = levels[codes.long()] * expand_scales(scales, spec)
    return unrotate(rotated, spec.rotation_block)


def rtn_quantize(weight: torch.Tensor, spec: QuantSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest. Returns uint8 codes and float16 scales."""
    work = rotate(weight.float(), spec.rotation_block)
    scales = search_scales(work, spec)
    levels = codebook(spec.bits, work.device)
    codes = nearest_code(work / expand_scales(scales, spec), levels)
    return codes.to(torch.uint8), scales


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


def prepare_hessian(
    hessian: torch.Tensor, block: int, damping: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the column order and factored inverse for a rotated Hessian."""
    hessian = hessian.clone()
    index = torch.arange(hessian.shape[0], device=hessian.device)
    # Inputs never seen in calibration get a unit diagonal. Their weights stay
    # (and are rounded normally) because other prompts may activate them.
    dead = hessian.diagonal() == 0
    hessian[index[dead], index[dead]] = 1.0

    hessian = rotate_hessian(hessian, block)
    order = torch.argsort(hessian.diagonal(), descending=True)
    return order, _inverse_cholesky(hessian[order][:, order], damping)


def gptq_sweep(
    rotated: torch.Tensor,
    spec: QuantSpec,
    order: torch.Tensor,
    inverse: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an already rotated weight. Returns uint8 codes and scales."""
    columns = rotated.shape[1]
    scales = search_scales(rotated, spec)
    levels = codebook(spec.bits, rotated.device)
    bounds = (levels[1:] + levels[:-1]) / 2

    work = rotated[:, order].clone()
    column_scales = expand_scales(scales, spec)[:, order]
    codes = torch.zeros(work.shape, dtype=torch.uint8, device=work.device)

    for start in range(0, columns, block_size):
        end = min(start + block_size, columns)
        block = work[:, start:end].clone()
        block_inverse = inverse[start:end, start:end]
        errors = torch.zeros_like(block)

        for column in range(end - start):
            values = block[:, column]
            step = column_scales[:, start + column]
            code = torch.bucketize(values / step, bounds)
            codes[:, start + column] = code.to(torch.uint8)

            error = (values - levels[code] * step) / block_inverse[column, column]
            block[:, column:] -= error[:, None] * block_inverse[column, column:][None, :]
            errors[:, column] = error

        work[:, end:] -= errors @ inverse[start:end, end:]

    restored = torch.empty_like(codes)
    restored[:, order] = codes
    return restored, scales


def gptq_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    spec: QuantSpec,
    damping: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight [rows, cols]`` given ``hessian = sum(x x^T) [cols, cols]``.

    Returns uint8 codes and float16 scales, both in the rotated basis.
    """
    order, inverse = prepare_hessian(hessian, spec.rotation_block, damping)
    return gptq_sweep(rotate(weight.float(), spec.rotation_block), spec, order, inverse)
