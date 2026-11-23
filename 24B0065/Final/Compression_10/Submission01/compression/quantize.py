"""Uniform scalar quantization with GPTQ in a Hadamard-rotated basis.

Every quantized row ``r`` stores one step size ``step[r]`` and one
reconstruction offset ``rho[r]``. An integer code ``q`` decodes to

    sign(q) * max(|q| - rho[r], 0) * step[r]

which is a uniform grid whose non-zero levels are pulled towards zero by
``rho``. For a zero-mean bell-shaped row this puts each level near the
centroid of its cell, and it widens the cell of zero (a dead zone).

There are no group scales and no fixed bit width: the codes are entropy coded
afterwards, so rows with small values automatically cost fewer bits, and the
rate of each row is set only by its step size.
"""

from __future__ import annotations

import math

import torch

LANGUAGE_PREFIX = "model.language_model."
EMBEDDING_NAME = f"{LANGUAGE_PREFIX}embed_tokens.weight"
LANGUAGE_LAYER_PREFIX = f"{LANGUAGE_PREFIX}layers."
AUXILIARY_PREFIXES = ("model.visual.", "mtp.")

# Per-head gate projections are tiny and feed the DeltaNet decay directly.
KEEP_SUBSTRINGS = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")

SIGN_SEED = 6013
MAX_ROTATION_BLOCK = 4096
RHO_DENOMINATOR = 512  # rho is stored as uint8 / 512, so 0 <= rho < 0.5


def is_dropped(name: str) -> bool:
    """Vision tower and MTP head: unused for text generation, restored as zeros."""
    return name.startswith(AUXILIARY_PREFIXES)


def is_quantized(name: str, shape: list[int]) -> bool:
    """Language-model matrices that go through the quantizer."""
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    if any(part in name for part in KEEP_SUBSTRINGS):
        return False
    return name == EMBEDDING_NAME or name.startswith(LANGUAGE_LAYER_PREFIX)


# --------------------------------------------------------------------------
# Rotation
# --------------------------------------------------------------------------


def rotation_block(columns: int) -> int:
    """Largest power of two that divides ``columns``, capped."""
    block = columns & -columns
    return min(block, MAX_ROTATION_BLOCK)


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


def rotate(weight: torch.Tensor) -> torch.Tensor:
    """Return ``W R`` with ``R = diag(signs) blockdiag(H)`` (orthogonal)."""
    columns = weight.shape[1]
    signs = rotation_signs(columns).to(weight.device, torch.float32)
    return _block_hadamard(weight.float() * signs, rotation_block(columns))


def unrotate(rotated: torch.Tensor) -> torch.Tensor:
    """Return ``W`` from ``W R``."""
    columns = rotated.shape[1]
    signs = rotation_signs(columns).to(rotated.device, torch.float32)
    return _block_hadamard(rotated.float(), rotation_block(columns)) * signs


def rotate_hessian(hessian: torch.Tensor) -> torch.Tensor:
    """Return ``R^T H R``, the Hessian seen by the rotated weight."""
    return rotate(rotate(hessian).T.contiguous())


# --------------------------------------------------------------------------
# Scalar quantizer
# --------------------------------------------------------------------------


def centroid_offset(spread: torch.Tensor) -> torch.Tensor:
    """Reconstruction offset for a zero-mean Gaussian row.

    ``spread`` is the row's standard deviation divided by its step size. The
    result is how far (in steps) the centroid of the first non-zero cell
    ``[0.5, 1.5)`` lies below its midpoint 1. It is close to 0 for fine steps
    and approaches 0.5 for coarse ones.
    """
    spread = spread.double().clamp_min(1e-6)
    normal = torch.distributions.Normal(0.0, 1.0)
    low, high = 0.5 / spread, 1.5 / spread
    mass = (normal.cdf(high) - normal.cdf(low)).clamp_min(1e-300)
    density = torch.exp(-0.5 * low**2) - torch.exp(-0.5 * high**2)
    centroid = spread * density / math.sqrt(2 * math.pi) / mass
    offset = torch.where(mass > 1e-12, 1.0 - centroid, torch.full_like(centroid, 0.49))
    return offset.clamp(0.0, (RHO_DENOMINATOR // 2 - 1) / RHO_DENOMINATOR).float()


def encode_rho(rho: torch.Tensor) -> torch.Tensor:
    return torch.round(rho * RHO_DENOMINATOR).clamp(0, 255).to(torch.uint8)


def decode_rho(code: torch.Tensor) -> torch.Tensor:
    return code.float() / RHO_DENOMINATOR


def quantize_values(values: torch.Tensor, step: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Nearest reconstruction level, as a float tensor of integer codes."""
    magnitude = values.abs() / step
    level = torch.floor(magnitude + rho + 0.5)
    level = torch.where(magnitude < 0.5 - rho / 2, torch.zeros_like(level), level)
    return torch.copysign(level, values)


def dequantize_values(codes: torch.Tensor, step: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    return torch.sign(codes) * (codes.abs() - rho).clamp_min(0) * step


def rtn_codes(rotated: torch.Tensor, step: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest codes for an already rotated weight; per-row step and rho."""
    return quantize_values(rotated, step[:, None], rho[:, None])


# --------------------------------------------------------------------------
# GPTQ
# --------------------------------------------------------------------------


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


def prepare_hessian(hessian: torch.Tensor, damping: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Column order (activation order) and factored inverse of a rotated Hessian."""
    hessian = hessian.clone()
    index = torch.arange(hessian.shape[0], device=hessian.device)
    # Inputs never seen in calibration get a unit diagonal so H stays definite.
    dead = hessian.diagonal() == 0
    hessian[index[dead], index[dead]] = 1.0

    hessian = rotate_hessian(hessian)
    order = torch.argsort(hessian.diagonal(), descending=True)
    return order, _inverse_cholesky(hessian[order][:, order], damping)


def error_trace(inverse: torch.Tensor) -> float:
    """``sum_j 1 / U_jj^2``: GPTQ's output error per unit of rounding variance.

    Quantizing column ``j`` with rounding error ``e`` costs ``e^2 / U_jj^2`` in
    ``||(W - Q) X||^2`` after the remaining columns compensate, so with
    rounding variance ``step^2 / 12`` a row's expected error is
    ``step^2 / 12 * error_trace``.
    """
    return float((1.0 / inverse.diagonal().double() ** 2).sum())


def gptq_sweep(
    rotated: torch.Tensor,
    step: torch.Tensor,
    rho: torch.Tensor,
    order: torch.Tensor,
    inverse: torch.Tensor,
    block_size: int = 128,
) -> torch.Tensor:
    """GPTQ over the columns of an already rotated weight. Returns int32 codes."""
    columns = rotated.shape[1]
    work = rotated[:, order].clone()
    codes = torch.zeros(work.shape, dtype=torch.int32, device=work.device)

    for start in range(0, columns, block_size):
        end = min(start + block_size, columns)
        block = work[:, start:end].clone()
        block_inverse = inverse[start:end, start:end]
        errors = torch.zeros_like(block)

        for column in range(end - start):
            values = block[:, column]
            code = quantize_values(values, step, rho)
            codes[:, start + column] = code.to(torch.int32)

            error = (values - dequantize_values(code, step, rho)) / block_inverse[column, column]
            block[:, column:] -= error[:, None] * block_inverse[column, column:][None, :]
            errors[:, column] = error

        work[:, end:] -= errors @ inverse[start:end, end:]

    restored = torch.empty_like(codes)
    restored[:, order] = codes
    return restored


def reconstruct(codes: torch.Tensor, step: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Dequantized float32 weight in the original basis."""
    rotated = dequantize_values(codes.float(), step[:, None].float(), rho[:, None].float())
    return unrotate(rotated)
