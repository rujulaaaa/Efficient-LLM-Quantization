"""Restore a compressed checkpoint to a standard float16 Hugging Face checkpoint.

Only needs the compressed directory: the base model is not read, and every
tensor keeps its original name, so the result is the same multimodal checkpoint
layout as the base model.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

MANIFEST_NAME = "compression_config.json"
WEIGHTS_NAME = "model.safetensors"
EXPECTED_FORMAT = "cs6013-rotated-codebook-v1"
MAX_SHARD_BYTES = 5 * 1024**3
CHUNK_ELEMENTS = 1 << 24

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def resolve_checkpoint(checkpoint_path: str) -> Path:
    """Return a local directory for a local path or a Hugging Face repo id."""
    path = Path(checkpoint_path)
    return path if path.is_dir() else Path(snapshot_download(checkpoint_path))


def word_layout(bits: int) -> tuple[int, int]:
    """Return ``(values, bytes)`` of the smallest whole-byte word for ``bits``."""
    for num_bytes in (1, 2, 3):
        if (num_bytes * 8) % bits == 0:
            return num_bytes * 8 // bits, num_bytes
    raise ValueError(f"Unsupported bit width: {bits}")


def unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Invert the packing: ``uint8 [rows, cols*bits/8]`` to int64 ``[rows, cols]``."""
    rows = packed.shape[0]
    values_per_word, bytes_per_word = word_layout(bits)
    data = packed.to(torch.int32).reshape(rows, -1, bytes_per_word)

    word = torch.zeros_like(data[..., 0])
    for index in range(bytes_per_word):
        word |= data[..., index] << (8 * index)

    mask = 2**bits - 1
    values = [(word >> (position * bits)) & mask for position in range(values_per_word)]
    return torch.stack(values, dim=-1).reshape(rows, -1).long()


def hadamard_matrix(size: int) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix; ``size`` must be a power of two."""
    matrix = torch.ones(1, 1, dtype=torch.float32)
    while matrix.shape[0] < size:
        matrix = torch.cat(
            [torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0
        )
    return matrix / math.sqrt(size)


def dequantize_tensor(
    handle,
    prefix: str,
    spec: dict,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize row chunks so the embedding table does not need large copies."""
    packed = handle.get_tensor(f"{prefix}.qweight")
    scales = handle.get_tensor(f"{prefix}.scales")
    bits, group_size, block = spec["bits"], spec["group_size"], spec["rotation_block"]
    levels = handle.get_tensor(f"codebook.{bits}")

    rows = packed.shape[0]
    columns = packed.shape[1] * 8 // bits
    output = torch.empty(rows, columns, dtype=dtype)
    if block:
        signs = handle.get_tensor(f"rotation.signs.{columns}").float()
        matrix = hadamard_matrix(block)

    step = max(1, CHUNK_ELEMENTS // columns)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        values = levels[unpack_codes(packed[start:end], bits)]
        values *= scales[start:end].float().repeat_interleave(group_size, dim=1)
        if block:
            values = (values.reshape(end - start, -1, block) @ matrix).reshape(end - start, -1)
            values *= signs
        output[start:end] = values.to(dtype)
    return output


def restore_row_split(handle, name: str, entry: dict, dtype: torch.dtype) -> torch.Tensor:
    """Rebuild a matrix stored as separately quantized hot and cold rows."""
    output = torch.empty(entry["shape"], dtype=dtype)
    hot = handle.get_tensor(f"{name}.hot_rows").long()
    cold = torch.ones(entry["shape"][0], dtype=torch.bool)
    cold[hot] = False
    output[hot] = dequantize_tensor(handle, f"{name}.hot", entry["hot"], dtype)
    output[cold] = dequantize_tensor(handle, f"{name}.cold", entry["cold"], dtype)
    return output


def restore_tensor(handle, name: str, entry: dict, dtype: torch.dtype) -> torch.Tensor:
    if entry["kind"] == "quantized":
        tensor = dequantize_tensor(handle, name, entry, dtype)
    elif entry["kind"] == "row_split":
        tensor = restore_row_split(handle, name, entry, dtype)
    elif entry["kind"] == "zeros":
        stored = getattr(torch, entry["dtype"])
        tensor = torch.zeros(entry["shape"], dtype=torch.float32 if stored == torch.float32 else dtype)
    else:
        tensor = handle.get_tensor(name)
        # float32 tensors (DeltaNet decay and norm) stay float32, as in the base.
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(dtype)

    if list(tensor.shape) != entry["shape"]:
        raise ValueError(f"{name}: restored {tuple(tensor.shape)}, expected {entry['shape']}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name}: non-finite values after conversion to {dtype}")
    return tensor.contiguous()


def _element_size(entry: dict, dtype: torch.dtype) -> int:
    count = 1
    for dimension in entry["shape"]:
        count *= dimension
    return count * dtype.itemsize


def _plan_shards(tensors: dict[str, dict], dtype: torch.dtype) -> list[list[str]]:
    shards: list[list[str]] = [[]]
    used = 0
    for name, entry in tensors.items():
        size = _element_size(entry, dtype)
        if used and used + size > MAX_SHARD_BYTES:
            shards.append([])
            used = 0
        shards[-1].append(name)
        used += size
    return shards


def decompress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    source = resolve_checkpoint(checkpoint_path)
    destination = Path(output_path)
    destination.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((source / MANIFEST_NAME).read_text())
    if manifest["format"] != EXPECTED_FORMAT:
        raise ValueError(f"Unknown checkpoint format: {manifest['format']}")
    if manifest["model_name"] != model_name:
        print(f"[note] checkpoint was built from {manifest['model_name']}, not {model_name}")

    dtype = DTYPES[manifest["restore_dtype"]]
    tensors = manifest["tensors"]
    shards = _plan_shards(tensors, dtype)

    weight_map: dict[str, str] = {}
    total_size = 0
    with safe_open(str(source / WEIGHTS_NAME), framework="pt") as handle:
        for number, names in enumerate(shards, start=1):
            filename = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
            shard = {name: restore_tensor(handle, name, tensors[name], dtype) for name in names}
            total_size += sum(t.numel() * t.element_size() for t in shard.values())
            save_file(shard, destination / filename, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(names, filename))
            print(f"[decompress] wrote {filename} ({len(names)} tensors)", flush=True)
            del shard

    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (destination / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    for path in source.iterdir():
        if path.is_file() and path.name not in (MANIFEST_NAME, WEIGHTS_NAME):
            shutil.copy2(path, destination / path.name)
    print(f"[decompress] restored {len(tensors)} tensors to {destination}")
