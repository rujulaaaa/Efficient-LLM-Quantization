"""Restore an entropy-coded checkpoint to a standard float16 Hugging Face checkpoint.

Only the compressed directory is needed. Every tensor keeps its original name,
so the result has the same multimodal layout as the base model and loads with
``Qwen3_5ForConditionalGeneration`` in Transformers and vLLM.
"""

from __future__ import annotations

import json
import lzma
import math
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from .entropy import decode_codes

MANIFEST_NAME = "compression_config.json"
WEIGHTS_NAME = "model.safetensors"
EXPECTED_FORMAT = "cs6013-entropy-coded-v1"
MAX_SHARD_BYTES = 5 * 1024**3
ROW_CHUNK = 16384

SIGN_SEED = 6013
MAX_ROTATION_BLOCK = 4096
RHO_DENOMINATOR = 512

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def resolve_checkpoint(checkpoint_path: str) -> Path:
    """Return a local directory for a local path or a Hugging Face repo id."""
    path = Path(checkpoint_path)
    return path if path.is_dir() else Path(snapshot_download(checkpoint_path))


def rotation_block(columns: int) -> int:
    return min(columns & -columns, MAX_ROTATION_BLOCK)


def rotation_signs(columns: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SIGN_SEED + columns)
    return (torch.randint(0, 2, (columns,), generator=generator) * 2 - 1).float()


def hadamard_matrix(size: int) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix; ``size`` must be a power of two."""
    matrix = torch.ones(1, 1, dtype=torch.float32)
    while matrix.shape[0] < size:
        matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0)
    return matrix / math.sqrt(size)


def decode_tensor(handle, name: str, shape: list[int], dtype: torch.dtype) -> torch.Tensor:
    """Entropy decode, dequantize and rotate back one matrix."""
    rows, columns = shape
    buckets = handle.get_tensor(f"{name}.bucket").numpy()
    codes = decode_codes(
        handle.get_tensor(f"{name}.stream").numpy(),
        buckets,
        columns,
        handle.get_tensor(f"{name}.low").numpy(),
        handle.get_tensor(f"{name}.offsets").numpy(),
        handle.get_tensor(f"{name}.counts").numpy(),
    )
    codes = torch.from_numpy(codes)
    step = handle.get_tensor(f"{name}.step").float()
    rho = handle.get_tensor(f"{name}.rho").float() / RHO_DENOMINATOR

    block = rotation_block(columns)
    matrix = hadamard_matrix(block)
    signs = rotation_signs(columns)
    output = torch.empty(rows, columns, dtype=dtype)
    for start in range(0, rows, ROW_CHUNK):
        end = min(start + ROW_CHUNK, rows)
        part = codes[start:end].float()
        values = torch.sign(part) * (part.abs() - rho[start:end, None]).clamp_min(0)
        values *= step[start:end, None]
        # W = (W R) R^T, and R^T = blockdiag(H) diag(signs) for symmetric H.
        values = (values.reshape(end - start, -1, block) @ matrix).reshape(end - start, columns)
        output[start:end] = (values * signs).to(dtype)
    return output


def restore_tensor(handle, name: str, entry: dict, dtype: torch.dtype) -> torch.Tensor:
    kind = entry["kind"]
    if kind == "coded":
        tensor = decode_tensor(handle, name, entry["shape"], dtype)
    elif kind == "zeros":
        stored = getattr(torch, entry["dtype"])
        tensor = torch.zeros(entry["shape"], dtype=torch.float32 if stored == torch.float32 else dtype)
    elif kind == "raw":
        tensor = handle.get_tensor(name)
        # float32 tensors (DeltaNet decay and the like) stay float32, as in the base.
        if tensor.dtype in (torch.bfloat16, torch.float16):
            tensor = tensor.to(dtype)
    else:
        raise ValueError(f"{name}: unknown storage kind {kind}")

    if list(tensor.shape) != entry["shape"]:
        raise ValueError(f"{name}: restored {tuple(tensor.shape)}, expected {entry['shape']}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name}: non-finite values after conversion to {dtype}")
    return tensor.contiguous()


def _plan_shards(tensors: dict[str, dict], dtype: torch.dtype) -> list[list[str]]:
    shards: list[list[str]] = [[]]
    used = 0
    for name, entry in tensors.items():
        size = math.prod(entry["shape"]) * dtype.itemsize
        if used and used + size > MAX_SHARD_BYTES:
            shards.append([])
            used = 0
        shards[-1].append(name)
        used += size
    return shards


class _MultiHandle:
    """Reads tensors from whichever weight file holds them."""

    def __init__(self, handles):
        self.location = {name: handle for handle in handles for name in handle.keys()}

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.location[name].get_tensor(name)


def decompress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    source = resolve_checkpoint(checkpoint_path)
    destination = Path(output_path)
    destination.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((source / MANIFEST_NAME).read_text())
    if manifest["format"] != EXPECTED_FORMAT:
        raise ValueError(f"Unknown checkpoint format: {manifest['format']}")
    if manifest["model_name"] != model_name:
        print(f"[note] checkpoint was built from {manifest['model_name']}, not {model_name}")

    dtype = DTYPES[manifest.get("restore_dtype", "bfloat16")]
    tensors = manifest["tensors"]
    shards = _plan_shards(tensors, dtype)

    weight_map: dict[str, str] = {}
    total_size = 0
    files = manifest.get("weight_files", [WEIGHTS_NAME])
    with ExitStack() as stack:
        handle = _MultiHandle([stack.enter_context(safe_open(str(source / f), framework="pt")) for f in files])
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

    packed = {stored: original for original, stored in manifest.get("compressed_support_files", {}).items()}
    for path in source.iterdir():
        if not path.is_file() or path.name == MANIFEST_NAME or path.name in files:
            continue
        if path.name in packed:
            (destination / packed[path.name]).write_bytes(lzma.decompress(path.read_bytes()))
        else:
            shutil.copy2(path, destination / path.name)
    print(f"[decompress] restored {len(tensors)} tensors to {destination}")
