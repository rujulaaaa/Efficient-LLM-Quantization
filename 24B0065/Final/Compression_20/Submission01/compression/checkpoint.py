"""Tensor-level access to a Hugging Face checkpoint.

The pipeline reads and writes safetensors directly rather than going through
``save_pretrained``. ``AutoModelForCausalLM`` maps Qwen3.5 to the text-only
class, which would drop ``model.visual.*`` and ``mtp.*`` from the checkpoint
and produce the loading failure described in the project's Known Issues.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

# Everything except the weights that is needed to load and run the model.
# READMEs, licences and the like must not be part of the submitted checkpoint.
SUPPORT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def resolve_checkpoint(checkpoint_path: str) -> Path:
    """Return a local directory for a local path or a Hugging Face repo id."""
    path = Path(checkpoint_path)
    if path.is_dir():
        return path
    return Path(
        snapshot_download(
            checkpoint_path,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
        )
    )


class CheckpointReader:
    """Lazy, memory-mapped view of every tensor in a checkpoint directory."""

    def __init__(self, directory: Path):
        self.files = sorted(directory.glob("*.safetensors"))
        if not self.files:
            raise FileNotFoundError(f"No .safetensors files in {directory}")

        self._handles = [safe_open(str(f), framework="pt") for f in self.files]
        self._location = {
            name: handle for handle in self._handles for name in handle.keys()
        }

    @property
    def names(self) -> list[str]:
        return list(self._location)

    @property
    def total_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.files)

    @property
    def text_bytes(self) -> int:
        """Tensor bytes of everything except the vision tower: the size reference."""
        total = 0
        for name, handle in self._location.items():
            parts = name.lower().split(".")
            if "visual" in parts or "vision" in parts or "vision_tower" in parts or "vision_model" in parts:
                continue
            view = handle.get_slice(name)
            count = 1
            for dim in view.get_shape():
                count *= dim
            total += count * DTYPE_BYTES[view.get_dtype()]
        return total

    def get(self, name: str) -> torch.Tensor:
        return self._location[name].get_tensor(name)

    def shape(self, name: str) -> list[int]:
        return self._location[name].get_slice(name).get_shape()


def copy_support_files(source: Path, destination: Path) -> None:
    for name in SUPPORT_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)


def directory_bytes(directory: Path) -> int:
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
