"""Restores an entropy-coded checkpoint to a standard float16 checkpoint."""

from .dequantize import decompress_checkpoint

__all__ = ["decompress_checkpoint"]
