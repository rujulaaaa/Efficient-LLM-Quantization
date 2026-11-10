"""Decompression pipeline for the CS6013 Qwen3.5-4B submission."""

from .dequantize import decompress_checkpoint

__all__ = ["decompress_checkpoint"]
