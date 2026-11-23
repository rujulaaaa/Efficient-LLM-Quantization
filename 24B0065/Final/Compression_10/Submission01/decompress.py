#!/usr/bin/env python3
"""Restore an entropy-coded checkpoint to float16. See README.md for usage."""

from __future__ import annotations

import argparse

from decompression import decompress_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", required=True, help="Base model name, e.g. Qwen-3.5-4B")
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        help="Compressed checkpoint directory, or a Hugging Face repo id",
    )
    parser.add_argument(
        "--output_path", required=True, help="Directory for the restored float16 checkpoint"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decompress_checkpoint(args.model_name, args.checkpoint_path, args.output_path)


if __name__ == "__main__":
    main()
