#!/usr/bin/env python3
"""Compress a Qwen3.5 checkpoint. See README.md for usage."""

from __future__ import annotations

import argparse

import torch

from compression import CompressionOptions, QuantPlan, compress_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", required=True, help="Base model name, e.g. Qwen-3.5-4B")
    parser.add_argument(
        "--checkpoint_path",
        required=True,
        help="Base checkpoint directory, or a Hugging Face repo id",
    )
    parser.add_argument(
        "--output_path", required=True, help="Directory for the compressed checkpoint"
    )

    parser.add_argument("--method", choices=["gptq", "rtn"], default="gptq")
    parser.add_argument("--calibration_dataset", default="open-r1/OpenR1-Math-220k")
    parser.add_argument("--calibration_file", default="data/train-00000-of-00010.parquet")
    parser.add_argument("--num_samples", type=int, default=128)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--language_bits", type=int, default=6)
    parser.add_argument("--embedding_bits", type=int, default=8)
    parser.add_argument("--auxiliary_bits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--target_fraction", type=float, default=0.40)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compress_checkpoint(
        args.model_name,
        args.checkpoint_path,
        args.output_path,
        QuantPlan(
            language_bits=args.language_bits,
            embedding_bits=args.embedding_bits,
            auxiliary_bits=args.auxiliary_bits,
            group_size=args.group_size,
        ),
        CompressionOptions(
            method=args.method,
            calibration_dataset=args.calibration_dataset,
            calibration_file=args.calibration_file,
            num_samples=args.num_samples,
            seq_len=args.seq_len,
            seed=args.seed,
            device=args.device,
            target_fraction=args.target_fraction,
        ),
    )


if __name__ == "__main__":
    main()
