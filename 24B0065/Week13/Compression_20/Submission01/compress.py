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
    defaults = QuantPlan()
    parser.add_argument("--language_bits", type=int, default=defaults.language_bits)
    parser.add_argument("--high_bits", type=int, default=defaults.high_bits)
    parser.add_argument(
        "--high_bit_rule",
        default=defaults.high_bit_rule,
        help="Regular expression; matching language tensors use --high_bits",
    )
    parser.add_argument("--embedding_bits", type=int, default=defaults.embedding_bits)
    parser.add_argument("--embedding_hot_bits", type=int, default=defaults.embedding_hot_bits)
    parser.add_argument("--embedding_hot_rows", type=int, default=defaults.embedding_hot_rows)
    parser.add_argument(
        "--auxiliary_bits",
        type=int,
        default=defaults.auxiliary_bits,
        help="Vision tower and MTP head width; 0 leaves them out of the checkpoint",
    )
    parser.add_argument("--group_size", type=int, default=defaults.group_size)
    parser.add_argument("--rotation_block", type=int, default=defaults.rotation_block)
    parser.add_argument("--embedding_damping", type=float, default=0.1)
    parser.add_argument("--frequency_rows", type=int, default=4000)
    parser.add_argument("--target_fraction", type=float, default=0.20)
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
            high_bits=args.high_bits,
            high_bit_rule=args.high_bit_rule,
            embedding_bits=args.embedding_bits,
            embedding_hot_bits=args.embedding_hot_bits,
            embedding_hot_rows=args.embedding_hot_rows,
            auxiliary_bits=args.auxiliary_bits,
            group_size=args.group_size,
            rotation_block=args.rotation_block,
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
            embedding_damping=args.embedding_damping,
            frequency_rows=args.frequency_rows,
        ),
    )


if __name__ == "__main__":
    main()
