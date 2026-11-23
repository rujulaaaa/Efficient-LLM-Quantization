#!/usr/bin/env python3
"""Compress a Qwen3.5 checkpoint to a fraction of its size. See README.md for usage."""

from __future__ import annotations

import argparse
import os

# Fewer fragmentation failures on 16 GB GPUs; must be set before CUDA starts.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from compression import CompressionOptions, compress_checkpoint  # noqa: E402

DEFAULT_TARGET = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", required=True, help="Base model name, e.g. Qwen-3.5-4B")
    parser.add_argument(
        "--checkpoint_path", required=True, help="Base checkpoint directory, or a Hugging Face repo id"
    )
    parser.add_argument("--output_path", required=True, help="Directory for the compressed checkpoint")

    parser.add_argument(
        "--target_fraction", type=float, default=DEFAULT_TARGET,
        help="Compressed directory size as a fraction of the original weight files",
    )
    parser.add_argument("--calibration_dataset", default="open-r1/OpenR1-Math-220k")
    parser.add_argument("--calibration_file", default="data/train-00000-of-00010.parquet")
    parser.add_argument("--num_samples", type=int, default=128, help="GPTQ calibration sequences")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument(
        "--analysis_samples", type=int, default=32,
        help="Sequences used to measure each layer's error trace before planning",
    )
    parser.add_argument("--sensitivity_samples", type=int, default=64)
    parser.add_argument("--sensitivity_seq_len", type=int, default=512)
    parser.add_argument(
        "--frequency_rows", type=int, default=4000, help="Samples used to count token frequencies"
    )
    parser.add_argument(
        "--row_sensitivity_weight", type=float, default=0.5,
        help="How much per-row Fisher is trusted over the tensor mean (0 to 1)",
    )
    parser.add_argument(
        "--max_logit_error", type=float, default=1.0,
        help="Largest RMS logit error allowed for any vocabulary row",
    )
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--embedding_damping", type=float, default=0.1)
    parser.add_argument(
        "--margin_bytes", type=int, default=3_000_000, help="Safety margin below the target size"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16"], default="float16",
        help="Compute dtype for calibration passes",
    )
    parser.add_argument(
        "--cache_dir", default=None,
        help="Optional directory to reuse sensitivity and trace measurements between runs",
    )
    parser.add_argument(
        "--tune_steps", type=int, default=600,
        help="Distillation steps for step sizes and norms (one sequence each); 0 disables",
    )
    parser.add_argument("--tune_seq_len", type=int, default=1024)
    parser.add_argument("--tune_lr_scale", type=float, default=2e-4)
    parser.add_argument("--tune_lr_norm", type=float, default=5e-5)
    parser.add_argument("--tune_top_k", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    options = CompressionOptions(
        target_fraction=args.target_fraction,
        calibration_dataset=args.calibration_dataset,
        calibration_file=args.calibration_file,
        num_samples=args.num_samples,
        seq_len=args.seq_len,
        analysis_samples=args.analysis_samples,
        sensitivity_samples=args.sensitivity_samples,
        sensitivity_seq_len=args.sensitivity_seq_len,
        frequency_rows=args.frequency_rows,
        row_sensitivity_weight=args.row_sensitivity_weight,
        max_logit_error=args.max_logit_error,
        damping=args.damping,
        embedding_damping=args.embedding_damping,
        margin_bytes=args.margin_bytes,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        cache_dir=args.cache_dir,
        tune_steps=args.tune_steps,
        tune_seq_len=args.tune_seq_len,
        tune_lr_scale=args.tune_lr_scale,
        tune_lr_norm=args.tune_lr_norm,
        tune_top_k=args.tune_top_k,
    )
    compress_checkpoint(args.model_name, args.checkpoint_path, args.output_path, options)


if __name__ == "__main__":
    main()
