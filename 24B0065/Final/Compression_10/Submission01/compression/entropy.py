"""Entropy coding of quantized weight codes, and the rate model behind it.

The decoder and the probability tables live in ``decompression/entropy.py``;
this module only adds the encoder and a fast size estimate used to plan the
bit allocation before anything is encoded.
"""

from __future__ import annotations

import constriction
import numpy as np
import torch

# Shared with the decoder so both sides build identical probability tables.
from decompression.entropy import categorical

NUM_BUCKETS = 16
BYTES_PER_ROW = 2 + 1 + 1  # float16 step, uint8 rho, uint8 bucket


def assign_buckets(spread: torch.Tensor, num_buckets: int = NUM_BUCKETS) -> torch.Tensor:
    """Equal-size row buckets by predicted spread (std / step), as uint8."""
    rows = spread.shape[0]
    rank = torch.empty(rows, dtype=torch.long, device=spread.device)
    rank[torch.argsort(spread)] = torch.arange(rows, device=spread.device)
    return (rank * num_buckets // rows).to(torch.uint8)


def encode_codes(codes: np.ndarray, buckets: np.ndarray) -> dict[str, np.ndarray]:
    """Entropy code int32 ``codes [rows, columns]`` row bucket by row bucket."""
    num_buckets = int(buckets.max()) + 1 if buckets.size else 0
    low = np.zeros(num_buckets, dtype=np.int32)
    histograms: list[np.ndarray] = [np.zeros(0, dtype=np.int64)] * num_buckets
    symbols: list[np.ndarray | None] = [None] * num_buckets

    for bucket in range(num_buckets):
        members = codes[buckets == bucket]
        if members.size == 0:
            continue
        low[bucket] = members.min()
        shifted = (members - low[bucket]).ravel().astype(np.int32)
        histograms[bucket] = np.bincount(shifted)
        symbols[bucket] = shifted

    coder = constriction.stream.stack.AnsCoder()
    # A stack coder decodes in reverse order of encoding.
    for bucket in reversed(range(num_buckets)):
        if symbols[bucket] is not None:
            coder.encode_reverse(symbols[bucket], categorical(histograms[bucket]))

    offsets = np.zeros(num_buckets + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([h.size for h in histograms])
    counts = np.concatenate(histograms) if num_buckets else np.zeros(0, dtype=np.int64)
    if counts.size and counts.max() >= 2**31:
        raise ValueError("Histogram count does not fit in int32")
    return {
        "stream": coder.get_compressed().view(np.int32),
        "low": low,
        "offsets": offsets,
        "counts": counts.astype(np.int32),
    }


HISTOGRAM_HALF_RANGE = 1 << 15


def bucket_histograms(codes: torch.Tensor, buckets: torch.Tensor, num_buckets: int = NUM_BUCKETS) -> torch.Tensor:
    """Symbol counts per bucket, ``[num_buckets, 2 * HISTOGRAM_HALF_RANGE]``.

    Used only for planning, so codes beyond the range are clamped.
    """
    width = 2 * HISTOGRAM_HALF_RANGE
    symbols = codes.long().clamp(-HISTOGRAM_HALF_RANGE, HISTOGRAM_HALF_RANGE - 1) + HISTOGRAM_HALF_RANGE
    keys = symbols + buckets.long()[:, None] * width
    counts = torch.bincount(keys.reshape(-1), minlength=num_buckets * width)
    return counts.reshape(num_buckets, width)


def histogram_bytes(histograms: torch.Tensor, rows: int) -> float:
    """Expected ``encode_codes`` size for these histograms, tables and row data included.

    rANS reaches the empirical entropy to within a few words per stream.
    """
    counts = histograms.double()
    totals = counts.sum(1, keepdim=True).clamp_min(1)
    safe = torch.where(counts > 0, counts, torch.ones_like(counts))
    bits = float(-(counts * torch.log2(safe / totals)).sum())
    table_entries = 0
    for row in histograms:
        present = torch.nonzero(row)
        if present.numel():
            table_entries += int(present[-1] - present[0] + 1)
    return bits / 8 + 4 * table_entries + 12 * histograms.shape[0] + rows * BYTES_PER_ROW
