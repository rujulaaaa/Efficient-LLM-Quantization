"""rANS decoding of quantized weight codes.

A tensor's rows are split into buckets of similar spread. Each bucket has its
own symbol histogram, and every bucket is coded with an asymmetric numeral
system (``constriction``'s ``AnsCoder``) into one stream of 32-bit words.
The histograms are stored exactly as integer counts, so encoder and decoder
build bit-identical probability tables.
"""

from __future__ import annotations

import constriction
import numpy as np


def probabilities(counts: np.ndarray) -> np.ndarray:
    """Probability vector for one bucket. Must match on both sides exactly."""
    counts = counts.astype(np.float64)
    return counts / counts.sum()


def categorical(counts: np.ndarray):
    return constriction.stream.model.Categorical(probabilities(counts), perfect=False)


def decode_codes(
    stream: np.ndarray,
    buckets: np.ndarray,
    columns: int,
    low: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """Return int32 codes ``[rows, columns]``.

    ``low[b]`` is bucket ``b``'s smallest code, and its histogram is
    ``counts[offsets[b]:offsets[b + 1]]`` over codes ``low[b], low[b] + 1, ...``.
    """
    rows = buckets.shape[0]
    output = np.empty((rows, columns), dtype=np.int32)
    coder = constriction.stream.stack.AnsCoder(stream.view(np.uint32).copy())
    for bucket in range(low.shape[0]):
        members = np.flatnonzero(buckets == bucket)
        if members.size == 0:
            continue
        histogram = counts[offsets[bucket] : offsets[bucket + 1]]
        symbols = coder.decode(categorical(histogram), members.size * columns)
        output[members] = symbols.reshape(members.size, columns) + low[bucket]
    return output
