"""DREAM 7 — BootstrapAggregator: 1000 resampling rounds in a few numpy calls.

The reference draws ``np.random.choice(arange(n), size=n)`` 1000 times and
averages each resample. If one ``randint(0, n, size=(rounds, n))`` consumes the
legacy RandomState stream identically, the loop can be vectorized (in chunks,
to bound memory) with the SAME seeded output.

Measured: it does, the output is bit-identical under a fixed seed (asserted
below). But it only pays for small evaluations: 8x at 50 scored pairs, 1.5x at
1000, about 1.1x at 11k+ (drawing the random indices dominates there).
"""
from __future__ import annotations

import time

import numpy as np


def reference(matrix, n_samples=1000, ci=0.95):
    sample_mean = np.zeros((n_samples, matrix.shape[1]))
    for i in range(n_samples):
        idx = np.random.choice(np.arange(matrix.shape[0]), size=matrix.shape[0])
        sample_mean[i, :] = np.mean(matrix[idx, :], axis=0)
    delta = (1 - ci) / 2
    return np.percentile(sample_mean, 100 * np.array([delta, 0.5, 1 - delta]), axis=0)


def vectorized(matrix, n_samples=1000, ci=0.95, chunk_cells=1 << 22):
    n = matrix.shape[0]
    sample_mean = np.zeros((n_samples, matrix.shape[1]))
    rounds = max(1, chunk_cells // max(n, 1))
    for at in range(0, n_samples, rounds):
        k = min(rounds, n_samples - at)
        idx = np.random.randint(0, n, size=(k, n))
        sample_mean[at:at + k] = matrix[idx].mean(axis=1)
    delta = (1 - ci) / 2
    return np.percentile(sample_mean, 100 * np.array([delta, 0.5, 1 - delta]), axis=0)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 50, 1000, 11490, 100000):
        matrix = rng.random((n, 3))
        np.random.seed(123)
        want = reference(matrix)
        np.random.seed(123)
        got = vectorized(matrix)
        same_stream = np.array_equal(want, got)
        close = np.allclose(want, got, rtol=1e-12, atol=0)
        assert same_stream, f"n={n}: the vectorized draw left the reference random stream"
        t = time.perf_counter()
        reference(matrix)
        a = time.perf_counter() - t
        t = time.perf_counter()
        vectorized(matrix)
        b = time.perf_counter() - t
        print(f"n={n:6}: bit-identical={same_stream!s:5} close(1e-12)={close!s:5} "
              f"reference {a * 1e3:8.1f} ms  vectorized {b * 1e3:8.1f} ms  x{a / b:.2f}")
