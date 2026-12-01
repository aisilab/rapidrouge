"""DREAM 6 — corpus scoring is embarrassingly parallel; the kernel is pure Python.

A ``score_batch(targets, predictions, workers=N)`` can fan chunks out to
processes, to sub-interpreters (``InterpreterPoolExecutor``, Python 3.14+, each
with its own GIL) or, on a free-threaded build, to plain threads.

Measured (2000 pairs of 256 tokens, all four types, 8 workers on 10 cores,
best of 3). One-shot call, which pays for pool start, scoring and shutdown:
5.2x with processes, 5.9x with sub-interpreters. Pool already warm: 7.2x and
6.4x. Threads on a free-threaded build were not measured (none installed here).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import InterpreterPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import parallel_worker
from _common import make_pair

TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")
HERE = str(Path(__file__).resolve().parent)
REPEATS = 3

if __name__ == "__main__":
    pairs = [make_pair(256, seed) for seed in range(2000)]
    workers = min(8, os.cpu_count() or 1)
    chunks = [(TYPES, pairs[i:i + 50]) for i in range(0, len(pairs), 50)]

    t_serial = float("inf")
    for _ in range(REPEATS):
        t = time.perf_counter()
        serial = [row for chunk in chunks for row in parallel_worker.score_chunk(chunk)]
        t_serial = min(t_serial, time.perf_counter() - t)
    print(f"serial                        {t_serial:6.2f} s   (best of {REPEATS}, like every row)")

    for name, pool_cls in (("processes", ProcessPoolExecutor),
                           ("sub-interpreters", InterpreterPoolExecutor)):
        cold = warm = float("inf")
        for _ in range(REPEATS):
            # One-shot: what a single score_batch() call pays (start, score, shut down).
            t = time.perf_counter()
            with pool_cls(max_workers=workers, initializer=parallel_worker.init,
                          initargs=(HERE,)) as pool:
                out = [row for rows in pool.map(parallel_worker.score_chunk, chunks)
                       for row in rows]
            cold = min(cold, time.perf_counter() - t)
            assert out == serial
            # Warm pool: workers already started and their scorers already built.
            with pool_cls(max_workers=workers, initializer=parallel_worker.init,
                          initargs=(HERE,)) as pool:
                list(pool.map(parallel_worker.score_chunk, chunks[:workers]))
                t = time.perf_counter()
                out = [row for rows in pool.map(parallel_worker.score_chunk, chunks)
                       for row in rows]
                warm = min(warm, time.perf_counter() - t)
            assert out == serial
        print(f"{name:17} x{workers} workers   one-shot {cold:5.2f} s ({t_serial / cold:3.1f}x)"
              f"   warm pool {warm:5.2f} s ({t_serial / warm:3.1f}x)")
