"""Shared helpers for the dream experiments: corpus and timing.

Run any experiment from this directory:  ../.venv/bin/python 01_lanes_check.py

The corpus is the one behind the README charts: benchmarks/corpus.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from corpus import _sentence, _vocab, make_pair  # noqa: E402, F401


def pairs_for(n_tokens):
    """Several pairs at small sizes (stable timings), one pair at large sizes."""
    n_pairs = max(1, 2048 // n_tokens)
    return [make_pair(n_tokens, seed) for seed in range(n_pairs)]


def best_of(fn, budget=0.5, max_runs=200):
    """Best wall time of fn() in seconds, repeated until ``budget`` seconds are spent."""
    best, spent, runs = float("inf"), 0.0, 0
    while runs < 3 or (spent < budget and runs < max_runs):
        t = time.perf_counter()
        fn()
        dt = time.perf_counter() - t
        best = min(best, dt)
        spent += dt
        runs += 1
    return best
