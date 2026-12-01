"""Worker for 06_parallel.py: one scorer per worker, built on first use."""
from __future__ import annotations

import sys
from pathlib import Path

_SCORERS: dict = {}


def init(root):
    if root not in sys.path:
        sys.path.insert(0, root)


def score_chunk(args):
    types, pairs = args
    scorer = _SCORERS.get(types)
    if scorer is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rapidrouge import rouge_scorer

        scorer = _SCORERS[types] = rouge_scorer.RougeScorer(list(types))
    # plain tuples cross interpreter/process boundaries cheaper than namedtuples in dicts
    return [[tuple(s) for s in scorer.score(t, p).values()] for t, p in pairs]
