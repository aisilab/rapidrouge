# Copyright 2026 William Brach.
# Licensed under the Apache License, Version 2.0 (the "License").
"""LCS entry point for the scorer.

``rouge_scorer`` imports its LCS kernels from here, so the scoring code stays
decoupled from the kernel. The implementation is the pure-Python Hyyrö
bit-parallel kernel in ``_pure``.
"""

from __future__ import annotations

from ._pure import lcs_ind_mask, lcs_length, match_masks, union_lcs_counts

__all__ = ["lcs_length", "lcs_ind_mask", "match_masks", "union_lcs_counts"]
