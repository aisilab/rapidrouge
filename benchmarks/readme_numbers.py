"""The README numbers that are not read off a chart -> benchmarks/readme_numbers.json.

    uv run --group test python benchmarks/readme_numbers.py      # ~3 min, needs ~9 GB RAM

1. Short summaries, all four rouge types together, with and without the stemmer.
2. rougeLsum on a 5k-token text without newlines (one sentence on each side).
3. Peak process memory of rougeL on a 35k-token document, each library in its
   own process (rouge_score fills an n*m table there, which takes ~2 minutes).
   The JSON values are in MiB (2**20 bytes).

Same corpus and timing as progress.py: a new scorer for every timed pass, the
best of PASSES passes for each library, and every timed pair must get the same
scores from both libraries.
"""

from __future__ import annotations

import json
import resource
import subprocess
import sys
from pathlib import Path

from corpus import make_pair
from progress import TYPES, WORKLOADS, _time_passes

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "benchmarks" / "readme_numbers.json"
LIBRARIES = {"rouge_score": "rouge_score", "rapidrouge": "rapidrouge"}
PASSES = 5
FLAT_TOKENS = 5000
MEMORY_TOKENS = 35000


def _scorer_factory(library, rouge_types, use_stemmer):
    module = __import__(f"{library}.rouge_scorer", fromlist=["rouge_scorer"])
    return lambda: module.RougeScorer(rouge_types, use_stemmer=use_stemmer)


def _compare(pairs, rouge_types, use_stemmer):
    """Seconds per pair for each library, after checking that their scores are equal."""
    seconds, scores = {}, {}
    for library in LIBRARIES:
        make = _scorer_factory(library, rouge_types, use_stemmer)
        seconds[library], scores[library] = _time_passes(make, pairs, PASSES)
    assert scores["rouge_score"] == scores["rapidrouge"], (rouge_types, use_stemmer)
    seconds["speedup"] = seconds["rouge_score"] / seconds["rapidrouge"]
    return seconds


def peak(library, rouge_type, tokens):
    """Score one pair and print this process's peak memory in MB."""
    make = _scorer_factory(library, [rouge_type], False)
    make().score(*make_pair(int(tokens), 0))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(rss / (1 << 20 if sys.platform == "darwin" else 1 << 10))  # macOS: bytes, Linux: KB


def _peak_mb(library, rouge_type, tokens):
    command = [sys.executable, "-B", __file__, "peak", library, rouge_type, str(tokens)]
    return float(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def main():
    tokens, count = WORKLOADS["short"]
    short = [make_pair(tokens, seed) for seed in range(count)]
    flat = [tuple(text.replace("\n", " ") for text in make_pair(FLAT_TOKENS, 0))]
    results = {
        "python": sys.version.split()[0],
        "short_all_types": _compare(short, TYPES, use_stemmer=False),
        "short_all_types_stemmed": _compare(short, TYPES, use_stemmer=True),
        "flat_5k_rougeLsum": _compare(flat, ["rougeLsum"], use_stemmer=False),
        "peak_mb_35k_rougeL": {library: _peak_mb(library, "rougeL", MEMORY_TOKENS)
                               for library in LIBRARIES},
    }
    for name, row in results.items():
        if name == "python":
            continue
        if name.startswith("peak"):
            print(f"{name:26} rouge_score {row['rouge_score']:9.0f} MiB  "
                  f"rapidrouge {row['rapidrouge']:7.0f} MiB")
        else:
            print(f"{name:26} rouge_score {row['rouge_score'] * 1e3:9.3f} ms   "
                  f"rapidrouge {row['rapidrouge'] * 1e3:7.3f} ms   x{row['speedup']:.1f}")
    OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "peak":
        peak(*sys.argv[2:5])
    else:
        main()
