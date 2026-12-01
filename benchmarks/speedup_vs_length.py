"""Speedup of rapidrouge over rouge_score vs document length -> docs/speedup_vs_length.png.

    uv run --group test python benchmarks/speedup_vs_length.py bench      # JSON, ~5 min
    uv run --group analysis python benchmarks/speedup_vs_length.py plot   # JSON -> PNG

Documents are synthetic (see corpus.py). Each rouge type is timed alone with
use_stemmer=False, end to end (tokenization included). At each point both
libraries get the same number of runs, as many as fit in BUDGET seconds of
rouge_score (at least 1, at most MAX_RUNS), and the best run counts. Every
timed pair also asserts that both libraries return equal scores.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from corpus import make_pair

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_JSON = ROOT / "benchmarks" / "speedup_vs_length.json"
OUT_PNG = ROOT / "docs" / "speedup_vs_length.png"
LENGTHS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 35000]
TYPES = ["rougeL", "rougeLsum", "rouge1", "rouge2"]
BUDGET = 4.0
MAX_RUNS = 25


# --------------------------------------------------------------------------- bench
def _run(scorer, pairs):
    """(seconds, scores) of one run over all pairs."""
    t = time.perf_counter()
    scores = [scorer.score(target, prediction) for target, prediction in pairs]
    return time.perf_counter() - t, scores


def _best(scorer, pairs, runs):
    """(best-of-`runs` seconds, scores of the last run)."""
    best, scores = float("inf"), None
    for _ in range(runs):
        seconds, scores = _run(scorer, pairs)
        best = min(best, seconds)
    return best, scores


def bench():
    from rouge_score import rouge_scorer as reference_lib

    from rapidrouge import rouge_scorer as rapid_lib

    results = {"lengths": LENGTHS, "types": TYPES, "rapid": {}, "reference": {}, "runs": {}}
    for rouge_type in TYPES:
        rapid = rapid_lib.RougeScorer([rouge_type])
        ref = reference_lib.RougeScorer([rouge_type])
        results["rapid"][rouge_type], results["reference"][rouge_type] = [], []
        results["runs"][rouge_type] = []
        for n in LENGTHS:
            n_pairs = max(1, 2048 // n)  # several pairs at small n for stable timings
            pairs = [make_pair(n, seed) for seed in range(n_pairs)]
            # The first rouge_score run sets the number of runs for both libraries.
            first, ref_scores = _run(ref, pairs)
            runs_in_budget = int(BUDGET / first)
            runs = max(1, min(MAX_RUNS, runs_in_budget))
            best_later, _ = _best(ref, pairs, runs - 1)
            t_ref = min(first, best_later) / len(pairs)
            t_rapid, rapid_scores = _best(rapid, pairs, runs)
            t_rapid /= len(pairs)
            assert rapid_scores == ref_scores, (rouge_type, n)
            results["rapid"][rouge_type].append(t_rapid)
            results["reference"][rouge_type].append(t_ref)
            results["runs"][rouge_type].append(runs)
            print(f"{rouge_type:9} n={n:6}  rapid {t_rapid * 1e3:10.3f} ms   rouge_score "
                  f"{t_ref * 1e3:11.3f} ms   x{t_ref / t_rapid:8.1f}   best of {runs}", flush=True)
    results["python"] = sys.version.split()[0]
    OUT_JSON.write_text(json.dumps(results, indent=1))
    print("wrote", OUT_JSON)


# --------------------------------------------------------------------------- plot
# Reference categorical palette, slots 1-4 in fixed order (validated: light mode,
# adjacent CVD dE >= 11.8). Slots 2-4 are under 3:1 on white, so every line is
# also direct-labelled and has its own marker.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STYLE = {
    "rougeL": (PALETTE[0], "D"),
    "rougeLsum": (PALETTE[1], "s"),
    "rouge1": (PALETTE[2], "o"),
    "rouge2": (PALETTE[3], "^"),
}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
# rouge1 and rouge2 end within a few percent of each other: spread their labels.
LABEL_NUDGE = {"rouge1": 6, "rouge2": -6}


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    data = json.loads(OUT_JSON.read_text())
    lengths = data["lengths"]
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axhline(1, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(lengths[0], 1.08, "1× = same speed as rouge_score", color=TEXT_2,
            fontsize=8.5, va="bottom")

    for rouge_type in data["types"]:
        color, marker = STYLE[rouge_type]
        reference_times = data["reference"][rouge_type]
        rapid_times = data["rapid"][rouge_type]
        speedup = [r / f for r, f in zip(reference_times, rapid_times)]
        ax.plot(lengths, speedup, color=color, lw=2, marker=marker, ms=6.5,
                mec=SURFACE, mew=1.2, label=rouge_type, zorder=3)
        last = speedup[-1]
        value = f"{last:,.0f}×" if last >= 10 else f"{last:.1f}×"
        ax.annotate(f"{rouge_type}  {value}", (lengths[-1], last),
                    xytext=(8, LABEL_NUDGE.get(rouge_type, 0)), textcoords="offset points",
                    va="center", fontsize=9.5, color=TEXT)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(lengths))
    ax.xaxis.set_minor_locator(NullLocator())

    def length_label(x, _):
        if x >= 30000:
            return "35k"
        if x >= 1024:
            return f"{x / 1024:g}k"
        return f"{x:g}"

    ax.xaxis.set_major_formatter(FuncFormatter(length_label))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.6, None)
    ax.set_xlim(lengths[0] / 1.3, lengths[-1] * 3.2)

    ax.set_xlabel("reference document length (tokens)", color=TEXT_2)
    ax.set_ylabel("speedup  (rouge_score time ÷ rapidrouge time)", color=TEXT_2)
    ax.set_title("rapidrouge speedup over rouge_score vs document length",
                 color=TEXT, loc="left", fontsize=12, pad=12)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    legend = ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    for t in legend.get_texts():
        t.set_color(TEXT)

    footnote = (f"use_stemmer=False · identical scores asserted at every point · "
                f"Python {data['python']} · synthetic multi-sentence text")
    fig.text(0.01, 0.01, footnote, color=TEXT_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT_PNG, facecolor=SURFACE)
    print("wrote", OUT_PNG)


if __name__ == "__main__":
    commands = {"bench": bench, "plot": plot}
    command = commands[sys.argv[1]]
    command()
