"""What each change gained -> docs/progress.png.

    uv run --group test python benchmarks/progress.py bench      # JSON, ~6 min
    uv run --group analysis python benchmarks/progress.py plot   # JSON -> PNG

Every kept step is one commit of the `ladder` branch: the perf history of
rapidrouge applied one change at a time, from the v0.2.0 code to the 0.3.0
code. The last ladder commit has the rapidrouge/ tree of the 0.3.0 release,
apart from the version string. `bench` extracts
rapidrouge/ at each commit and times it in a new process. A rejected step is an
experiment from experiments/, put into the scorer of the step it was tried on.

Two workloads on the synthetic corpus (corpus.py), both with
RougeScorer([rouge1, rouge2, rougeL, rougeLsum], use_stemmer=True): long
documents and short summaries. One timed pass makes a new scorer and scores
every pair, so the stem memo starts empty. Each step must return the scores of
rouge_score on both workloads and on a set of small random documents. The
whole sweep runs ROUNDS times with PASSES passes each, the same for
rouge_score and for every step, and the best pass counts. The rounds are there
so that other work on the machine does not decide a result.
"""

from __future__ import annotations

import functools
import importlib
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from corpus import make_pair

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "benchmarks" / "progress.json"
OUT_PNG = ROOT / "docs" / "progress.png"
BRANCH = "ladder"
TYPES = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
# name -> (tokens per document, number of pairs)
WORKLOADS = {"long": (4096, 4), "short": (80, 256)}
ROUNDS = 3
PASSES = 3


# ------------------------------------------------------------------- rejected steps
def _kernel(module, **flags):
    return functools.partial(module.lcs_length_v2, **flags)


def _projection(module):
    return lambda ref_sent, can_sent, token_cnts_c: module.union_hits_common(ref_sent, can_sent)


# name -> (chart label, kept step it was tried on, experiment module, the
# rouge_scorer function it replaces, how to build the replacement).
REJECTED = {
    "lazy_mask": ("lazy masking", 8, "03_lcs_kernel", "lcs_length",
                  lambda m: _kernel(m, skip=False, bytearray_masks=False, affix=False)),
    "carry_skip": ("+ skip steps without a carry", 8, "03_lcs_kernel", "lcs_length",
                   lambda m: _kernel(m, bytearray_masks=False, affix=False)),
    "bytearray_masks": ("+ bytearray match masks", 8, "03_lcs_kernel", "lcs_length",
                        lambda m: _kernel(m, affix=False)),
    "affix": ("+ strip common prefix and suffix", 8, "03_lcs_kernel", "lcs_length", _kernel),
    "hunt_szymanski": ("sparse LCS (Hunt-Szymanski)", 8, "08_sparse_lcs_rejected", "lcs_length",
                       lambda m: m.lcs_hunt_szymanski),
    "projection": ("shared-vocabulary projection", 11, "09_common_projection", "_union_hits",
                   _projection),
}


# --------------------------------------------------------------------------- bench
def _fuzz_pairs(count=400):
    """Small random documents: empty lines, repeats, ties, stems."""
    rng = random.Random(11)
    vocab = ("the cat sat on mat dog ran running quickly and fox jumps over lazy a of to in is "
             "was 1999 generously ponies caresses kelvin it summaries scoring tokens").split()

    def sentence(max_len):
        n_words = rng.randint(0, max_len)
        return " ".join(rng.choice(vocab) for _ in range(n_words))

    def doc(max_sents, max_len):
        n_sents = rng.randint(0, max_sents)
        return "\n".join(sentence(max_len) for _ in range(n_sents))

    sizes = [(40, 60) if i % 40 == 0 else (6, 14) for i in range(count)]
    return [(doc(*size), doc(*size)) for size in sizes]


def _plain(scores):
    """Scores as plain tuples, so both libraries compare and pickle the same way."""
    return [{rouge_type: tuple(score) for rouge_type, score in s.items()} for s in scores]


def _time_passes(make_scorer, pairs, passes=PASSES):
    """(best seconds per pair of `passes` passes, scores of the last). A new scorer each pass."""
    best = float("inf")
    for _ in range(passes):
        scorer = make_scorer()
        t = time.perf_counter()
        scores = [scorer.score(target, prediction) for target, prediction in pairs]
        best = min(best, time.perf_counter() - t)
    return best / len(pairs), _plain(scores)


def _ref(*names):
    """The first of `names` that this clone has (a fresh clone has only origin/<branch>)."""
    for name in names:
        found = subprocess.run(["git", "rev-parse", "--verify", "--quiet", name], cwd=ROOT,
                               capture_output=True)
        if found.returncode == 0:
            return name
    raise SystemExit(f"This clone has no `{names[0]}` branch: git fetch origin {names[0]}")


def _ladder(branch):
    """[(sha, label)] of the plotted ladder commits, oldest first."""
    main_ref = _ref("main", "origin/main")
    branch_ref = _ref(branch, f"origin/{branch}")
    span = f"{main_ref}..{branch_ref}"
    log = subprocess.run(["git", "log", "--reverse", "--format=%h%x09%s", span],
                         cwd=ROOT, check=True, capture_output=True, text=True).stdout
    steps = [line.split("\t", 1) for line in log.splitlines()]
    return [(sha, subject.removeprefix("ladder: ")) for sha, subject in steps
            if subject.startswith("ladder: ")]


def _run_worker(tmp, sha, variant=""):
    """Time rapidrouge at commit `sha` (with a rejected variant, if given) in a new process."""
    tree = tmp / sha
    if not tree.exists():
        tree.mkdir()
        archive = subprocess.run(["git", "archive", sha, "rapidrouge"], cwd=ROOT, check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
    env = dict(os.environ, PYTHONPATH=str(tree))
    command = [sys.executable, "-B", __file__, "worker", str(tree), str(tmp / "expected.pkl"),
               variant]
    done = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    return json.loads(done.stdout)


def worker(tree, expected_path, variant):
    import rapidrouge
    from rapidrouge import rouge_scorer

    assert Path(rapidrouge.__file__).is_relative_to(tree), rapidrouge.__file__
    with open(expected_path, "rb") as f:
        data = pickle.load(f)
    if variant:
        _, _, module, target, build = REJECTED[variant]
        sys.path.insert(0, str(ROOT / "experiments"))
        experiment = importlib.import_module(module)
        replacement = build(experiment)
        setattr(rouge_scorer, target, replacement)

    def make_scorer():
        return rouge_scorer.RougeScorer(TYPES, use_stemmer=True)

    scorer = make_scorer()
    fuzz_pairs = data["work"]["fuzz"]
    fuzz_scores = [scorer.score(target, prediction) for target, prediction in fuzz_pairs]
    fuzz = _plain(fuzz_scores)
    assert fuzz == data["expected"]["fuzz"], "random documents: scores differ from rouge_score"
    times = {}
    for name in WORKLOADS:
        times[name], scores = _time_passes(make_scorer, data["work"][name])
        assert scores == data["expected"][name], f"{name}: scores differ from rouge_score"
    print(json.dumps(times))


def bench(branch=BRANCH, rounds=ROUNDS):
    from rouge_score import rouge_scorer as reference

    def make_reference():
        return reference.RougeScorer(TYPES, use_stemmer=True)

    work = {name: [make_pair(tokens, seed) for seed in range(pairs)]
            for name, (tokens, pairs) in WORKLOADS.items()}
    sizes = {}  # name -> mean reference tokens per pair
    for name, pairs in work.items():
        reference_tokens = sum(len(t.split()) for t, _ in pairs)
        sizes[name] = round(reference_tokens / len(pairs))
    work["fuzz"] = _fuzz_pairs()
    scorer = make_reference()
    fuzz_scores = [scorer.score(t, p) for t, p in work["fuzz"]]
    expected = {"fuzz": _plain(fuzz_scores)}

    # The sweep, in chart order: each kept commit, then what was rejected on it.
    steps = []
    for number, (sha, label) in enumerate(_ladder(branch), 1):
        steps.append({"kind": "kept", "label": label, "sha": sha})
        for name, (reject_label, tried_on, module, _, _) in REJECTED.items():
            if tried_on == number:
                steps.append({"kind": "rejected", "label": reject_label, "sha": sha,
                              "variant": name, "experiment": f"{module}.py"})

    baseline = dict.fromkeys(WORKLOADS, float("inf"))
    tmp = Path(tempfile.mkdtemp(prefix="rapidrouge-progress-"))
    try:
        for round_number in range(1, int(rounds) + 1):
            for name in WORKLOADS:
                seconds, scores = _time_passes(make_reference, work[name])
                assert expected.setdefault(name, scores) == scores
                baseline[name] = min(baseline[name], seconds)
            if round_number == 1:
                with open(tmp / "expected.pkl", "wb") as f:
                    pickle.dump({"work": work, "expected": expected}, f)
            for step in steps:
                times = _run_worker(tmp, step["sha"], step.get("variant", ""))
                for name in WORKLOADS:
                    step[name] = min(times[name], step.get(name, float("inf")))
            print(f"round {round_number} of {rounds} done", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for name in WORKLOADS:
        print(f"rouge_score  {name:5} {baseline[name] * 1e3:10.3f} ms per pair")
    for step in steps:
        long_speedup = baseline["long"] / step["long"]
        short_speedup = baseline["short"] / step["short"]
        print(f"{step['kind']:8} {step['sha']}  long x{long_speedup:7.1f}  "
              f"short x{short_speedup:6.1f}  {step['label']}")
    workloads = {name: {"tokens": sizes[name], "pairs": n_pairs}
                 for name, (_, n_pairs) in WORKLOADS.items()}
    results = {
        "python": sys.version.split()[0],
        "branch": branch,
        "rounds": int(rounds),
        "passes": PASSES,
        "workloads": workloads,
        "baseline": baseline,
        "steps": steps,
    }
    OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
    print("wrote", OUT_JSON)


# --------------------------------------------------------------------------- plot
def _factor(x):
    return f"{x:,.0f}×" if x >= 10 else f"{x:.1f}×"


def _ms(seconds):
    ms = seconds * 1e3
    return f"{ms:,.0f} ms" if ms >= 10 else f"{ms:.2g} ms"


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    from speedup_vs_length import GRID, PALETTE, SURFACE, TEXT, TEXT_2

    data = json.loads(OUT_JSON.read_text())
    steps, baseline = data["steps"], data["baseline"]
    long_color, short_color, rejected_color = PALETTE[0], PALETTE[1], "#a3a3a3"
    halo = [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]

    # x = experiment number; 0 is rouge_score itself. y = milliseconds per pair.
    kept = [(x, s) for x, s in enumerate(steps, 1) if s["kind"] == "kept"]
    rejected = [(x, s) for x, s in enumerate(steps, 1) if s["kind"] == "rejected"]
    last_x = len(steps)
    end_x = last_x + 0.6
    tokens = {name: load["tokens"] for name, load in data["workloads"].items()}
    sizes = {"long": f"{round(tokens['long'] / 1000)}k-token documents",
             "short": f"{tokens['short']}-token summaries"}

    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for name, color, marker in (("long", long_color, "o"), ("short", short_color, "s")):
        xs = [0] + [x for x, _ in kept]
        ys = [baseline[name] * 1e3] + [s[name] * 1e3 for _, s in kept]
        what = f"kept: {sizes[name]}"
        start_ms = ys[0]
        end_ms = ys[-1]
        marker_size = 8 if name == "long" else 6.5
        ax.step(xs + [end_x], ys + [end_ms], where="post", color=color, lw=2, zorder=2)
        ax.plot(xs, ys, ls="none", marker=marker, ms=marker_size, color=color,
                mec=SURFACE, mew=1.5, zorder=5, label=what)
        total_gain = start_ms / end_ms
        ax.annotate(f"{_ms(end_ms / 1e3)}  ·  {_factor(total_gain)} faster", (end_x, end_ms),
                    xytext=(7, 0), textcoords="offset points", va="center", fontsize=10,
                    color=TEXT, fontweight="bold")
        above = name == "long"  # the short line's start has free space only below it
        label_offset = (5, 7 if above else -15)
        label_rotation = 30 if above else 0
        label_va = "bottom" if above else "top"
        ax.annotate(f"rouge_score 0.1.2: {_ms(start_ms / 1e3)}", (0, start_ms),
                    xytext=label_offset, textcoords="offset points",
                    rotation=label_rotation, rotation_mode="anchor", ha="left",
                    va=label_va, fontsize=8.5, color=TEXT_2,
                    path_effects=halo, zorder=3)
        if name == "short":  # the long line gets full labels below
            for x, y, before in zip(xs[1:], ys[1:], ys):
                gain = before / y
                if gain >= 1.15:
                    ax.annotate(_factor(gain), (x, y), xytext=(6, 6),
                                textcoords="offset points", ha="left", va="bottom",
                                fontsize=8.5, color=TEXT, path_effects=halo, zorder=3)

    rejected_xs = [x for x, _ in rejected]
    rejected_ms = [s["long"] * 1e3 for _, s in rejected]
    ax.plot(rejected_xs, rejected_ms, ls="none",
            marker="o", ms=5.5, color=rejected_color, mec=SURFACE, mew=1, zorder=4,
            label=f"rejected: {sizes['long']}")

    # Each kept change, with what it gained over the step before it (long documents).
    before = baseline["long"]
    for x, s in kept:
        gain = before / s["long"]
        change = s["label"].split(" (")[0]
        gain_note = f"   {_factor(gain)}" if gain >= 1.1 else ""
        text = change + gain_note
        ax.annotate(text, (x, s["long"] * 1e3), xytext=(5, 7), textcoords="offset points",
                    rotation=30, rotation_mode="anchor", ha="left", va="bottom", fontsize=8.5,
                    color=TEXT, path_effects=halo, zorder=3)
        before = s["long"]
    # A rejected step gets a name only where it is clearly off the kept line.
    for x, s in rejected:
        on_line = min(k["long"] for kx, k in kept if kx < x)
        if s["long"] > 1.2 * on_line:
            ax.annotate(s["label"], (x, s["long"] * 1e3), xytext=(-7, 5),
                        textcoords="offset points", ha="right", va="bottom", fontsize=8,
                        color=TEXT_2, path_effects=halo, zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(0.15, 90000)  # the space above the data holds the labels
    ax.set_xlim(-0.6, last_x + 6.5)
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f} ms"))
    ax.xaxis.set_major_locator(FixedLocator(range(0, last_x + 1)))
    ax.set_xlabel("experiment #", color=TEXT_2)
    ax.set_ylabel("time per document pair  (log scale, lower is better)", color=TEXT_2)
    ax.set_title(f"rapidrouge progress: {len(steps)} experiments, {len(kept)} kept",
                 color=TEXT, loc="left", fontsize=12.5, pad=12)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    legend = ax.legend(loc="upper left", bbox_to_anchor=(0.31, 0.44), frameon=False,
                       fontsize=9.5)
    for t in legend.get_texts():
        t.set_color(TEXT)

    footnote = ("rouge1 + rouge2 + rougeL + rougeLsum together · use_stemmer=True · identical "
                f"scores asserted at every step · Python {data['python']} · synthetic text · "
                f"each kept step is a commit of the `{data['branch']}` branch")
    fig.text(0.01, 0.01, footnote, color=TEXT_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT_PNG, facecolor=SURFACE)
    print("wrote", OUT_PNG)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(*sys.argv[2:5])
    else:
        commands = {"bench": bench, "plot": plot}
        command = commands[sys.argv[1]]
        command(*sys.argv[2:])
