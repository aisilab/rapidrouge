# rapidrouge

**A fast, pure-Python drop-in replacement for [`rouge-score`](https://pypi.org/project/rouge-score/).**
Change one import and get the same scores:

```diff
-from rouge_score import rouge_scorer
+from rapidrouge import rouge_scorer

 scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
 scorer.score(target, prediction)
```

On a 4k-token document that call takes 2.5 s with `rouge_score` and 25 ms with rapidrouge (101×).
On 90-token summaries it takes 3.2 ms and 0.35 ms (9×). The scores are identical in both cases.

```bash
pip install rapidrouge        # or: uv add rapidrouge
```

rapidrouge has no runtime dependencies. Extras: `rapidrouge[stemmer]` (nltk, for
`use_stemmer=True`), `rapidrouge[aggregate]` (numpy, for `BootstrapAggregator`),
`rapidrouge[full]` (both).

> **Built with AI.** An AI coding agent wrote this code. The reason to trust it is the checks,
> not the author: 60 tests check rapidrouge against `rouge_score` 0.1.2 and a plain DP oracle
> (Hypothesis property tests included), CI runs them on Python 3.10 to 3.15 and on free-threaded
> 3.13t and 3.14t, and every benchmark below asserts identical scores before it reports a time.

## How fast

![rapidrouge speedup over rouge_score vs document length, per rouge type](https://raw.githubusercontent.com/aisilab/rapidrouge/main/docs/speedup_vs_length.png)

Each ROUGE type alone, without the stemmer:

- **`rougeL`**: 11× at 64 tokens, 897× at 35k tokens (93 s → 0.10 s).
- **`rougeLsum`**: 5.5× at 64 tokens, 141× at 35k tokens (83 s → 0.59 s). On a 5k-token text
  without newlines: 1.7 s → 5 ms (337×).
- **`rouge1`, `rouge2`**: 3.0× to 3.5× at every length.
- **Memory**: for `rougeL` on the 35k-token document, the `rouge_score` process peaks at 8.4 GiB
  and the rapidrouge process at 54 MiB.

All four types together on 90-token summaries: 7× without the stemmer, 9× with it.

The documents are synthetic: newline-separated sentences of Zipf-distributed English words, with
a perturbed copy as the prediction. In every comparison both libraries get the same number of
runs and the best run counts. Everything was measured on one machine (Apple Silicon,
Python 3.15.0). Your texts will give other speedups and the same scores.

## How we got here

![time per document pair after each change, from rouge_score to rapidrouge](https://raw.githubusercontent.com/aisilab/rapidrouge/main/docs/progress.png)

The chart starts at `rouge_score` and applies one change per step. Both lines score all four
ROUGE types with the stemmer. Each kept step is one commit of the
[`ladder`](https://github.com/aisilab/rapidrouge/commits/ladder) branch, so you can check out
any step and time it. The last ladder commit is the code of release 0.3.0, apart from the
version string.

Four changes carry almost all of the gain:

| Change | 4k-token documents | 90-token summaries |
|---|---|---|
| Hyyrö bit-parallel LCS length for `rougeL` | 1.9× | 1.2× |
| Bit-parallel `rougeLsum` | 5.8× | 1.2× |
| Porter stems memoized per scorer | 1.6× | 5.6× |
| Lanes: every reference sentence in one big integer | 5.4× | 1.05× |

The other kept steps are flat on these two workloads because they pay off elsewhere. The
tokenizer and n-gram steps are what make `rouge1` and `rouge2` 3× faster. Dropping unshared
tokens helps `rougeL` on texts that share few words, and is slower on near-copies. The
walk-back jump helps a long reference that is one sentence. Position-list masks help
references over 8k tokens. The 4096-token blocks bound memory, and the routing step sends
long or lone sentences to the kernel that is faster for them.

The grey dots are experiments that were measured and rejected. Their code is in
[`experiments/`](https://github.com/aisilab/rapidrouge/tree/main/experiments):

- **Sparse LCS (Hunt-Szymanski)**: 1.4× slower on 4k-token documents. Natural language has too
  many matching word pairs for it.
- **Four kernel micro-optimizations** (lazy masking, skipping steps without a carry, bytearray
  match masks, stripping a common prefix and suffix): within about 1% of the kept code on both
  workloads.
- **Shared-vocabulary projection**: 1% faster on 4k-token documents and 3% slower on summaries,
  so it stayed out.

That folder also holds ideas that are not shipped yet, such as a regex-free tokenizer and
parallel corpus scoring, each with the numbers it measured.

## How it works

ROUGE-L needs the length of the longest common subsequence (LCS) of two token lists.
`rouge_score` fills an n × m table, one Python step per cell. Hyyrö's algorithm keeps one row of
that table as a bit-vector and updates the whole row with an addition, a subtraction and two
bitwise operations. A Python `int` has as many bits as you need, so the row is one integer and
the arithmetic runs in C:

```python
def lcs_length(a, b):
    masks = {}                         # masks[t]: bit i is set where a[i] == t
    for i, token in enumerate(a):
        masks[token] = masks.get(token, 0) | (1 << i)
    ones = (1 << len(a)) - 1
    row = ones                         # one row of the DP table, as one big integer
    for token in b:                    # one step per token of b
        carry = row & masks.get(token, 0)
        row = ((row + carry) | (row - carry)) & ones
    return len(a) - row.bit_count()    # every zero bit is one token of the LCS
```

The shipped kernel in
[`rapidrouge/_pure.py`](https://github.com/aisilab/rapidrouge/blob/main/rapidrouge/_pure.py) is
this loop plus two shortcuts: it drops tokens that only one side has, and it builds the
bit-vector over the shorter text.

ROUGE-Lsum needs more than a length. It needs the exact LCS that `rouge_score` reads back from
its table, with ties broken the same way. rapidrouge keeps the row after each step and repeats
that walk on the rows. It also puts all reference sentences side by side in one integer
("lanes"), so one addition moves every sentence forward.

## Threads and free-threaded Python

rapidrouge supports free-threaded (no-GIL) Python 3.13t and 3.14t. CI runs the full parity
suite on both builds, with the GIL off.

- Many threads can share one `RougeScorer`. The scores stay identical to `rouge_score`.
- With `use_stemmer=True`, the stem memo of a scorer holds at most 65,536 words. When several
  threads add new words at the same time, the memo can grow past that limit, to at most the
  limit times the number of threads.
- `split_summaries=True` calls the nltk sentence splitter. The thread tests do not cover it.

## Reproduce

```bash
git clone https://github.com/aisilab/rapidrouge && cd rapidrouge
uv run --group test pytest                                            # parity with rouge_score
uv run --group test python benchmarks/speedup_vs_length.py bench     # first chart, ~5 min
uv run --group test python benchmarks/progress.py bench              # second chart, ~6 min
uv run --group test python benchmarks/readme_numbers.py              # the other numbers, ~3 min
uv run --group analysis python benchmarks/speedup_vs_length.py plot
uv run --group analysis python benchmarks/progress.py plot
```

The corpus reads `/usr/share/dict/words`. The 35k-token runs of `rouge_score` need about 9 GB of
free memory. The results behind this README are committed as JSON in
[`benchmarks/`](https://github.com/aisilab/rapidrouge/tree/main/benchmarks).

## Limits

- The smallest gains: `rouge1` and `rouge2` alone are 3.0× to 3.5× faster at any length, and all
  four types together on 90-token summaries are 7× to 9× faster.
- `BootstrapAggregator` is the same algorithm as in `rouge_score`, and `split_summaries=True`
  still calls the nltk sentence splitter. Neither is faster.
- The benchmark texts are synthetic and the numbers are from one machine.
- It is pure Python. A C extension could be faster. rapidrouge keeps zero dependencies and
  identical scores instead.

## References

- H. Hyyrö. [Bit-parallel LCS-length computation revisited](https://researchr.org/publication/Hyyro04%3A0).
  Proc. 15th Australasian Workshop on Combinatorial Algorithms (AWOCA), pp. 16-27, 2004. The
  algorithm rapidrouge uses.
- H. Hyyrö. [Mining bit-parallel LCS-length algorithms](https://doi.org/10.1007/978-3-319-67428-5_18).
  SPIRE 2017. Compares the bit-parallel LCS algorithms.
- C.-Y. Lin. [ROUGE: A package for automatic evaluation of summaries](https://aclanthology.org/W04-1013/).
  ACL Workshop, 2004.

## License

Apache-2.0. Portions derived from `rouge_score` (Apache-2.0); see `NOTICE`.
