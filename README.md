# rapidrouge

> ⚠️⚠️⚠️ This repository was build with AI ⚠️⚠️⚠️

**A fast, pure-Python drop-in replacement for [`rouge-score`](https://pypi.org/project/rouge-score/).**

```bash
uv add rapidrouge          # pure-Python, ZERO runtime deps — installs anywhere
```

Optional extras: `rapidrouge[stemmer]` (nltk, for `use_stemmer=True`),
`rapidrouge[aggregate]` (numpy, for `BootstrapAggregator`), or `rapidrouge[full]`.

Same import, same results as `rouge_score` 0.1.2 — ROUGE-L's
LCS length is computed with the **Hyyrö bit-parallel algorithm** ([[1]](https://link.springer.com/content/pdf/10.1007/s00453-004-1108-z.pdf), [[2]](https://www.researchgate.net/profile/Jorma-Tarhio/publication/221314026_String_Matching_with_Stopper_Encoding_and_Code_Splitting/links/544ba6dc0cf2bcc9b1d6bdb5/String-Matching-with-Stopper-Encoding-and-Code-Splitting.pdf#page=211), [[3]](https://d1wqtxts1xzle7.cloudfront.net/39402556/psc02-libre.pdf?1445710147=&response-content-disposition=inline%3B+filename%3DA_Bit_Vector_Algorithm_for_Computing_Lev.pdf&Expires=1781780939&Signature=EUi-oiaBm3ekIV2LX8WIm-mhMh4lcqnq34FcWhGJ7tkWZ-dFYbEuC817~1DLghbEV6KlagJLi1kMUqCZVi0nPR6xzE31CC3QW1v4XwjZ0TMweD9rxbjr2HowUr1Nf6frF-XC6x2Wb674mXbA3FytUfJaTj6y4VQYFZpJgnk5xCOY73JLWmt~AWh8F5uI1K-4q~di-3KJlJEgcF2J03KfYUHuMWdbuc63euL2JglDF-96cxNaElgGiOVykbwL7Kjfbun9AO4J0zhaBhMARD3J4RXP-tNe-IzO70yTegAXdVTXOOvqwApbeMx2ZWYPb4rLuvWDrS2i~MsVIdvRwYXdNg__&Key-Pair-Id=APKAJLOHF5GGSLRBV4ZA)), so it's far faster
on long documents:

```python
from rapidrouge import rouge_scorer
scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)
scorer.score("the quick brown fox", "quick brown the fox")["rougeL"].fmeasure  # 0.75
```

## Threads and free-threaded Python

rapidrouge supports free-threaded (no-GIL) Python 3.13t and 3.14t. CI runs the full parity
suite on both builds, with the GIL off.

- Many threads can share one `RougeScorer`. The scores stay identical to `rouge_score`.
- With `use_stemmer=True`, the stem memo of a scorer holds at most 65,536 words. When several
  threads add new words at the same time, the memo can grow past that limit, to at most the
  limit times the number of threads.
- `split_summaries=True` calls the nltk sentence splitter. The thread tests do not cover it.

## Benchmarks

ROUGE-L is where the bit-parallel kernel pays off, and the win **grows with document length**. From ~10× on a sentence to **~900× on a 35k-token document** (113 ms vs ~104 s), with results identical to `rouge_score`:

![rapidrouge speedup over rouge_score vs document length, per rouge type](docs/speedup_vs_length.png)

It's a memory win too: the reference fills an O(n·m) DP table (~9.8 GB at 35k tokens), while rapidrouge's LCS is O(n).

The other scores are faster too, with the same results:

- **`rougeLsum`** uses the same bit-parallel kernel, extended to recover exactly the LCS that
  `rouge_score`'s table backtrack picks (ties included): ~5–10× on multi-sentence text (see the
  chart), and hundreds of times faster on long text without newlines (5k tokens: 1.5 s → 4.5 ms).
- **`rouge1`/`rouge2`**: ~3.3× at every length, from a one-pass tokenizer and C-level n-gram
  counting.
- **`use_stemmer=True`**: Porter stems are memoized per scorer, so stemmed scoring is ~5–20×
  faster than `rouge_score`; the more the vocabulary repeats, the bigger the win.

(All four types together on ~80-token, 4-sentence summaries: ~5.6× unstemmed, ~12× stemmed.
Chart and numbers: synthetic Zipf-distributed English text in newline-separated sentences,
`use_stemmer=False` unless stated, identical scores asserted at every point, Python 3.15,
Apple Silicon.)


## License

Apache-2.0. Portions derived from `rouge_score` (Apache-2.0); see `NOTICE`.
