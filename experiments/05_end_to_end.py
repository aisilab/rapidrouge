"""End-to-end worth of all dreams together: DreamScorer vs shipped rapidrouge vs rouge_score."""
from __future__ import annotations

import random

from _common import best_of, pairs_for
from dream_scorer import DreamScorer
from rouge_score import rouge_scorer as rs

from rapidrouge import rouge_scorer

# The two non-ASCII characters whose lower() is ASCII. Written as escapes on
# purpose: U+212A (Kelvin sign) cannot be told from the letter K on screen.
KELVIN, DOTTED_I = "\u212a", "\u0130"
VOCAB = ["the", "cat", "sat", "on", "mat", "dog", "ran", "running", "quickly", "and", "fox",
         "jumps", "over", "lazy", "a", "of", "to", "in", "is", "was", "1999", "Generously",
         "ponies", "caresses", "K", "kelvin", "it", "é", "—"]
# Words that send a text down the regex fallback. Rare on purpose, so that both
# the fallback and the translate path see a large share of the random texts.
SPECIAL = [KELVIN, KELVIN + "elvin", DOTTED_I + "t", "a" + DOTTED_I]


def _word(rng):
    return rng.choice(SPECIAL) if rng.random() < 0.03 else rng.choice(VOCAB)


def _doc(rng, max_sents=6):
    lines = []
    for _ in range(rng.randint(0, max_sents)):
        line = " ".join(_word(rng) for _ in range(rng.randint(0, 15)))
        if rng.random() < 0.5:
            line = line.capitalize() + rng.choice([".", "!", "?", ",", "..."])
        lines.append(line)
    return rng.choice(["\n", "\n", "\n\n", " "]).join(lines)


def parity():
    types = ["rouge1", "rouge2", "rouge3", "rouge9", "rougeL", "rougeLsum"]
    pairs = fallback_texts = 0
    for use_stemmer in (False, True):
        for subset in (types, ["rougeLsum"], ["rougeL"], ["rouge1", "rougeLsum"],
                       ["rougeLsum", "rougeL"], ["rouge2"],
                       [b"rouge1", "rougeLsum", b"rouge2"]):  # bytes names: parent path
            ours = DreamScorer(subset, use_stemmer=use_stemmer)
            theirs = rs.RougeScorer(subset, use_stemmer=use_stemmer)
            rng = random.Random(f"{use_stemmer}{subset}")
            for _ in range(3000):
                t, p = _doc(rng), _doc(rng)
                assert ours.score(t, p) == theirs.score(t, p), (subset, use_stemmer, t, p)
                pairs += 1
                fallback_texts += sum(KELVIN in text or DOTTED_I in text for text in (t, p))
            for t, p in [("", ""), ("", "a"), ("a", ""), ("\n\n", "a\n"), ("...", "a b"),
                         (b"The cat\nsat", b"the cat sat"),
                         (KELVIN + "K " + DOTTED_I + "t", "kk it"),
                         (KELVIN + "elvin scale", "kelvin scale"),
                         ("a\n...\nb", "a b")]:
                assert ours.score(t, p) == theirs.score(t, p), (subset, t, p)
    # Names the reference rejects must be rejected the same way.
    for bad in ([b"rougeL"], ["rougeX"], ["rouge1", b"rougeLsum"]):
        errors = []
        for cls in (DreamScorer, rs.RougeScorer):
            try:
                cls(bad).score("a b", "a b")
                errors.append(None)
            except ValueError as error:
                errors.append(str(error))
        assert errors[0] is not None and errors[0] == errors[1], (bad, errors)
    # Guard the coverage itself: both tokenizer paths must really have been taken.
    texts = 2 * pairs
    assert texts // 5 < fallback_texts < texts - texts // 5, (fallback_texts, texts)
    print(f"DreamScorer parity vs rouge_score OK ({pairs} random document pairs, stemmed and"
          f" unstemmed; {fallback_texts} of {texts} texts hold U+212A or U+0130 and take the"
          f" regex fallback)")


def timing():
    all4 = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    print(f"{'workload':34} {'rouge_score':>12} {'rapidrouge':>12} {'dream':>12}"
          f" {'dream vs rapid':>15} {'dream vs rouge_score':>21}")
    rows = []
    for n in (64, 256, 1024, 4096):
        pairs = pairs_for(n)
        rows.append((f"all 4 types, {n} tokens, multi-line", all4, False, pairs))
    pairs64 = pairs_for(64)
    flat = [(t.replace("\n", " "), p.replace("\n", " ")) for t, p in pairs64]
    rows.append(("all 4 types, 64 tokens, no newlines", all4, False, flat))
    rows.append(("all 4 types, 64 tokens, stemmed", all4, True, pairs64))
    rows.append(("rouge1+rouge2+rougeL, 64 tokens", all4[:3], False, pairs64))
    rows.append(("rougeLsum only, 1024 tokens", ["rougeLsum"], False, pairs_for(1024)))
    for label, types, stem, pairs in rows:
        ref = rs.RougeScorer(types, use_stemmer=stem)
        cur = rouge_scorer.RougeScorer(types, use_stemmer=stem)
        new = DreamScorer(types, use_stemmer=stem)
        want = [ref.score(t, p) for t, p in pairs]
        assert want == [cur.score(t, p) for t, p in pairs] == [new.score(t, p) for t, p in pairs]
        us = lambda s: s / len(pairs) * 1e6  # noqa: E731
        a = us(best_of(lambda: [ref.score(t, p) for t, p in pairs], 0.5, 20))
        b = us(best_of(lambda: [cur.score(t, p) for t, p in pairs], 0.5))
        c = us(best_of(lambda: [new.score(t, p) for t, p in pairs], 0.5))
        print(f"{label:34} {a:10.0f}us {b:10.1f}us {c:10.1f}us {b / c:14.2f}x {a / c:20.1f}x",
              flush=True)


if __name__ == "__main__":
    parity()
    timing()
