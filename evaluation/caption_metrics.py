"""Caption metrics used in DriveSafe Table II."""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterable


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def bleu1(reference: str, hypothesis: str) -> float:
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0
    overlap = sum(1 for token in hyp_tokens if token in ref_tokens)
    return overlap / len(hyp_tokens)


def rouge_l(reference: str, hypothesis: str) -> float:
    ref = _tokenize(reference)
    hyp = _tokenize(hypothesis)
    if not ref or not hyp:
        return 0.0

    table = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    lcs = table[-1][-1]
    precision = lcs / len(hyp)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


@contextlib.contextmanager
def _stdout_to_stderr():
    """Send fd-level stdout to stderr so Java subprocess logs don't corrupt JSON output."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def coco_caption_metrics(
    pairs: list[tuple[str, str]],
    include_spice: bool = True,
) -> dict[str, float | None]:
    """Corpus-level CIDEr, METEOR and SPICE via pycocoevalcap.

    CIDEr relies on corpus IDF statistics, so these are computed over the
    whole set rather than averaged per pair. METEOR and SPICE require Java;
    SPICE also downloads Stanford CoreNLP on first use. A metric that cannot
    be computed is reported as None with a warning on stderr.
    """
    results: dict[str, float | None] = {"cider": None, "meteor": None}
    if include_spice:
        results["spice"] = None
    if not pairs:
        return results

    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.spice.spice import Spice
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except ImportError:
        print("warning: pycocoevalcap not installed; skipping CIDEr/METEOR/SPICE", file=sys.stderr)
        return results

    refs = {i: [{"caption": ref}] for i, (ref, _) in enumerate(pairs)}
    hyps = {i: [{"caption": hyp}] for i, (_, hyp) in enumerate(pairs)}
    with _stdout_to_stderr():
        try:
            tokenizer = PTBTokenizer()
            refs = tokenizer.tokenize(refs)
            hyps = tokenizer.tokenize(hyps)
        except Exception as exc:  # Java missing or tokenizer failure
            print(f"warning: PTB tokenization failed ({exc}); skipping CIDEr/METEOR/SPICE", file=sys.stderr)
            return results

        scorers = [("cider", Cider), ("meteor", Meteor)]
        if include_spice:
            scorers.append(("spice", Spice))
        for name, scorer_cls in scorers:
            try:
                score, _ = scorer_cls().compute_score(refs, hyps)
                results[name] = float(score)
            except Exception as exc:
                print(f"warning: {name} failed ({exc})", file=sys.stderr)
    return results


def evaluate_captions(
    pairs: Iterable[tuple[str, str]],
    include_spice: bool = True,
) -> dict[str, float | None]:
    pairs = list(pairs)
    scores = {"bleu1": [], "rouge_l": []}
    for reference, hypothesis in pairs:
        scores["bleu1"].append(bleu1(reference, hypothesis))
        scores["rouge_l"].append(rouge_l(reference, hypothesis))

    report: dict[str, float | None] = {
        metric: (sum(values) / len(values) if values else 0.0)
        for metric, values in scores.items()
    }
    report.update(coco_caption_metrics(pairs, include_spice=include_spice))
    return report
