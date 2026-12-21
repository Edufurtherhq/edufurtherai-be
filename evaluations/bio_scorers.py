"""Scores for one bio, and the rule that decides whether a prompt version wins.

Code scores first: they are free, exact and cannot drift. Each is a number in
[0, 1], higher is better, computed from the model's raw reply after the same
repair and validation the router applies (`normalize_output`,
`validate_candidate`), so a score never disagrees with what a caller would
have received. A reply the router would refuse scores 0 on everything.

The judge's scores (`app/domain/judge.py`) sit beside these. `verdict` compares two
runs: a candidate wins only if no item failed in either run, it is no worse
on any code score, and it is better on the judge's overall score.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from app.domain.ai_router import (
    MAX_BIO_CHARS,
    Task,
    bio_needs_repair,
    normalize_output,
    validate_candidate,
)

#: The code scores, in report order. All gate a promotion.
CODE_SCORES = (
    "valid",
    "clean_first_time",
    "facts_covered",
    "nothing_forbidden",
    "first_person",
    "no_placeholder",
    "within_length",
)
#: The judge score a candidate must improve on.
JUDGE_SCORE = "judge_overall"

#: "I" only as a capital; "my" and "me" at any case, so "My home is Ghana" counts.
_FIRST_PERSON = re.compile(r"\b(?:I|I'm|I've|I'd|[Mm]y|[Mm]e)\b")
#: Typographic quotes and apostrophes, folded to ASCII before matching.
_QUOTES = str.maketrans(
    {
        "\N{RIGHT SINGLE QUOTATION MARK}": "'",
        "\N{LEFT SINGLE QUOTATION MARK}": "'",
        "\N{LEFT DOUBLE QUOTATION MARK}": '"',
        "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
    }
)


def _fold(value: str) -> str:
    return unicodedata.normalize("NFC", value).translate(_QUOTES)


#: What leaks when a template or a missing value reaches the text.
_PLACEHOLDER = re.compile(r"\b(?:null|N/A|undefined)\b|[{}]|\[[^\]]*\]")


def mentions(text: str, phrase: str) -> bool:
    """Whether `phrase` appears as a word or phrase, plural allowed: "visa"
    matches "visas". Case-insensitive, except an all-capitals acronym (US, UK,
    MBA, CV), which must match exactly, so "US" is never the word "us".
    Word boundaries apply only at a phrase's word edges, so symbols such as
    "**" or "!!!" match wherever they appear, even right after a word."""
    text, phrase = _fold(text), _fold(phrase)
    if not phrase:
        return False
    start = r"(?<!\w)" if re.match(r"\w", phrase) else ""
    end = r"(?:s|es)?(?!\w)" if re.search(r"\w$", phrase) else ""
    pattern = start + re.escape(phrase) + end
    flags = 0 if phrase.isupper() else re.IGNORECASE
    return re.search(pattern, text, flags) is not None


def bio_text(task: Task, raw: Any) -> str | None:
    """The bio a caller would have received, or None if the router refuses it."""
    output = normalize_output(task, raw)
    if not validate_candidate(task, output):
        return None
    text = output["text"]
    return text if isinstance(text, str) else None


def score_bio(task: Task, raw: Any, expected: Mapping[str, Any] | None) -> dict[str, float]:
    """Every code score for one reply. `expected` comes from the dataset and is
    read defensively: a malformed field counts as empty, never as a crash."""
    text = bio_text(task, raw)
    if text is None:
        return dict.fromkeys(CODE_SCORES, 0.0)
    expected = expected if isinstance(expected, Mapping) else {}
    groups = [g for g in _list(expected.get("must_mention")) if _strings(g)]
    covered = sum(any(mentions(text, p) for p in _strings(g)) for g in groups)
    forbidden = _strings(expected.get("must_not_mention"))
    limit = expected.get("max_chars")
    limit = limit if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0 else None
    raw_text = raw.get("text") if isinstance(raw, dict) else None
    return {
        "valid": 1.0,
        # The owner's no em dash, no emoji rule obeyed without repair.
        "clean_first_time": float(isinstance(raw_text, str) and not bio_needs_repair(raw_text)),
        "facts_covered": covered / len(groups) if groups else 1.0,
        "nothing_forbidden": float(not any(mentions(text, p) for p in forbidden)),
        "first_person": float(_FIRST_PERSON.search(text) is not None),
        "no_placeholder": float(_PLACEHOLDER.search(text) is None),
        "within_length": float(len(text) <= min(MAX_BIO_CHARS, limit or MAX_BIO_CHARS)),
    }


def means(rows: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """The mean of each score over the rows that have it."""
    totals: dict[str, list[float]] = {}
    for row in rows:
        for name, value in row.items():
            totals.setdefault(name, []).append(value)
    return {name: sum(values) / len(values) for name, values in totals.items()}


def verdict(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    *,
    failures: int,
    judged: bool,
) -> tuple[bool, str]:
    """Whether the candidate should be promoted, and why in one line.

    Never promotes on an incomplete run (any item failed, was refused by the
    budget or went unjudged), without the judge, or on a tie.
    """
    if failures:
        return False, f"{failures} item(s) failed or were not scored; rerun before deciding"
    if not judged:
        return False, "no judge scores: run with the judge to decide"
    for name in CODE_SCORES:
        if candidate.get(name, 0.0) < baseline.get(name, 0.0) - 1e-9:
            return False, f"worse on {name}"
    if candidate.get(JUDGE_SCORE, 0.0) <= baseline.get(JUDGE_SCORE, 0.0):
        return False, f"not better on {JUDGE_SCORE}"
    return True, "no worse on every code score and better on the judge"


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _strings(value: Any) -> list[str]:
    return [item for item in _list(value) if isinstance(item, str) and item.strip()]
