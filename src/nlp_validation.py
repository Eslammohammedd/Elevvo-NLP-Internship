"""Text dataset validation utilities for Elevvo NLP workflows."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class TextValidationReport:
    """Summary of text-corpus hygiene checks."""

    total_records: int
    empty_or_missing: int
    duplicate_texts: int
    min_tokens: int
    max_tokens: int
    mean_tokens: float


def validate_text_corpus(texts: Iterable[str | None], labels: Sequence[object] | None = None) -> TextValidationReport:
    """Validate text records for missing/empty entries, duplicates, length stats, and label alignment."""
    items = list(texts)
    if labels is not None and len(labels) != len(items):
        raise ValueError(f"Length mismatch: {len(items)} texts vs {len(labels)} labels.")

    empty = 0
    seen: set[str] = set()
    dups = 0
    lengths: list[int] = []

    for raw in items:
        if raw is None or not str(raw).strip():
            empty += 1
            continue
        cleaned = str(raw).strip()
        if cleaned in seen:
            dups += 1
        else:
            seen.add(cleaned)
        lengths.append(len(cleaned.split()))

    return TextValidationReport(
        total_records=len(items),
        empty_or_missing=empty,
        duplicate_texts=dups,
        min_tokens=min(lengths) if lengths else 0,
        max_tokens=max(lengths) if lengths else 0,
        mean_tokens=round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
    )
