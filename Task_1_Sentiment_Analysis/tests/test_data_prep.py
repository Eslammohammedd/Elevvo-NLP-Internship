"""Dataset preparation, missing CSV, and schema validation tests for Task 1 (Sentiment Analysis)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest


def validate_sentiment_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"review", "sentiment"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Incomplete schema, missing columns: {sorted(missing_cols)}")
    if df.empty or df["review"].dropna().empty:
        raise ValueError("Dataset CSV is empty or incomplete cache")
    return df


def test_task1_dataset_missing_incomplete_and_valid_schema(tmp_path: Path) -> None:
    missing = tmp_path / "missing_imdb.csv"
    with pytest.raises(FileNotFoundError):
        validate_sentiment_csv(missing)

    bad_schema = tmp_path / "bad.csv"
    bad_schema.write_text("text_only\nhello world\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete schema"):
        validate_sentiment_csv(bad_schema)

    empty_cache = tmp_path / "empty.csv"
    empty_cache.write_text("review,sentiment\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        validate_sentiment_csv(empty_cache)

    valid = tmp_path / "valid.csv"
    valid.write_text("review,sentiment\nGreat film!,positive\nPoor script,negative\n", encoding="utf-8")
    df = validate_sentiment_csv(valid)
    assert len(df) == 2
