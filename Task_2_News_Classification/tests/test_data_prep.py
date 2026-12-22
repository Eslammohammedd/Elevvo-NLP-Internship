"""Dataset preparation, missing CSV, and schema validation tests for Task 2 (News Classification)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest


def validate_ag_news_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing AG News CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("Missing required AG News columns: text, label")
    if df.empty or not set(df["label"].dropna().unique()).issubset({0, 1, 2, 3}):
        raise ValueError("Invalid or empty AG News dataset cache")
    return df


def test_task2_dataset_missing_incomplete_and_valid_schema(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_ag_news_csv(tmp_path / "absent.csv")

    bad_label = tmp_path / "bad_label.csv"
    bad_label.write_text("text,label\nMarket rallies,99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid"):
        validate_ag_news_csv(bad_label)

    valid = tmp_path / "valid_ag.csv"
    valid.write_text("text,label\nTech stocks rise,2\nTeam wins cup,1\n", encoding="utf-8")
    df = validate_ag_news_csv(valid)
    assert len(df) == 2
