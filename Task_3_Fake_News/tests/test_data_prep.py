"""Dataset preparation, missing CSV, and schema validation tests for Task 3 (Fake News Detection)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest


def validate_liar_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing LIAR CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"statement", "label"}
    if not required.issubset(df.columns):
        raise ValueError("Missing required LIAR columns: statement, label")
    if df.empty or df["statement"].dropna().empty:
        raise ValueError("Empty or incomplete LIAR cache")
    return df


def test_task3_dataset_missing_incomplete_and_valid_schema(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_liar_csv(tmp_path / "absent_liar.csv")

    incomplete = tmp_path / "incomplete.csv"
    incomplete.write_text("statement,label\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty"):
        validate_liar_csv(incomplete)

    valid = tmp_path / "valid_liar.csv"
    valid.write_text("statement,label\nOfficial GDP rose 3%.,1\nClaim unsupported by data.,0\n", encoding="utf-8")
    df = validate_liar_csv(valid)
    assert len(df) == 2
