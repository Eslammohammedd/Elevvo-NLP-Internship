"""Unit tests for src/nlp_validation.py."""
import pytest
from src.nlp_validation import validate_text_corpus


def test_validate_text_corpus_counts_empty_and_duplicates():
    rep = validate_text_corpus(["hello world", "", None, "hello world", "nlp test case"], labels=[0, 1, 0, 0, 1])
    assert rep.total_records == 5
    assert rep.empty_or_missing == 2
    assert rep.duplicate_texts == 1
    assert rep.min_tokens == 2
    assert rep.max_tokens == 3


def test_validate_text_corpus_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        validate_text_corpus(["a", "b"], labels=[0])
