"""
test_qa_span.py
Unit tests for QA span selection without downloading Transformer weights.
"""
import os
import sys
from types import SimpleNamespace
import pytest
import torch

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC_DIR)

from qa_model import answer_question, select_best_span


def test_select_best_span_standard_case():
    start_logits = torch.tensor([0.1, 4.5, 0.2, 0.1, 0.0])
    end_logits = torch.tensor([0.0, 0.3, 0.5, 4.2, 0.1])

    start_idx, end_idx = select_best_span(start_logits, end_logits)

    assert (start_idx, end_idx) == (1, 3)
    assert end_idx >= start_idx


def test_select_best_span_handles_inverted_argmax():
    # Independent argmax gives start=4 (5.0) and end=2 (4.0), which is invalid (end < start).
    # The highest-scoring valid span (end >= start) is (1, 2) with total score 2.0 + 4.0 = 6.0.
    start_logits = torch.tensor([0.0, 2.0, 0.0, 0.0, 5.0])
    end_logits = torch.tensor([0.0, 0.0, 4.0, 0.0, 0.0])

    assert int(torch.argmax(end_logits)) < int(torch.argmax(start_logits))

    start_idx, end_idx = select_best_span(start_logits, end_logits)

    assert end_idx >= start_idx
    assert (start_idx, end_idx) == (1, 2)


def test_select_best_span_respects_max_answer_len():
    # Span (0, 4) has highest combined score (10.0) but length 5 > max_answer_len=3.
    # Valid spans within max_answer_len=3: (0, 2) scores 7.0; (2, 4) scores 6.0.
    start_logits = torch.tensor([[5.0, 0.0, 1.0, 0.0, 0.0]])
    end_logits = torch.tensor([[0.0, 0.0, 2.0, 0.0, 5.0]])

    start_idx, end_idx = select_best_span(start_logits, end_logits, max_answer_len=3)

    assert (start_idx, end_idx) == (0, 2)
    assert end_idx - start_idx + 1 <= 3


def test_select_best_span_invalid_inputs():
    with pytest.raises(ValueError):
        select_best_span(torch.tensor([]), torch.tensor([]))

    with pytest.raises(ValueError):
        select_best_span(torch.tensor([1.0, 2.0]), torch.tensor([1.0]))

    with pytest.raises(ValueError):
        select_best_span(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]), max_answer_len=0)


def test_answer_question_returns_real_indices_with_mock_model():
    class MockBatch(dict):
        def __getattr__(self, name):
            return self[name]

    class MockTokenizer:
        def __call__(self, question, context, return_tensors="pt", truncation=True, max_length=512):
            return MockBatch(input_ids=torch.tensor([[101, 200, 201, 202, 203, 102]]))

        def decode(self, token_ids, skip_special_tokens=True):
            return f"tokens:{token_ids.tolist()}"

    class MockModel:
        def __call__(self, **inputs):
            return SimpleNamespace(
                start_logits=torch.tensor([[0.0, 3.0, 0.5, 0.0, 6.0, 0.0]]),
                end_logits=torch.tensor([[0.0, 0.5, 4.5, 0.0, 0.0, 0.0]]),
            )

    result = answer_question(
        {"tokenizer": MockTokenizer(), "model": MockModel()},
        context="Dummy context",
        question="Dummy question",
    )

    assert result["start"] == 1
    assert result["end"] == 2
    assert result["end"] >= result["start"]
    assert result["answer"] == "tokens:[200, 201]"
    assert 0.0 <= result["score"] <= 1.0
