"""Unit tests for src/demo_service.py covering validation, scoring, and explainability."""
import pytest
from src.demo_service import MAX_INPUT_CHARS, score_resume_tfidf


def test_score_resume_tfidf_valid_and_explainable():
    res = score_resume_tfidf(
        "Python machine learning engineer experienced in PyTorch, Scikit-learn, NLP, and SQL pipelines.",
        "Hiring an NLP machine learning intern skilled in Python, PyTorch, Scikit-learn, and SQL.",
    )
    assert 0.0 < res["similarity_score"] <= 1.0
    assert res["latency_ms"] >= 0.0
    assert len(res["matched_terms"]) >= 3
    assert "CPU TF-IDF" in res["engine"]


def test_score_resume_tfidf_rejects_empty_short_and_oversized():
    with pytest.raises(ValueError, match="at least 15"):
        score_resume_tfidf("", "Valid job description text with enough length.")
    with pytest.raises(ValueError, match="at least 15"):
        score_resume_tfidf("too short", "Valid job description text with enough length.")
    with pytest.raises(ValueError, match="maximum allowed length"):
        score_resume_tfidf("a " * (MAX_INPUT_CHARS + 10), "Valid job description text with enough length.")
