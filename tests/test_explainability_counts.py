"""Comprehensive edge-case tests for exact vs top-k TF-IDF explainability counts."""

from __future__ import annotations

import pytest

from src.demo_service import MAX_INPUT_CHARS, score_resume_tfidf


def test_exact_totals_exceed_top_k_truncation():
    shared = "python pytorch docker fastapi pytest kubernetes airflow spark sql pandas numpy scikit"
    extra_jd = "terraform ansible grafana prometheus kafka flink dbt snowflake bigquery looker"
    res = score_resume_tfidf(shared, f"{shared} {extra_jd}", top_k=5)
    assert res["total_matched_terms"] > 8
    assert len(res["matched_terms_top_k"]) == 5
    assert res["total_missing_jd_terms"] > 8
    assert len(res["missing_jd_terms_top_k"]) == 5


def test_identical_no_overlap_stopword_only_repeated_and_max_length():
    # Identical documents
    text = "python machine learning engineer building pytorch models and docker pipelines"
    same = score_resume_tfidf(text, text)
    assert same["similarity_score"] == 1.0
    assert same["total_missing_jd_terms"] == 0

    # No overlapping terms
    disjoint = score_resume_tfidf("alpha beta gamma delta epsilon zeta", "omega sigma theta lambda kappa upsilon")
    assert disjoint["similarity_score"] == 0.0
    assert disjoint["total_matched_terms"] == 0

    # Stopword-only / empty vocabulary
    sw = score_resume_tfidf("the and is are of to in for on with at", "this that these those from by or as be")
    assert sw["similarity_score"] == 0.0
    assert sw["total_matched_terms"] == 0

    # Repeated text
    rep = score_resume_tfidf("python " * 20, "python " * 20)
    assert rep["similarity_score"] == 1.0

    # Exceeding MAX_INPUT_CHARS raises ValueError
    with pytest.raises(ValueError, match="maximum allowed length"):
        score_resume_tfidf("a" * (MAX_INPUT_CHARS + 1), "valid job description text here")
