"""Functional Streamlit AppTest suite for Elevvo NLP Internship (Real CPU Inference)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_elevvo_apptest_empty_input_validation():
    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.run()
    assert not at.exception
    assert any("Elevvo Pathways" in t.value for t in at.title)
    # Empty resume/JD should trigger explicit validation warning
    compute_btn = [b for b in at.button if "Compute Explainable Similarity" in b.label][0]
    compute_btn.click().run()
    assert not at.exception
    assert any("at least 15 characters" in w.value for w in at.warning)


def test_elevvo_apptest_real_resume_matching_and_news_classification():
    at = AppTest.from_file(APP_FILE, default_timeout=25)
    at.run()
    # Load example preset and run live explainable TF-IDF matcher
    ai_btn = [b for b in at.button if "Load AI Intern Example" in b.label][0]
    ai_btn.click().run()
    compute_btn = [b for b in at.button if "Compute Explainable Similarity" in b.label][0]
    compute_btn.click().run()
    assert not at.exception
    assert any("Top Shared Keywords:" in s.value for s in at.success)

    # Also test News Classifier tab button
    news_btn = [b for b in at.button if "Classify Headline" in b.label][0]
    news_btn.click().run()
    assert not at.exception
    assert any("Predicted Category:" in s.value for s in at.success)
