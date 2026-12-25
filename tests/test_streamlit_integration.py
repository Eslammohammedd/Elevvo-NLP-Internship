"""Integration tests verifying Elevvo streamlit_app.py uses src.demo_service."""

from __future__ import annotations

import ast
from pathlib import Path

from src.demo_service import score_resume_tfidf

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_streamlit_app_imports_demo_service():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src.demo_service":
            imported.update(alias.name for alias in node.names)
    assert {"score_resume_tfidf", "MIN_INPUT_CHARS", "MAX_INPUT_CHARS"}.issubset(imported)


def test_streamlit_news_and_resume_service_integration():
    import streamlit_app

    pipe = streamlit_app.get_news_demo_pipeline()
    pred = pipe.predict(["New PyTorch compiler speeds up machine learning inference"])[0]
    assert pred in {"Business", "Sports", "Sci/Tech", "World"}

    res = score_resume_tfidf(
        "Experienced Python Machine Learning Engineer with PyTorch and NLP pipelines",
        "Looking for a Python NLP Engineer skilled in PyTorch and Machine Learning",
    )
    assert res["similarity_pct"] > 0
    assert "python" in res["matched_terms"] or "pytorch" in res["matched_terms"]
