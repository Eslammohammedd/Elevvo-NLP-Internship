"""Decoupled, CPU-friendly NLP demo service for Elevvo NLP Internship.

Explicitly separates the deployed CPU TF-IDF resume matcher from the offline
experimental SentenceTransformers (all-mpnet-base-v2) notebook evaluation.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MIN_INPUT_CHARS = 15
MAX_INPUT_CHARS = 15000


def validate_text_pair(resume_text: str, jd_text: str) -> None:
    """Validate non-empty, bounded resume and job-description inputs."""
    r = (resume_text or "").strip()
    j = (jd_text or "").strip()
    if len(r) < MIN_INPUT_CHARS or len(j) < MIN_INPUT_CHARS:
        raise ValueError(f"Please enter at least {MIN_INPUT_CHARS} characters in both Resume and Job Description.")
    if len(r) > MAX_INPUT_CHARS or len(j) > MAX_INPUT_CHARS:
        raise ValueError(f"Input exceeds maximum allowed length of {MAX_INPUT_CHARS} characters.")


def score_resume_tfidf(resume_text: str, jd_text: str, top_k: int = 8) -> Dict[str, Any]:
    """Compute CPU TF-IDF cosine similarity and top overlapping terms."""
    validate_text_pair(resume_text, jd_text)
    t0 = time.perf_counter()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform([resume_text.strip(), jd_text.strip()])
    sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Extract top overlapping terms ranked by product of TF-IDF weights
    names = vec.get_feature_names_out()
    r_arr = mat[0].toarray().ravel()
    j_arr = mat[1].toarray().ravel()
    overlap_scores = r_arr * j_arr
    top_idx = [i for i in overlap_scores.argsort()[::-1] if overlap_scores[i] > 0][:top_k]
    matched_terms: List[str] = [str(names[i]) for i in top_idx]

    return {
        "similarity_score": round(sim, 4),
        "similarity_pct": round(sim * 100.0, 2),
        "matched_terms": matched_terms,
        "latency_ms": round(elapsed_ms, 2),
        "engine": "CPU TF-IDF (deployed demo; distinct from offline SentenceTransformers all-mpnet-base-v2 experiment)",
    }
