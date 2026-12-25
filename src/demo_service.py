"""Decoupled, CPU-friendly NLP demo service for Elevvo NLP Internship.

Explicitly separates exact total matched/missing term counts from top-k ranked
suggestions, and clearly distinguishes deployed CPU TF-IDF lexical matching from
offline experimental SentenceTransformers (all-mpnet-base-v2) evaluation.
"""
from __future__ import annotations

import re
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


def preview_normalized_tokens(text: str, limit: int = 16) -> List[str]:
    """Return a clean lowercase alphanumeric token preview for transparency."""
    tokens = re.findall(r"[a-z]{3,}", (text or "").lower())
    seen = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= limit:
            break
    return seen


def score_resume_tfidf(resume_text: str, jd_text: str, top_k: int = 8) -> Dict[str, Any]:
    """Compute CPU TF-IDF cosine similarity, exact term counts, and top-k ranked contributions."""
    validate_text_pair(resume_text, jd_text)
    t0 = time.perf_counter()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        mat = vec.fit_transform([resume_text.strip(), jd_text.strip()])
    except ValueError:
        # Occurs when both inputs contain only English stopwords or punctuation (empty vocabulary)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "similarity_score": 0.0,
            "similarity_pct": 0.0,
            "total_matched_terms": 0,
            "total_missing_jd_terms": 0,
            "matched_terms_top_k": [],
            "missing_jd_terms_top_k": [],
            "matched_terms": [],
            "missing_jd_terms": [],
            "matched_contributions": [],
            "resume_token_preview": preview_normalized_tokens(resume_text),
            "jd_token_preview": preview_normalized_tokens(jd_text),
            "latency_ms": round(elapsed_ms, 2),
            "engine": "CPU TF-IDF (empty vocabulary after stopword removal)",
        }

    sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    names = vec.get_feature_names_out()
    r_arr = mat[0].toarray().ravel()
    j_arr = mat[1].toarray().ravel()
    overlap_scores = r_arr * j_arr

    all_matched_idx = [i for i in overlap_scores.argsort()[::-1] if overlap_scores[i] > 0]
    top_matched_idx = all_matched_idx[:top_k]
    matched_top_k: List[str] = [str(names[i]) for i in top_matched_idx]
    matched_contributions = [
        {"term": str(names[i]), "contribution": round(float(overlap_scores[i]), 4)}
        for i in top_matched_idx
    ]

    all_missing_idx = [i for i in j_arr.argsort()[::-1] if j_arr[i] > 0 and r_arr[i] == 0]
    top_missing_idx = all_missing_idx[:top_k]
    missing_top_k: List[str] = [str(names[i]) for i in top_missing_idx]

    return {
        "similarity_score": round(sim, 4),
        "similarity_pct": round(sim * 100.0, 2),
        "total_matched_terms": len(all_matched_idx),
        "total_missing_jd_terms": len(all_missing_idx),
        "matched_terms_top_k": matched_top_k,
        "missing_jd_terms_top_k": missing_top_k,
        # Backward-compatible aliases
        "matched_terms": matched_top_k,
        "missing_jd_terms": missing_top_k,
        "matched_contributions": matched_contributions,
        "resume_token_preview": preview_normalized_tokens(resume_text),
        "jd_token_preview": preview_normalized_tokens(jd_text),
        "latency_ms": round(elapsed_ms, 2),
        "engine": "CPU TF-IDF (deployed demo; distinct from offline SentenceTransformers all-mpnet-base-v2 experiment)",
    }
