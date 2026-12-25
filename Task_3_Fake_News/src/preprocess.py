"""Text preprocessing pipeline for Task 3 (Fake News Detection)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nltk_resources import (  # noqa: E402
    bootstrap_nltk_resources,
    configure_nltk_path,
    lemmatize_token,
    load_english_stopwords,
    tokenize_words,
)


def download_nltk_resources(target_dir: str | Path | None = None) -> dict[str, bool]:
    """Explicitly configure or bootstrap NLTK resources (never called automatically on import)."""
    configure_nltk_path(target_dir)
    return bootstrap_nltk_resources(target_dir=target_dir)


def preprocess_text(text: str) -> str:
    """Full NLP preprocessing pipeline (offline-safe via configurable NLTK_DATA)."""
    stop_words = load_english_stopwords()
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = tokenize_words(text)
    tokens = [lemmatize_token(t) for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def to_binary(label: int) -> int:
    """Map LIAR 6-class labels to binary (0, 4, 5 -> 0 fake; 1, 2, 3 -> 1 real)."""
    return 1 if int(label) in {1, 2, 3} else 0
