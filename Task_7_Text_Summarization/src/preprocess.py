"""Text preprocessing utilities for Task 7 (Text Summarization)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nltk_resources import (  # noqa: E402
    bootstrap_nltk_resources,
    configure_nltk_path,
)


def download_nltk_resources(target_dir: str | Path | None = None) -> dict[str, bool]:
    """Explicitly configure or bootstrap NLTK resources (never called automatically on import)."""
    configure_nltk_path(target_dir)
    return bootstrap_nltk_resources(target_dir=target_dir)


def truncate_for_t5(text: str, tokenizer, max_tokens: int = 500) -> str:
    """Prepend T5 task prefix and truncate to token limit."""
    prefix = "summarize: "
    full_text = prefix + text
    tokens = tokenizer.encode(full_text, max_length=max_tokens + 2, truncation=True)
    return tokenizer.decode(tokens, skip_special_tokens=True)
