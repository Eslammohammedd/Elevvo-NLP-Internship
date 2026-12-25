"""Configurable, reproducible NLTK resource management for Elevvo NLP Internship.

Design goals:
- No automatic network downloads on module import.
- Configurable writable resource directory via ``NLTK_DATA`` or ``ELEVVO_NLTK_DIR``.
- Zero dependency on personal Windows ``AppData`` paths.
- Actionable error messages when strict NLTK mode is enabled and corpora are missing.
- Deterministic offline fallbacks for isolated test and CPU environments.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional, Set

import nltk

DEFAULT_RESOURCES = ("stopwords", "wordnet", "punkt", "punkt_tab")

# Standard English stopwords subset used only when offline/isolated and strict mode is off.
_FALLBACK_ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "couldn", "d", "did", "didn",
    "do", "does", "doesn", "doing", "don", "down", "during", "each", "few", "for",
    "from", "further", "had", "hadn", "has", "hasn", "have", "haven", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "isn", "it", "its", "itself", "just", "ll", "m",
    "ma", "me", "mightn", "more", "most", "mustn", "my", "myself", "needn", "no",
    "nor", "not", "now", "o", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan",
    "she", "should", "shouldn", "so", "some", "such", "t", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "ve", "very",
    "was", "wasn", "we", "were", "weren", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "won", "wouldn", "y", "you", "your",
    "yours", "yourself", "yourselves",
}


class NLTKResourceError(RuntimeError):
    """Raised when a required NLTK resource is unavailable in strict mode."""


def resolve_nltk_data_dir(custom_dir: Optional[str | Path] = None) -> Path:
    """Resolve a writable NLTK resource directory without relying on user AppData."""
    if custom_dir is not None:
        return Path(custom_dir).expanduser().resolve()

    env_dir = os.environ.get("ELEVVO_NLTK_DIR") or os.environ.get("NLTK_DATA")
    if env_dir:
        first_entry = env_dir.split(os.pathsep)[0].strip()
        if first_entry:
            return Path(first_entry).expanduser().resolve()

    repo_local = Path(__file__).resolve().parent.parent / ".nltk_data"
    try:
        repo_local.mkdir(parents=True, exist_ok=True)
        probe = repo_local / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return repo_local
    except OSError:
        tmp_dir = Path(tempfile.gettempdir()) / "elevvo_nltk_data"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir


def configure_nltk_path(custom_dir: Optional[str | Path] = None) -> Path:
    """Register the configured NLTK data directory and remove unreadable personal AppData paths."""
    target = resolve_nltk_data_dir(custom_dir)
    target_str = str(target)
    # Remove unreadable or personal Windows AppData paths to guarantee isolated reproducibility
    cleaned_paths = [
        p for p in nltk.data.path
        if "appdata" not in p.lower() and p != target_str
    ]
    nltk.data.path[:] = [target_str, *cleaned_paths]
    return target


def bootstrap_nltk_resources(
    resources: Iterable[str] = DEFAULT_RESOURCES,
    target_dir: Optional[str | Path] = None,
    quiet: bool = True,
) -> dict[str, bool]:
    """Explicitly download required NLTK corpora into a configurable writable directory."""
    dest = configure_nltk_path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    status: dict[str, bool] = {}
    for res in resources:
        ok = bool(nltk.download(res, download_dir=str(dest), quiet=quiet))
        status[res] = ok
    return status


def _is_strict_mode() -> bool:
    return os.environ.get("ELEVVO_STRICT_NLTK", "").strip().lower() in {"1", "true", "yes"}


def _missing_resource_message(resource_name: str) -> str:
    return (
        f"Required NLTK resource '{resource_name}' is not installed. "
        "Run `python scripts/bootstrap_nltk.py --dir .nltk_data` and set "
        "`NLTK_DATA=.nltk_data` (or unset ELEVVO_STRICT_NLTK for offline fallback)."
    )


def load_english_stopwords(allow_fallback: Optional[bool] = None) -> Set[str]:
    """Load English stopwords from NLTK_DATA, with optional offline fallback."""
    configure_nltk_path()
    use_fallback = (not _is_strict_mode()) if allow_fallback is None else allow_fallback
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except (LookupError, OSError) as exc:
        if not use_fallback:
            raise NLTKResourceError(_missing_resource_message("stopwords")) from exc
        return set(_FALLBACK_ENGLISH_STOPWORDS)


def tokenize_words(text: str, allow_fallback: Optional[bool] = None) -> List[str]:
    """Tokenize text into words using NLTK punkt or deterministic regex fallback."""
    configure_nltk_path()
    use_fallback = (not _is_strict_mode()) if allow_fallback is None else allow_fallback
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    except (LookupError, OSError) as exc:
        if not use_fallback:
            raise NLTKResourceError(_missing_resource_message("punkt_tab")) from exc
        return re.findall(r"[A-Za-z0-9]+", text)


def tokenize_sentences(text: str, allow_fallback: Optional[bool] = None) -> List[str]:
    """Split text into sentences using NLTK punkt or deterministic regex fallback."""
    configure_nltk_path()
    use_fallback = (not _is_strict_mode()) if allow_fallback is None else allow_fallback
    try:
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(text)
    except (LookupError, OSError) as exc:
        if not use_fallback:
            raise NLTKResourceError(_missing_resource_message("punkt_tab")) from exc
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]


def lemmatize_token(token: str, allow_fallback: Optional[bool] = None) -> str:
    """Lemmatize a token using NLTK WordNet or lightweight deterministic fallback."""
    configure_nltk_path()
    use_fallback = (not _is_strict_mode()) if allow_fallback is None else allow_fallback
    try:
        from nltk.stem import WordNetLemmatizer
        return WordNetLemmatizer().lemmatize(token)
    except (LookupError, OSError) as exc:
        if not use_fallback:
            raise NLTKResourceError(_missing_resource_message("wordnet")) from exc
        invariant = {
            "news", "analysis", "series", "species", "physics",
            "mathematics", "politics", "economics", "business", "statistics",
        }
        if token in invariant:
            return token
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token
