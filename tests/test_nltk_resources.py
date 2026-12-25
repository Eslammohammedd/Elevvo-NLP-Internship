"""Unit tests for configurable, offline-safe NLTK resource handling."""

from __future__ import annotations

import nltk
import pytest

from src.nltk_resources import (
    NLTKResourceError,
    configure_nltk_path,
    lemmatize_token,
    load_english_stopwords,
    resolve_nltk_data_dir,
    tokenize_sentences,
    tokenize_words,
)


def test_resolve_nltk_data_dir_respects_env(tmp_path, monkeypatch):
    custom = tmp_path / "custom_nltk"
    monkeypatch.setenv("NLTK_DATA", str(custom))
    monkeypatch.delenv("ELEVVO_NLTK_DIR", raising=False)
    resolved = resolve_nltk_data_dir()
    assert resolved == custom.resolve()


def test_configure_nltk_path_prepends_directory(tmp_path):
    target = configure_nltk_path(tmp_path / "nltk_store")
    assert str(target) == nltk.data.path[0]


def test_offline_fallback_works_without_corpora(tmp_path, monkeypatch):
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path / "empty_nltk")])
    sw = load_english_stopwords(allow_fallback=True)
    assert "the" in sw and "and" in sw
    assert tokenize_words("Hello world, NLP!", allow_fallback=True) == ["Hello", "world", "NLP"]
    sents = tokenize_sentences("First sentence. Second sentence!", allow_fallback=True)
    assert len(sents) == 2
    assert lemmatize_token("models", allow_fallback=True) == "model"


def test_strict_mode_raises_actionable_error_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path / "empty_nltk")])
    with pytest.raises(NLTKResourceError, match="bootstrap_nltk.py"):
        load_english_stopwords(allow_fallback=False)
