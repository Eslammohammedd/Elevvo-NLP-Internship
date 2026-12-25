"""Executable CLI to verify Elevvo NLP NLTK resources and task directory structure."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nltk_resources import (  # noqa: E402
    NLTKResourceError,
    configure_nltk_path,
    lemmatize_token,
    load_english_stopwords,
    tokenize_sentences,
    tokenize_words,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Elevvo NLP environment and NLTK configuration.")
    parser.add_argument("--strict", action="store_true", help="Require real downloaded NLTK corpora (fail if missing).")
    parser.add_argument("--nltk-dir", default=None, help="Custom NLTK_DATA directory.")
    args = parser.parse_args()

    configured = configure_nltk_path(args.nltk_dir)
    allow_fb = not args.strict
    try:
        sw = load_english_stopwords(allow_fallback=allow_fb)
        toks = tokenize_words("News articles analyze machine learning models.", allow_fallback=allow_fb)
        sents = tokenize_sentences("First sentence. Second sentence!", allow_fallback=allow_fb)
        lemma = lemmatize_token("studies", allow_fallback=allow_fb)
        print(
            f"[PASS] mode={'strict' if args.strict else 'offline-safe'} | "
            f"dir={configured} | stopwords={len(sw)} | tokens={len(toks)} | sents={len(sents)} | lemma('studies')={lemma}"
        )
        return 0
    except NLTKResourceError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
