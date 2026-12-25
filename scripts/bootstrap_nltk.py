"""Explicit CLI bootstrapper for Elevvo NLP Internship NLTK corpora.

Usage:
    python scripts/bootstrap_nltk.py --dir .nltk_data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nltk_resources import DEFAULT_RESOURCES, bootstrap_nltk_resources  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download required NLTK resources to a local directory.")
    parser.add_argument("--dir", dest="target_dir", default=str(REPO_ROOT / ".nltk_data"), help="Writable NLTK data directory.")
    parser.add_argument("--resources", nargs="+", default=list(DEFAULT_RESOURCES), help="NLTK resource names.")
    args = parser.parse_args()

    results = bootstrap_nltk_resources(resources=args.resources, target_dir=args.target_dir, quiet=False)
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        print(f"Failed to download NLTK resources: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"Successfully bootstrapped NLTK resources in {Path(args.target_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
