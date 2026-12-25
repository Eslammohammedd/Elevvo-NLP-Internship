"""Unified test runner for Elevvo-NLP-Internship (root + all 8 tasks).

Runs each suite in isolation with its own working directory and JUnit XML file
so root tests and task tests are never double-counted.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SUITES = [
    ("root", REPO_ROOT / "tests"),
    ("Task_1_Sentiment_Analysis", REPO_ROOT / "Task_1_Sentiment_Analysis" / "tests"),
    ("Task_2_News_Classification", REPO_ROOT / "Task_2_News_Classification" / "tests"),
    ("Task_3_Fake_News", REPO_ROOT / "Task_3_Fake_News" / "tests"),
    ("Task_4_NER", REPO_ROOT / "Task_4_NER" / "tests"),
    ("Task_5_Topic_Modeling", REPO_ROOT / "Task_5_Topic_Modeling" / "tests"),
    ("Task_6_Question_Answering", REPO_ROOT / "Task_6_Question_Answering" / "tests"),
    ("Task_7_Text_Summarization", REPO_ROOT / "Task_7_Text_Summarization" / "tests"),
    ("Task_8_Resume_Screening", REPO_ROOT / "Task_8_Resume_Screening" / "tests"),
]


def parse_junit(xml_path: Path) -> tuple[int, int, int, int]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    return tests, failures, errors, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all Elevvo NLP root and task test suites.")
    parser.add_argument("--junit-dir", default=str(REPO_ROOT / ".junit_out"), help="Output directory for JUnit XMLs.")
    args = parser.parse_args()

    out_dir = Path(args.junit_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_rc = 0
    total_tests = total_fail = total_err = total_skip = 0

    for name, test_dir in SUITES:
        xml_path = out_dir / f"Elevvo_{name}.xml"
        cwd = REPO_ROOT if name == "root" else test_dir.parent
        cmd = [sys.executable, "-m", "pytest", "-v", str(test_dir), f"--junitxml={xml_path}"]
        res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
        if xml_path.exists():
            t, f, e, s = parse_junit(xml_path)
        else:
            t, f, e, s = 0, 0, 1, 0
        total_tests += t
        total_fail += f
        total_err += e
        total_skip += s
        status = "PASS" if res.returncode == 0 else "FAIL"
        print(f"[{status}] {name}: tests={t} failures={f} errors={e} skipped={s} rc={res.returncode}")
        if res.returncode != 0:
            overall_rc = 1
            print(res.stdout[-600:])
            print(res.stderr[-600:])

    print(f"TOTAL UNIQUE ELEVVO TESTS: {total_tests} | passed={total_tests - total_fail - total_err - total_skip} | failures={total_fail} | errors={total_err} | skipped={total_skip}")
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
