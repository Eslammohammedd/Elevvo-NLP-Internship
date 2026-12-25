"""Regression tests ensuring Elevvo notebooks save figures to assets/ with no duplicates in notebooks/."""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_duplicate_pngs_in_notebooks_directories():
    duplicates = []
    for png in sorted(REPO_ROOT.rglob("*.png")):
        if ".git" in png.parts:
            continue
        if png.parent.name == "notebooks":
            duplicates.append(str(png.relative_to(REPO_ROOT)))
    assert duplicates == [], f"Unexpected PNG(s) inside notebooks/ directories: {duplicates}"


def test_notebooks_save_figures_to_assets_dir_via_pathlib():
    bare_savefig = re.compile(r"plt\.savefig\(\s*['\"][^'\"]+\.png['\"]")
    violations = []
    for nb_path in sorted(REPO_ROOT.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in nb_path.parts or ".git" in nb_path.parts:
            continue
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            if bare_savefig.search(src):
                violations.append(f"{nb_path.relative_to(REPO_ROOT)}:cell_{idx}")
    assert violations == [], f"Notebooks using hardcoded/relative string savefig paths: {violations}"


def test_task2_readme_images_exist_in_assets_only():
    task2 = REPO_ROOT / "Task_2_News_Classification"
    expected = ["eda_plots.png", "category_wordclouds.png", "classification_results.png"]
    for name in expected:
        assert (task2 / "assets" / name).is_file(), f"Missing assets/{name}"
        assert not (task2 / "notebooks" / name).exists(), f"Duplicate notebooks/{name} must not exist"
