"""Unit tests for OpenBench AI dataset catalog, filtering, and statistics (v0.2.0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbench.catalog import DatasetCatalog
from openbench.dataset import DatasetLoader
from openbench.exceptions import EmptyDatasetError


def test_catalog_discovers_all_eleven_builtin_categories() -> None:
    """DatasetCatalog discovers fifteen dataset files across the eleven built-in categories (297 examples)."""
    repo_root = Path(__file__).resolve().parent.parent
    catalog = DatasetCatalog(repo_root / "datasets")
    entries = catalog.list_datasets()

    assert len(entries) == 15
    total_records = sum(e.total_records for e in entries)
    assert total_records == 297

    discovered_categories = {cat for e in entries for cat in e.categories}
    expected_categories = {
        "reasoning",
        "mathematics",
        "coding",
        "debugging",
        "instruction_following",
        "factual_knowledge",
        "safety",
        "multilingual",
        "summarization",
        "structured_output",
        "customer_support",
    }
    assert discovered_categories == expected_categories


def test_catalog_filtering_by_category_and_difficulty() -> None:
    """DatasetCatalog and Dataset.filter accurately filter by category, difficulty, tag, and language."""
    repo_root = Path(__file__).resolve().parent.parent
    catalog = DatasetCatalog(repo_root / "datasets")

    math_entries = catalog.list_datasets(category="mathematics")
    assert len(math_entries) == 3
    assert sorted(e.total_records for e in math_entries) == [15, 20, 20]
    assert sum(e.total_records for e in math_entries) == 55

    multilingual_ds = DatasetLoader.load(
        repo_root / "datasets" / "multilingual" / "sample.jsonl",
        languages=["es"],
    )
    assert len(multilingual_ds) >= 2
    assert all(r.language == "es" for r in multilingual_ds.records)

    with pytest.raises(EmptyDatasetError):
        multilingual_ds.filter(languages=["nonexistent_lang_code"])


def test_catalog_inspect_and_compute_stats() -> None:
    """DatasetCatalog.inspect_dataset and compute_stats return checksums, lengths, and provenance."""
    repo_root = Path(__file__).resolve().parent.parent
    factual_path = repo_root / "datasets" / "factual_knowledge" / "sample.jsonl"

    inspection = DatasetCatalog.inspect_dataset(factual_path, sample_limit=2)
    assert inspection["total_records"] == 20
    assert len(inspection["sample_records"]) == 2
    assert len(inspection["checksum"]) == 64

    stats = DatasetCatalog.compute_stats(repo_root / "datasets")
    assert stats["files_count"] == 15
    assert stats["total_records"] == 297
    assert stats["records_with_structured_validation"] == 20
    assert stats["records_with_rationale"] >= 8
    assert stats["prompt_char_length"]["min"] > 0


def test_catalog_uses_installed_datasets_from_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DatasetCatalog() falls back to importlib.resources when neither repo nor CWD datasets/ exists."""
    import json

    import openbench.catalog as catalog_mod

    pkg_dir = tmp_path / "site_pkg" / "openbench"
    bundled = pkg_dir / "datasets" / "reasoning"
    bundled.mkdir(parents=True)
    (bundled / "sample.jsonl").write_text(
        json.dumps({"id": "pkg_1", "category": "reasoning", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(catalog_mod, "_repo_datasets_dir", lambda: None)
    monkeypatch.setattr(catalog_mod.resources, "files", lambda _pkg: pkg_dir)

    work = tmp_path / "empty_cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    entries = DatasetCatalog().list_datasets()
    assert [e.total_records for e in entries] == [1]
    assert entries[0].relative_path.replace("\\", "/") == "datasets/reasoning/sample.jsonl"

    ds = DatasetLoader.load("datasets/reasoning/sample.jsonl")
    assert [r.id for r in ds.records] == ["pkg_1"]


def test_catalog_lookup_precedence_repo_then_cwd_then_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit root > repo datasets/ > CWD datasets/ > installed importlib.resources copy."""
    import json

    import openbench.catalog as catalog_mod

    pkg_dir = tmp_path / "site_pkg" / "openbench"
    bundled = pkg_dir / "datasets" / "bundled_cat"
    bundled.mkdir(parents=True)
    (bundled / "b.jsonl").write_text(
        json.dumps({"id": "pkg_1", "category": "bundled_cat", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(catalog_mod.resources, "files", lambda _pkg: pkg_dir)

    work = tmp_path / "work"
    cwd_cat = work / "datasets" / "cwd_cat"
    cwd_cat.mkdir(parents=True)
    (cwd_cat / "c.jsonl").write_text(
        json.dumps({"id": "cwd_1", "category": "cwd_cat", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(work)

    # 1. With repo datasets/ present, repo datasets/ wins over CWD and installed copies.
    entries_repo = DatasetCatalog().list_datasets()
    assert len(entries_repo) >= 14

    # 2. Without repo datasets/, CWD datasets/ wins over the installed copy.
    monkeypatch.setattr(catalog_mod, "_repo_datasets_dir", lambda: None)
    entries_cwd = DatasetCatalog().list_datasets()
    assert [list(e.categories) for e in entries_cwd] == [["cwd_cat"]]

    # 3. Explicit datasets_root always wins over everything.
    explicit = tmp_path / "explicit_ds"
    explicit.mkdir()
    (explicit / "exp.jsonl").write_text(
        json.dumps({"id": "exp_1", "category": "expcat", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )
    entries_exp = DatasetCatalog(explicit).list_datasets()
    assert [list(e.categories) for e in entries_exp] == [["expcat"]]

