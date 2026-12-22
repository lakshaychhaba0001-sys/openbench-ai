"""Pre-commit/Ruff configuration consistency (issue #84).

Offline: reads repository files only, no network and no pre-commit binary needed.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_precommit_config_pins_ruff_and_hooks():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    ruff_repos = [r for r in config["repos"] if "ruff-pre-commit" in r["repo"]]
    assert len(ruff_repos) == 1
    repo = ruff_repos[0]
    assert repo["rev"].startswith("v")
    hooks = {h["id"]: h for h in repo["hooks"]}
    assert "ruff" in hooks
    assert "--fix" in hooks["ruff"].get("args", [])
    # CI runs only `ruff check`; the maintainer asked explicitly to leave
    # ruff-format out because ~100 existing files are not format-clean.
    assert "ruff-format" not in hooks


def test_ci_pins_the_same_ruff_version():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    rev = next(r["rev"] for r in config["repos"] if "ruff-pre-commit" in r["repo"])
    version = rev.removeprefix("v")
    for name in (".github/workflows/lint.yml", ".github/workflows/tests.yml"):
        workflow = (ROOT / name).read_text(encoding="utf-8")
        assert f"ruff=={version}" in workflow, name


def test_dev_extra_includes_pre_commit():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "pre-commit" in pyproject


def test_contributing_docs_describe_pre_commit():
    for name in ("CONTRIBUTING.md", "docs/contributing.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "pre-commit" in text, name
        assert "pre-commit install" in text, name
