"""Build hooks: the root ``datasets/`` JSONL files go inside the ``openbench`` wheel, and the README gets links that work on PyPI."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class BuildPyWithDatasets(_build_py):
    """Copy ``datasets/**/*.jsonl`` into ``<build_lib>/openbench/datasets/`` when building wheels."""

    def run(self) -> None:
        super().run()
        repo_datasets = Path(__file__).resolve().parent / "datasets"
        if not repo_datasets.is_dir():
            return
        target_root = Path(self.build_lib) / "openbench" / "datasets"
        for src_file in sorted(repo_datasets.rglob("*.jsonl")):
            rel = src_file.relative_to(repo_datasets)
            dest = target_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dest)


def pypi_readme() -> str:
    """``README.md`` with full addresses at this version's tag: PyPI has no ``docs/pick.md`` next to the text."""
    root = Path(__file__).resolve().parent
    version = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    repo = "lakshaychhaba0001-sys/openbench-ai"
    text = (root / "README.md").read_text(encoding="utf-8")
    text = re.sub(r'src="(?!https?:)([^"]+)"', rf'src="https://raw.githubusercontent.com/{repo}/v{version}/\1"', text)
    return re.sub(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", rf"](https://github.com/{repo}/blob/v{version}/\1)", text)


setup(
    cmdclass={"build_py": BuildPyWithDatasets},
    long_description=pypi_readme(),
    long_description_content_type="text/markdown",
)
