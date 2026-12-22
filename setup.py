"""Build hook to include the root ``datasets/`` JSONL files inside the ``openbench`` wheel."""

from __future__ import annotations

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


setup(cmdclass={"build_py": BuildPyWithDatasets})
