"""The teaching dataset used by docs/cookbook_clustered.md stays valid and outside the catalog."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from openbench.dataset import DatasetLoader

ROOT = Path(__file__).resolve().parents[1]


def test_clustered_example_has_eight_groups_of_four() -> None:
    dataset = DatasetLoader.load(str(ROOT / "examples" / "clustered_sample.jsonl"))
    groups = Counter(record.metadata["cluster_id"] for record in dataset.records)
    assert len(dataset.records) == 32
    assert sorted(groups.values()) == [4] * 8


def test_clustered_example_is_not_a_built_in_dataset() -> None:
    assert not list((ROOT / "datasets").rglob("clustered_sample.jsonl"))
