"""Regression: save_csv must write CSV bytes verbatim (no text-mode \n -> \r\n
translation on Windows). GH issue lakshaychhaba0001-sys/openbench-ai#129."""
from __future__ import annotations

import os
from pathlib import Path

from openbench import DatasetLoader, EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.reporting import ReportGenerator

ROOT = Path(__file__).resolve().parents[1]


def _result():
    ds = DatasetLoader.load(str(ROOT / "datasets" / "mathematics" / "sample.jsonl"))
    rs = ModelResponseSet("m", "1", [ResponseItem(id="mathematics_014", response="-9")])
    return Evaluator(config=EvaluationConfig(metric_names=["exact_match"])).evaluate(ds, rs)


def test_save_csv_writes_exact_bytes(tmp_path, monkeypatch):
    """save_csv writes exactly what to_csv produced, with no newline translation."""
    result = _result()
    expected = ReportGenerator.to_csv(result).encode("utf-8")

    # Emulate Windows text mode, which turns every \n into \r\n unless newline="" is given.
    monkeypatch.setattr(os, "linesep", "\r\n")
    ReportGenerator.save_json(result, tmp_path / "r.json")
    assert b"\r\n" in (tmp_path / "r.json").read_bytes()

    out = ReportGenerator.save_csv(result, tmp_path / "r.csv")
    raw = out.read_bytes()
    assert raw == expected, (raw[:80], expected[:80])
