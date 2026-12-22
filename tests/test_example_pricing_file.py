"""This test is to ensure the examples/pricing_example_2026-12.json format does not drift out of format. It is read by the load_pricing_file method in performance.py."""

import json
from pathlib import Path

from openbench.performance import load_pricing_file

ROOT = Path(__file__).resolve().parents[1]

def test_pricing_example_2026_contents() -> None:
    path = ROOT / "examples" / "pricing_example_2026-12.json"
    models = json.loads(path.read_text(encoding="utf-8"))
    assert models  # file isn't empty
    for model in models:
        load_pricing_file(path, model)
