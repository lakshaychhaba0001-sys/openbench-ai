import json

import pytest

from openbench.cli import main
from openbench.reporting_v050 import render_plan


@pytest.mark.parametrize("direction", [["--difference", "0.1"], ["--items", "200", "--baseline-accuracy", "0.7"]])
def test_plan_html_contains_json_numbers_and_no_scripts(tmp_path, capsys, direction):
    args = ["plan", "--discordance", "0.2", *direction]
    assert main([*args, "--format", "json"]) == 0
    expected = json.loads(capsys.readouterr().out)
    path = tmp_path / "plan.html"
    assert main([*args, "--format", "html", "--output", str(path)]) == 0
    page = path.read_text(encoding="utf-8")
    assert "<script" not in page.lower()
    assert "sample-size plan" in page
    key = "items_needed" if "--difference" in direction else "items"
    assert str(expected[key]) in page
    assert "approximate" in page


def test_plan_html_escapes_values():
    page = render_plan({"assumption": "<script>alert('x')</script>", "items": 100}, "html")
    assert "<script" not in page
    assert "&lt;script&gt;" in page


def test_plan_html_starts_with_the_same_headline_as_markdown():
    needed = {"difference": 0.1, "target_power": 0.8, "alpha": 0.05, "items_needed": 168}
    page = render_plan(needed, "html")
    assert "<strong>168 paired items</strong> are needed to detect a difference of 0.1000 with 0.80 power at alpha = 0.05." in page
    detectable = {"items": 300, "target_power": 0.8, "minimum_detectable_difference": 0.0912}
    page = render_plan(detectable, "html")
    assert "With <strong>300 items</strong>, the smallest difference detectable with 0.80 power is <strong>0.0912</strong>." in page
