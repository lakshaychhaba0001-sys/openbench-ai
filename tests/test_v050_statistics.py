"""v0.5.0 Milestone 2 (statistics and judges): rank, plan, variance components, agreement, judge."""

from __future__ import annotations

import csv
import json
import math
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from _v040_helpers import correct_answers, evaluate, write_dataset
from openbench.adapters import LocalCallableAdapter
from openbench.agreement import agreement_report, human_majority, metric_preference
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.judge import CRITERIA_PRESETS, PairwiseJudge, build_prompt, parse_verdict
from openbench.paired import ComparisonArm, ComparisonPolicy, PairedComparisonEngine
from openbench.preferences import PreferenceSource
from openbench.ranking import rank_arms
from openbench.stats import decompose_variability
from openbench.stats.components import two_level_bootstrap_ci, variance_components
from openbench.stats.power import (
    discordance_under_independence,
    mcnemar_power,
    minimum_detectable_difference_binary,
    minimum_detectable_difference_continuous,
    plan_binary,
    plan_continuous,
)
from openbench.stats.ranking import _average_ranks, rank_models
from openbench.stats.tests import mcnemar_exact

FAST = {"resamples": 300, "permutations": 999}
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}")


def _without_timestamp(text):
    """Blank the report's 'Generated at' time so two runs a second apart still compare equal."""
    return _TIMESTAMP.sub("TIMESTAMP", text)


# ---------------------------------------------------------------------------------------------
# Ranking (#33)
# ---------------------------------------------------------------------------------------------
def test_average_ranks_share_ties():
    assert _average_ranks([0.5, 0.9, 0.5, 0.1]) == [2.5, 1.0, 2.5, 4.0]


def test_rank_models_clear_separation():
    rng = random.Random(3)
    rows = [[rng.gauss(0.2, 0.05), rng.gauss(0.5, 0.05), rng.gauss(0.8, 0.05)] for _ in range(40)]
    out = rank_models(["low", "mid", "high"], rows, **FAST).to_dict()
    by = {m["model"]: m for m in out["models"]}
    assert [m["model"] for m in out["models"]] == ["high", "mid", "low"]
    assert by["high"]["rank_interval"] == [1, 1] and by["mid"]["rank_interval"] == [2, 2] and by["low"]["rank_interval"] == [3, 3]
    assert by["high"]["tied_with_top"] and not by["mid"]["tied_with_top"]
    assert by["high"]["p_best_bootstrap"] == pytest.approx(1.0)
    assert by["low"]["significantly_worse_than"] == ["high", "mid"]
    assert out["top_model"] == "high" and len(out["pairwise_tests"]) == 3
    assert all(t["significant"] for t in out["pairwise_tests"])


def test_rank_models_ties_give_wide_intervals_and_warning():
    rows = [[1.0, 1.0, 0.0] if i % 2 else [0.0, 0.0, 0.0] for i in range(20)]
    out = rank_models(["a", "b", "c"], rows, score_kind="binary", **FAST).to_dict()
    by = {m["model"]: m for m in out["models"]}
    assert by["a"]["observed_rank"] == by["b"]["observed_rank"] == 1.5
    assert by["a"]["rank_interval"][0] == 1
    assert any(t["test"] == "mcnemar_exact" for t in out["pairwise_tests"])
    assert {w["code"] for w in out["warnings"]} >= {"low_power_wide_intervals", "no_clear_winner"}


def test_rank_models_validation():
    with pytest.raises(ValueError):
        rank_models(["a"], [[1.0]])
    with pytest.raises(ValueError):
        rank_models(["a", "a"], [[1.0, 0.0]])
    with pytest.raises(ValueError):
        rank_models(["a", "b"], [[1.0]])
    with pytest.raises(ValueError):
        rank_models(["a", "b"], [[1.0, float("nan")]])
    with pytest.raises(ValueError):
        rank_models(["a", "b"], [[1.0, 0.0]], baseline="c")


def test_rank_intervals_simultaneous_coverage_small_simulation():
    """All rank intervals contain the true ranks in at least ~95% of null-and-separated datasets."""
    rng = random.Random(11)
    true_means = [0.0, 0.0, 0.3, 0.6]
    true_ranks = [3.5, 3.5, 2, 1]  # tied truth: either 3 or 4 is a correct rank
    covered = 0
    sims = 60
    for _ in range(sims):
        rows = [[rng.gauss(m, 1.0) for m in true_means] for _ in range(30)]
        out = rank_models(list("abcd"), rows, resamples=200, permutations=499, analysis_seed=rng.randrange(10**6)).to_dict()
        ok = True
        for m in out["models"]:
            lo, hi = m["rank_interval"]
            t = true_ranks["abcd".index(m["model"])]
            allowed = {3, 4} if t == 3.5 else {t}
            ok &= any(lo <= r <= hi for r in allowed)
        covered += ok
    assert covered / sims >= 0.9


def _three_files(tmp_path):
    ds = write_dataset(tmp_path / "ds.jsonl", 30)
    a = evaluate(ds, correct_answers(30, wrong=tuple(range(1, 20))), "model-a", tmp_path / "a.json")
    b = evaluate(ds, correct_answers(30, wrong=tuple(range(1, 10))), "model-b", tmp_path / "b.json")
    c = evaluate(ds, correct_answers(30, wrong=(1,)), "model-c", tmp_path / "c.json")
    return a, b, c


def test_rank_arms_and_cli(tmp_path, capsys):
    a, b, c = _three_files(tmp_path)
    arms = [ComparisonArm.from_evaluation_file(p) for p in (a, b, c)]
    out = rank_arms(arms, "exact_match", **FAST)
    assert out["analysis"] == "model_ranking" and out["analysis_mode"] == "inferential"
    assert out["models"][0]["model"] == "c" and out["items_shared"] == 30
    assert out["provenance"]["provider_calls"] == 0
    for fmt in ("json", "markdown", "csv"):
        assert main(["rank", "--results", str(a), str(b), str(c), "--metric", "exact_match", "--format", fmt,
                     "--resamples", "300", "--permutations", "999"]) == 0
        text = capsys.readouterr().out
        assert "c" in text
    assert main(["rank", "--results", str(a), str(b), "--metric", "nope"]) == 1
    assert "not computed" in capsys.readouterr().err


def _rank_args(files, *extra):
    return ["rank", "--results", *map(str, files), "--metric", "exact_match",
            "--resamples", "300", "--permutations", "999", *extra]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("ranking.html", "html"), ("ranking.HTM", "html"), ("ranking.json", "json"),
     ("ranking.csv", "csv"), ("ranking.md", "markdown"), ("ranking.markdown", "markdown"),
     ("ranking.txt", "markdown"), ("ranking", "markdown")],
)
def test_rank_format_follows_output_extension(tmp_path, capsys, name, expected):
    files = _three_files(tmp_path)
    out = tmp_path / name
    assert main(_rank_args(files, "--output", str(out))) == 0
    assert f"Ranking ({expected}) written to: " in capsys.readouterr().out
    text = out.read_text(encoding="utf-8")
    if expected == "json":  # the JSON payload carries a timestamp, so check its shape instead
        assert json.loads(text)["analysis"] == "model_ranking"
        return
    reference = tmp_path / "reference.out"
    assert main(_rank_args(files, "--format", expected, "--output", str(reference))) == 0
    assert _without_timestamp(text) == _without_timestamp(reference.read_text(encoding="utf-8"))
    assert text.startswith({"html": "<!doctype html>", "csv": "Rank,"}.get(expected, "# OpenBench"))


def test_rank_explicit_format_wins_over_extension(tmp_path, capsys):
    files = _three_files(tmp_path)
    out = tmp_path / "ranking.html"
    assert main(_rank_args(files, "--format", "markdown", "--output", str(out))) == 0
    assert "Ranking (markdown) written to: " in capsys.readouterr().out
    assert out.read_text(encoding="utf-8").startswith("# OpenBench AI model ranking")
    assert main(_rank_args(files, "--format", "csv", "--output", str(tmp_path / "ranking.json"))) == 0
    assert "Ranking (csv) written to: " in capsys.readouterr().out
    assert (tmp_path / "ranking.json").read_text(encoding="utf-8").startswith("Rank,")


def test_rank_without_output_prints_markdown(tmp_path, capsys):
    files = _three_files(tmp_path)
    assert main(_rank_args(files)) == 0
    assert capsys.readouterr().out.startswith("# OpenBench AI model ranking")


@pytest.fixture
def analyze_args(tmp_path):
    a, b, _ = _three_files(tmp_path)
    return ["analyze", "--results", str(a), str(b), "--metrics", "exact_match",
            "--resamples", "300", "--permutations", "999"]


@pytest.mark.parametrize(
    ("name", "expected", "prefix"),
    [
        ("report.html", "html", "<!doctype html>"),
        ("report.HTM", "html", "<!doctype html>"),
        ("report.md", "markdown", "# OpenBench AI paired comparison"),
        ("report.markdown", "markdown", "# OpenBench AI paired comparison"),
        ("report.csv", "csv", "comparison_id,metric,"),
        ("report.json", "json", "{"),
        ("report.txt", "json", "{"),
        ("report", "json", "{"),
    ],
)
def test_analyze_format_follows_output_extension(
    tmp_path, capsys, analyze_args, name, expected, prefix
):
    output = tmp_path / name
    assert main([*analyze_args, "--output", str(output)]) == 0
    assert capsys.readouterr().out == (
        f"Analysis (paired_comparison, {expected}) written to: {output}\n"
    )
    text = output.read_text(encoding="utf-8")
    assert text.startswith(prefix)

    reference = tmp_path / "explicit.out"
    assert main([*analyze_args, "--format", expected, "--output", str(reference)]) == 0
    assert _without_timestamp(text) == _without_timestamp(reference.read_text(encoding="utf-8"))


def test_analyze_explicit_format_wins_over_extension(tmp_path, capsys, analyze_args):
    output = tmp_path / "report.html"
    assert main([*analyze_args, "--format", "markdown", "--output", str(output)]) == 0
    assert capsys.readouterr().out == (
        f"Analysis (paired_comparison, markdown) written to: {output}\n"
    )
    assert output.read_text(encoding="utf-8").startswith("# OpenBench AI paired comparison")


def test_analyze_without_output_prints_json(capsys, analyze_args):
    assert main(analyze_args) == 0
    default = capsys.readouterr().out
    assert json.loads(default)["analysis"] == "paired_comparison"
    assert main([*analyze_args, "--format", "json"]) == 0
    assert _without_timestamp(default) == _without_timestamp(capsys.readouterr().out)


def test_rank_refuses_incompatible_inputs_without_exploratory(tmp_path, capsys):
    a, b, _ = _three_files(tmp_path)
    other = write_dataset(tmp_path / "other.jsonl", 30, tweak={"item_002": "changed"})
    d = evaluate(other, correct_answers(30), "model-d", tmp_path / "d.json")
    assert main(["rank", "--results", str(a), str(d), "--metric", "exact_match"]) == 1
    assert "incompatible" in capsys.readouterr().err.lower()
    assert main(["rank", "--results", str(a), str(d), "--metric", "exact_match", "--exploratory", "--format", "json"] + ["--resamples", "300", "--permutations", "999"]) == 0
    assert json.loads(capsys.readouterr().out.split("\nWarning")[0])["analysis_mode"] == "exploratory"


def test_rank_models_baseline_verdicts_and_holm_family():
    rng = random.Random(7)
    rows = []
    for _ in range(60):
        base = rng.gauss(0.5, 0.05)
        rows.append([base, base + 0.15 + rng.gauss(0.0, 0.01), base - 0.15 + rng.gauss(0.0, 0.01)])
    out = rank_models(["a", "b", "c"], rows, baseline="a", **FAST).to_dict()
    assert out["baseline"] == "a" and out["baseline_family_size"] == 2
    assert out["metric_direction"] == "higher_is_better"
    by = {c["challenger"]: c for c in out["baseline_comparisons"]}
    assert by["b"]["mean_difference_challenger_minus_baseline"] > 0
    assert by["b"]["verdict"] == "better" and by["c"]["verdict"] == "worse"
    assert by["b"]["difference_confidence_interval"]["lower"] > 0
    assert by["b"]["difference_confidence_interval_adjusted_for_multiplicity"] is False
    assert "unadjusted" in by["b"]["difference_confidence_interval_note"].lower()
    raw = sorted(c["p_value"] for c in out["baseline_comparisons"])
    adjusted = sorted(c["adjusted_p_value"] for c in out["baseline_comparisons"])
    assert adjusted == pytest.approx([min(1.0, 2 * raw[0]), min(1.0, 2 * raw[1])])
    assert len(out["pairwise_tests"]) == 3  # the all-pairs family is still reported

    flipped = rank_models(["a", "b", "c"], rows, baseline="a", higher_is_better=False, **FAST).to_dict()
    assert flipped["metric_direction"] == "lower_is_better"
    assert {c["challenger"]: c["verdict"] for c in flipped["baseline_comparisons"]} == {
        "b": "worse",
        "c": "better",
    }


def test_rank_models_baseline_single_challenger_keeps_raw_p_value():
    rows = [[0.4 + i * 1e-3, 0.5 + i * 1e-3] for i in range(40)]
    out = rank_models(["base", "challenger"], rows, baseline="base", **FAST).to_dict()
    comparison = out["baseline_comparisons"][0]
    assert out["baseline_family_size"] == 1
    assert comparison["adjusted_p_value"] == comparison["p_value"]
    assert comparison["verdict"] == "better"
    assert "one challenger" in out["baseline_interpretation"]


def test_rank_models_baseline_verdict_ignores_unadjusted_ci(monkeypatch):
    from openbench.stats.bootstrap import bootstrap_mean_ci

    monkeypatch.setattr(
        "openbench.stats.ranking.paired_bootstrap_ci",
        lambda diffs, **kwargs: bootstrap_mean_ci([0.0, 0.0], **kwargs),
    )
    rows = [[0.2 + i * 1e-3, 0.6 + i * 1e-3] for i in range(40)]
    out = rank_models(["base", "challenger"], rows, baseline="base", **FAST).to_dict()
    comparison = out["baseline_comparisons"][0]
    assert comparison["difference_confidence_interval"]["lower"] == 0.0
    assert comparison["difference_confidence_interval"]["upper"] == 0.0
    assert comparison["verdict"] == "better"


def test_rank_arms_baseline_uses_shared_items_and_selected_baseline(tmp_path):
    ds = write_dataset(tmp_path / "ds.jsonl", 30)
    a = evaluate(ds, correct_answers(30, wrong=tuple(range(1, 10))), "model-a", tmp_path / "a.json")
    b = evaluate(ds, correct_answers(30, wrong=(1,), missing=(30,)), "model-b", tmp_path / "b.json")
    c = evaluate(ds, correct_answers(30, wrong=tuple(range(1, 20))), "model-c", tmp_path / "c.json")
    arms = [ComparisonArm.from_evaluation_file(p) for p in (a, b, c)]
    out = rank_arms(arms, "exact_match", baseline="b", **FAST)
    assert out["baseline"] == "b" and out["items"] == 29 and out["items_excluded_incomplete"] == 1
    assert {entry["baseline"] for entry in out["compatibility"]} == {"b"}
    assert {entry["challenger"] for entry in out["compatibility"]} == {"a", "c"}
    assert all(c["difference_confidence_interval"]["sample_count"] == 29 for c in out["baseline_comparisons"])
    assert [c["challenger"] for c in out["baseline_comparisons"]] == ["a", "c"]


def test_rank_arms_baseline_passes_metric_direction(monkeypatch, tmp_path):
    a, b, c = _three_files(tmp_path)
    arms = [ComparisonArm.from_evaluation_file(p) for p in (a, b, c)]
    monkeypatch.setattr("openbench.ranking.metric_higher_is_better", lambda metric: False)
    out = rank_arms(arms, "exact_match", baseline="a", **FAST)
    assert out["metric_direction"] == "lower_is_better"
    assert {c["challenger"]: c["verdict"] for c in out["baseline_comparisons"]} == {
        "b": "worse",
        "c": "worse",
    }


def test_rank_cli_unknown_baseline_exits_2_and_lists_arms(tmp_path, capsys):
    files = _three_files(tmp_path)
    assert main(_rank_args(files, "--baseline", "missing")) == 2
    err = capsys.readouterr().err
    assert "Unknown baseline 'missing'" in err
    assert "Available arms: a, b, c" in err
    assert main(_rank_args(files, "--baseline", "model-b", "--format", "json")) == 0
    assert json.loads(capsys.readouterr().out)["baseline"] == "b"


def test_rank_baseline_json_csv_markdown_and_html_are_additive(tmp_path, capsys):
    files = _three_files(tmp_path)
    assert main(_rank_args(files, "--format", "json")) == 0
    default = json.loads(capsys.readouterr().out)
    assert "baseline" not in default and "baseline_comparisons" not in default

    assert main(_rank_args(files, "--format", "json", "--baseline", "a")) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"] == "a" and len(payload["baseline_comparisons"]) == 2
    assert "pairwise_tests" in payload and "observed_rank" in payload["models"][0]

    assert main(_rank_args(files, "--format", "csv")) == 0
    default_header = capsys.readouterr().out.splitlines()[0]
    assert main(_rank_args(files, "--format", "csv", "--baseline", "a")) == 0
    baseline_csv = capsys.readouterr().out
    assert baseline_csv.splitlines()[0].startswith(default_header + ",")
    assert "Verdict vs baseline" in baseline_csv.splitlines()[0]
    csv_rows = list(csv.DictReader(baseline_csv.splitlines()))
    baseline_row = next(r for r in csv_rows if r["Model"] == "a")
    challenger_row = next(r for r in csv_rows if r["Model"] == "b")
    assert baseline_row["Verdict vs baseline"] == "baseline"
    assert challenger_row["Baseline"] == "a"
    assert challenger_row["Verdict vs baseline"] in {"better", "worse", "not distinguishable"}

    assert main(_rank_args(files)) == 0
    assert "Comparisons against baseline" not in capsys.readouterr().out
    assert main(_rank_args(files, "--baseline", "a")) == 0
    markdown = capsys.readouterr().out
    assert markdown.startswith("# OpenBench AI model ranking")
    assert "Comparisons against baseline `a`" in markdown
    assert "unadjusted" in markdown.lower()

    assert main(_rank_args(files, "--format", "html", "--baseline", "a")) == 0
    html = capsys.readouterr().out
    assert "Comparisons against baseline" in html and "unadjusted" in html


def test_rank_baseline_format_follows_output_extension(tmp_path, capsys):
    files = _three_files(tmp_path)
    output = tmp_path / "baseline.csv"
    assert main(_rank_args(files, "--baseline", "a", "--output", str(output))) == 0
    assert "Ranking (csv) written to: " in capsys.readouterr().out
    text = output.read_text(encoding="utf-8")
    assert text.startswith("Rank,") and "Verdict vs baseline" in text


# ---------------------------------------------------------------------------------------------
# Sample-size planning (#34)
# ---------------------------------------------------------------------------------------------
def _brute_force_power(n, p01, p10, alpha=0.05):
    total = 0.0
    p11 = 1 - p01 - p10
    for b in range(n + 1):
        for c in range(n + 1 - b):
            rest = n - b - c
            prob = math.comb(n, b) * math.comb(n - b, c) * p01**b * p10**c * p11**rest
            if mcnemar_exact(b, c).p_value <= alpha:
                total += prob
    return total


@pytest.mark.parametrize("n,p01,p10", [(12, 0.3, 0.05), (25, 0.2, 0.1), (30, 0.15, 0.15)])
def test_exact_power_matches_brute_force_enumeration(n, p01, p10):
    assert mcnemar_power(n, p01, p10) == pytest.approx(_brute_force_power(n, p01, p10), abs=1e-9)


def test_power_matches_monte_carlo():
    rng = random.Random(7)
    n, p01, p10, sims = 80, 0.2, 0.06, 3000
    hits = 0
    for _ in range(sims):
        b = c = 0
        for _ in range(n):
            u = rng.random()
            b += u < p01
            c += p01 <= u < p01 + p10
        hits += mcnemar_exact(b, c).p_value <= 0.05
    mc = hits / sims
    assert abs(mc - mcnemar_power(n, p01, p10)) < 4 * math.sqrt(mc * (1 - mc) / sims)


def test_plan_binary_inputs_and_monotonicity():
    q01, q10 = discordance_under_independence(0.7, 0.05)
    assert (q01, q10) == pytest.approx((0.3 * 0.75, 0.7 * 0.25))
    small = plan_binary(delta=0.1, discordance=0.2)
    large = plan_binary(delta=0.05, discordance=0.2)
    assert small["items_needed"] < large["items_needed"]
    assert small["power_at_items_needed"] >= 0.8
    assert mcnemar_power(small["items_needed"] - 1, small["p01"], small["p10"]) < 0.8
    more_disagreement = plan_binary(delta=0.1, discordance=0.4)
    assert more_disagreement["items_needed"] > small["items_needed"]
    with pytest.raises(ValueError):
        plan_binary(delta=0.3, discordance=0.2)
    with pytest.raises(ValueError):
        plan_binary(delta=0.0, discordance=0.2)
    assert plan_binary(delta=0.01, discordance=0.5, max_n=200)["items_needed"] is None


def test_continuous_plan_and_reverse_mode_agree():
    plan = plan_continuous(delta=0.05, sd_difference=0.3)
    z = 1.959963984540054 + 0.8416212335729143
    assert plan["items_needed"] == math.ceil((z * 0.3 / 0.05) ** 2)
    mdd = minimum_detectable_difference_continuous(plan["items_needed"], sd_difference=0.3)
    assert mdd <= 0.05
    mdd_bin = minimum_detectable_difference_binary(300, baseline_accuracy=0.7)
    q01, q10 = discordance_under_independence(0.7, mdd_bin)
    assert mcnemar_power(300, q01, q10) == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize("n", [300, 4000])
def test_reverse_binary_plan_with_discordance(n):
    psi, alpha, power = 0.2, 0.01, 0.9
    delta = minimum_detectable_difference_binary(n, discordance=psi, alpha=alpha, power=power)
    assert 0 < delta <= psi
    assert mcnemar_power(n, (psi + delta) / 2, (psi - delta) / 2, alpha) >= power
    smaller = delta - 1e-8
    assert mcnemar_power(n, (psi + smaller) / 2, (psi - smaller) / 2, alpha) < power
    forward = plan_binary(delta=delta, discordance=psi, alpha=alpha, power=power)
    assert forward["items_needed"] == n


def test_cli_plan_modes(tmp_path, capsys):
    assert main(["plan", "--discordance", "0.2", "--difference", "0.1", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["items_needed"] == plan_binary(delta=0.1, discordance=0.2)["items_needed"]
    assert main(["plan", "--items", "200", "--baseline-accuracy", "0.7"]) == 0
    report = capsys.readouterr().out
    assert "smallest difference" in report and "0.1237" in report
    assert "independent errors" in report
    assert main(["plan", "--continuous", "--sd-difference", "0.3", "--difference", "0.05", "--format", "csv"]) == 0
    assert "items_needed" in capsys.readouterr().out
    assert main(["plan", "--difference", "0.1"]) == 2
    a, b, _ = _three_files(tmp_path)
    assert main(["plan"]) == 2


def test_cli_reverse_plan_with_discordance(capsys):
    assert main(["plan", "--items", "300", "--discordance", "0.2"]) == 0
    report = capsys.readouterr().out
    assert "smallest difference detectable" in report
    assert "discordance rate given" in report


@pytest.mark.parametrize("psi", ["0", "0.2"])
def test_cli_reverse_plan_unreachable(capsys, psi):
    assert main(["plan", "--items", "5", "--discordance", psi]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "target power" in captured.err.lower()


def test_cli_reverse_plan_from_paired_pilots(tmp_path, capsys):
    ds = write_dataset(tmp_path / "ds.jsonl", 11)
    exp = tmp_path / "exp"
    evaluate(ds, correct_answers(11, wrong=(1,)), "a", exp / "run_a" / "evaluation.json")
    evaluate(ds, correct_answers(11, wrong=(2,), missing=(11,)), "b",
             exp / "run_b" / "evaluation.json", shuffle=True)
    args = ["plan", "--items", "300", "--format", "json"]
    assert main([*args, "--pilot-runs", "run_a", "run_b", "--experiments-dir", str(exp)]) == 0
    pilot = json.loads(capsys.readouterr().out)
    assert pilot["pilot"]["pilot_items"] == 10
    assert pilot["discordance"] == 0.2
    assert pilot["assumption"] == "discordance rate estimated from the pilot runs"
    assert main([*args, "--discordance", "0.2"]) == 0
    given = json.loads(capsys.readouterr().out)
    assert pilot["minimum_detectable_difference"] == given["minimum_detectable_difference"]


def test_cli_plan_refuses_discordance_with_pilot_runs(tmp_path, capsys):
    ds = write_dataset(tmp_path / "ds.jsonl", 11)
    exp = tmp_path / "exp"
    evaluate(ds, correct_answers(11, wrong=(1,)), "a", exp / "run_a" / "evaluation.json")
    evaluate(ds, correct_answers(11, wrong=(2,), missing=(11,)), "b",
             exp / "run_b" / "evaluation.json", shuffle=True)
    assert main([
        "plan", "--items", "300", "--format", "json",
        "--pilot-runs", "run_a", "run_b", "--experiments-dir", str(exp),
        "--discordance", "0.2",
    ]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "give --discordance or --pilot-runs, not both" in captured.err


def test_cli_plan_from_pilot_runs(tmp_path, capsys):
    exp = tmp_path / "exp"
    ds = write_dataset(tmp_path / "ds.jsonl", 20)
    for model in ("p-a", "p-b"):
        assert main(["run", "--dataset", str(ds), "--provider", "mock", "--model", model, "--experiments-dir", str(exp), "--no-cache"]) == 0
    capsys.readouterr()
    assert main(["runs", "list", "--experiments-dir", str(exp), "--format", "json"]) == 0
    ids = [r["run_id"] for r in json.loads(capsys.readouterr().out)]
    assert main(["plan", "--pilot-runs", *ids, "--difference", "0.05", "--experiments-dir", str(exp), "--format", "json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pilot"]["pilot_items"] == 20 and out["provider_calls"] == 0


def test_cli_plan_pilot_costs(tmp_path, capsys):
    exp = tmp_path / "exp"
    ds = write_dataset(tmp_path / "ds.jsonl", 20)
    for model in ("p-a", "p-b"):
        assert main(["run", "--dataset", str(ds), "--provider", "mock", "--model", model,
                     "--experiments-dir", str(exp), "--no-cache"]) == 0
    capsys.readouterr()
    assert main(["runs", "list", "--experiments-dir", str(exp), "--format", "json"]) == 0
    ids = [r["run_id"] for r in json.loads(capsys.readouterr().out)]
    for rid, total in zip(ids, (2.0, 4.0), strict=True):
        path = exp / rid / "performance.json"
        perf = json.loads(path.read_text(encoding="utf-8"))
        perf["estimated_cost"] = {"estimated_total_cost": total, "currency": "USD"}
        path.write_text(json.dumps(perf), encoding="utf-8")
    args = ["plan", "--pilot-runs", *ids, "--difference", "0.05", "--experiments-dir", str(exp)]
    assert main([*args, "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [run["cost_per_item"] for run in result["cost"]["runs"]] == pytest.approx([0.1, 0.2])
    assert result["cost"]["estimated_total_cost"] == pytest.approx(0.3 * result["items_needed"])
    for fmt in ("markdown", "csv", "html"):
        assert main([*args, "--format", fmt]) == 0
        text = capsys.readouterr().out
        assert "0.1 USD" in text and "0.2 USD" in text and "user-supplied prices" in text

    path = exp / ids[1] / "performance.json"
    perf = json.loads(path.read_text(encoding="utf-8"))
    perf["estimated_cost"]["currency"] = "EUR"
    path.write_text(json.dumps(perf), encoding="utf-8")
    assert main([*args, "--format", "json"]) == 0
    assert "different currencies" in json.loads(capsys.readouterr().out)["cost"]["unknown_reason"]
    perf["estimated_cost"] = None
    path.write_text(json.dumps(perf), encoding="utf-8")
    for fmt in ("markdown", "csv", "html"):
        assert main([*args, "--format", fmt]) == 0
        assert "Unknown:" in capsys.readouterr().out
    assert main(["plan", "--difference", "0.1", "--discordance", "0.2", "--format", "json"]) == 0
    assert "cost" not in json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------------------------------------
# Variance components (#45)
# ---------------------------------------------------------------------------------------------
def test_variance_components_hand_example():
    matrix = [[1, 1, 1], [1, 0, 1], [0, 0, 0], [0, 1, 1]]
    comps = variance_components(matrix)
    means = [1, 2 / 3, 0, 2 / 3]
    grand = sum(means) / 4
    msw = sum((v - means[i]) ** 2 for i, r in enumerate(matrix) for v in r) / (4 * 2)
    msb = 3 * sum((m - grand) ** 2 for m in means) / 3
    assert comps["sigma2_repetition"] == pytest.approx(msw)
    assert comps["sigma2_item"] == pytest.approx(max(0, (msb - msw) / 3))
    assert comps["share_repetition"] + comps["share_item"] == pytest.approx(1.0)
    assert variance_components([[1.0], [0.0]])["unavailable_reason"]


def test_variance_components_recover_known_values():
    """Averaged over seeds, the ANOVA estimates are close to the true components (4 and 1)."""
    items, reps = [], []
    for seed in range(5):
        rng = random.Random(seed)
        rows = []
        for _ in range(400):
            item = rng.gauss(0, 2.0)  # sigma2_item = 4
            rows.append([item + rng.gauss(0, 1.0) for _ in range(4)])  # sigma2_rep = 1
        comps = variance_components(rows)
        items.append(comps["sigma2_item"])
        reps.append(comps["sigma2_repetition"])
    assert sum(items) / 5 == pytest.approx(4.0, rel=0.1)
    assert sum(reps) / 5 == pytest.approx(1.0, rel=0.06)


def test_two_level_ci_is_seeded_and_covers_mean():
    rows = [[0.1 * i + 0.01 * r for r in range(3)] for i in range(10)]
    a = two_level_bootstrap_ci(rows, resamples=400, analysis_seed=1)
    b = two_level_bootstrap_ci(rows, resamples=400, analysis_seed=1)
    assert a == b and a["lower"] <= a["estimate"] <= a["upper"]


def test_two_level_ci_coverage_simulation():
    rng = random.Random(21)
    sims, hits = 80, 0
    for _ in range(sims):
        rows = []
        for _ in range(25):
            item = rng.gauss(0.0, 1.0)
            rows.append([item + rng.gauss(0.0, 1.0) for _ in range(3)])
        ci = two_level_bootstrap_ci(rows, resamples=400, analysis_seed=rng.randrange(10**6))
        hits += ci["lower"] <= 0.0 <= ci["upper"]
    assert hits / sims >= 0.88


def test_decompose_variability_reports_components(tmp_path):
    from test_variability import _evals  # reuse the v0.4.0 helper

    rep = decompose_variability(_evals(tmp_path, [[1, 1, 1], [1, 0, 1], [0, 0, 0], [0, 1, 1]]), resamples=300)
    vc = rep["metrics"]["exact_match"]["variance_components"]
    assert vc["items_used_complete_cases"] == 4
    assert "Re-running explains" in vc["summary"]
    assert vc["two_level_confidence_interval"]["resamples"] == 300


# ---------------------------------------------------------------------------------------------
# Metric–human agreement (#46)
# ---------------------------------------------------------------------------------------------
def test_human_majority_and_metric_preference():
    assert human_majority(["A", "A", "B"]) == "A"
    assert human_majority(["A", "B"]) is None
    assert human_majority(["neither", "tie"]) == "tie"
    assert human_majority(["neither"]) is None
    assert metric_preference(1.0, 0.0) == "A" and metric_preference(0.0, 1.0) == "B"
    assert metric_preference(0.5, 0.5) == "tie" and metric_preference(None, 1.0) is None


def test_agreement_report_counts_and_kappa():
    human = {"t1": ["A"], "t2": ["B", "B"], "t3": ["A", "B"], "t4": ["tie"], "t5": ["A"]}
    auto = {"t1": "A", "t2": "B", "t3": "A", "t4": "A", "t5": None, "t6": "B"}
    rep = agreement_report(human, auto, categories={"t1": "x", "t2": "y", "t4": "x"}, resamples=200)
    assert rep["tasks_compared"] == 3
    assert rep["tasks_excluded"] == {"no_automatic_label": 1, "no_human_annotations": 1, "no_human_majority": 1}
    assert rep["percent_agreement"] == pytest.approx(2 / 3)
    assert rep["decisive_tasks"] == 2 and rep["decisive_agreement"] == 1.0
    assert rep["confusion_human_by_automatic"]["tie"]["A"] == 1
    assert rep["by_category"]["x"]["tasks"] == 2


def _prefs_setup(tmp_path, capsys):
    ds = write_dataset(tmp_path / "ds.jsonl", 12)
    a = evaluate(ds, correct_answers(12, wrong=(1, 2, 3)), "model-a", tmp_path / "a.json")
    b = evaluate(ds, correct_answers(12, wrong=(4,)), "model-b", tmp_path / "b.json")
    out = tmp_path / "prefs"
    assert main(["preferences", "create", "--results", str(a), str(b), "--output", str(out)]) == 0
    capsys.readouterr()
    key = json.loads((out / "tasks.key.json").read_text())
    return a, b, out, key


def _display(key, task, model_outcome):
    if model_outcome in ("tie", "neither"):
        return model_outcome
    order = task["display_order"]
    return {"AB": {"A": "response_1", "B": "response_2"}, "BA": {"A": "response_2", "B": "response_1"}}[order][model_outcome]


def test_cli_preferences_compare_metric(tmp_path, capsys):
    a, b, out, key = _prefs_setup(tmp_path, capsys)
    rows = []
    for t in key["tasks"]:
        i = int(t["record_id"].split("_")[1])
        truth = "B" if i in (1, 2, 3) else ("A" if i == 4 else "tie")
        rows.append({"annotation_id": f"h-{t['task_id']}", "task_id": t["task_id"], "annotator_id": "h1",
                     "outcome": _display(key, t, truth)})
    ann = tmp_path / "ann.jsonl"
    ann.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert main(["preferences", "analyze", "--key", str(out / "tasks.key.json"), "--annotations", str(ann),
                 "--compare-metric", "exact_match", "--metric-results", str(a), str(b), "--resamples", "200"]) == 0
    result = json.loads(capsys.readouterr().out)
    agreement = result["metric_agreement"]
    assert agreement["tasks_compared"] == 12 and agreement["percent_agreement"] == 1.0
    assert agreement["automatic"] == "metric:exact_match"
    assert main(["preferences", "analyze", "--key", str(out / "tasks.key.json"), "--annotations", str(ann),
                 "--compare-metric", "exact_match", "--metric-results", str(a), str(b), "--resamples", "200", "--format", "markdown"]) == 0
    assert "Agreement of `metric:exact_match`" in capsys.readouterr().out
    assert main([
        "preferences", "analyze", "--key", str(out / "tasks.key.json"), "--annotations", str(ann),
        "--compare-metric", "exact_match", "--metric-results", str(a), str(b),
        "--resamples", "200", "--format", "html",
    ]) == 0
    page = capsys.readouterr().out
    assert "metric:exact_match" in page and "Decisive-task agreement" in page


@pytest.fixture
def preference_analysis_args(tmp_path, capsys):
    _, _, out, key = _prefs_setup(tmp_path, capsys)
    annotations = tmp_path / "annotations.jsonl"
    rows = [
        {"annotation_id": f"a-{i}", "task_id": task["task_id"],
         "annotator_id": "rater", "outcome": "response_1"}
        for i, task in enumerate(key["tasks"])
    ]
    annotations.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return [
        "preferences", "analyze", "--key", str(out / "tasks.key.json"),
        "--annotations", str(annotations), "--resamples", "200",
    ]


@pytest.mark.parametrize(
    ("filename", "expected", "prefix"),
    [
        ("prefs.md", "markdown", "# OpenBench AI human preference analysis"),
        ("prefs.markdown", "markdown", "# OpenBench AI human preference analysis"),
        ("prefs.csv", "csv", "model_a,model_b,breakdown,"),
        ("prefs.CSV", "csv", "model_a,model_b,breakdown,"),
        ("prefs.json", "json", "{"),
        ("prefs.txt", "json", "{"),
        ("report", "json", "{"),
        ("prefs.html", "html", "<!doctype html>"),
        ("prefs.htm", "html", "<!doctype html>"),
        ("prefs.HTML", "html", "<!doctype html>"),
    ],
)
def test_preferences_output_infers_format(
    tmp_path, capsys, preference_analysis_args, filename, expected, prefix
):
    output = tmp_path / filename
    assert main([*preference_analysis_args, "--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"Preference analysis ({expected}) written to: {output}\n"
    assert captured.err == ""
    text = output.read_text(encoding="utf-8")
    assert text.startswith(prefix)

    explicit = tmp_path / "explicit.out"
    assert main([
        *preference_analysis_args, "--format", expected, "--output", str(explicit),
    ]) == 0
    assert _without_timestamp(text) == _without_timestamp(explicit.read_text(encoding="utf-8"))


def test_preferences_explicit_format_overrides_extension(
    tmp_path, capsys, preference_analysis_args
):
    output = tmp_path / "prefs.md"
    assert main([*preference_analysis_args, "--format", "csv", "--output", str(output)]) == 0
    assert capsys.readouterr().out == f"Preference analysis (csv) written to: {output}\n"
    assert output.read_text(encoding="utf-8").startswith("model_a,model_b,breakdown,")

    html = tmp_path / "prefs.html"
    assert main([*preference_analysis_args, "--format", "json", "--output", str(html)]) == 0
    assert json.loads(html.read_text(encoding="utf-8"))["analysis"] == "preference_analysis"

    json_path = tmp_path / "prefs.json"
    assert main([*preference_analysis_args, "--format", "html", "--output", str(json_path)]) == 0
    assert json_path.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_preferences_html_matches_json(tmp_path, capsys):
    _, _, out, key = _prefs_setup(tmp_path, capsys)
    # A second rater only sees tasks where A is first, so the two win rates differ.
    rows = [
        {"annotation_id": f"{rater}-{i}", "task_id": task["task_id"],
         "annotator_id": rater, "outcome": "response_1"}
        for i, task in enumerate(key["tasks"])
        for rater in ("r1", "r2")
        if rater == "r1" or task["display_order"] == "AB"
    ]
    ann = tmp_path / "ann.jsonl"
    ann.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    args = [
        "preferences", "analyze", "--key", str(out / "tasks.key.json"),
        "--annotations", str(ann), "--resamples", "200", "--elo",
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    pair = report["pairs"][0]
    stats = pair["overall"]
    assert stats["win_rate_a_task_weighted"] != stats["win_rate_a_annotation_weighted"]
    output = tmp_path / "report.html"
    assert main([*args, "--output", str(output)]) == 0
    page = output.read_text(encoding="utf-8")
    assert "<script" not in page.lower() and "Content-Security-Policy" in page
    assert page.index("Unblinded analysis") < page.index("<table")
    assert "Bradley-Terry" not in page and "Elo" in page
    assert "position_bias" in page and "annotator_imbalance" in page
    assert "display space" in page and "model space" in page
    assert "Methodology" in page and report["provenance"]["parameters_sha256"] in page
    cells = [re.findall(r"<td[^>]*>(.*?)</td>", row) for row in re.findall(r"<tr>(.*?)</tr>", page)]
    assert [str(len(rows)), "2", "12", "0"] in cells
    groups = [("overall", "all", stats)]
    for dim in ("category", "difficulty"):
        groups.extend((dim, k, v) for k, v in pair[f"by_{dim}"].items())
    for dim, label, group in groups:
        ci = group["win_rate_a_confidence_interval"]
        assert [
            pair["model_a"]["source_id"], pair["model_b"]["source_id"], dim, label,
            str(group["tasks_in_win_rate"]), str(group["annotations"]),
            f"{group['win_rate_a_task_weighted']:.4f}", f"[{ci['lower']:.4f}, {ci['upper']:.4f}]",
            f"{group['win_rate_a_annotation_weighted']:.4f}",
            f"{group['tie_rate']:.4f}", f"{group['neither_rate']:.4f}",
        ] in cells


def test_preferences_stdout_defaults_to_json(capsys, preference_analysis_args):
    assert main(preference_analysis_args) == 0
    default = capsys.readouterr().out
    assert json.loads(default)["analysis"] == "preference_analysis"
    assert main([*preference_analysis_args, "--format", "json"]) == 0
    assert _without_timestamp(default) == _without_timestamp(capsys.readouterr().out)


# ---------------------------------------------------------------------------------------------
# LLM judge (#19)
# ---------------------------------------------------------------------------------------------
def test_parse_verdict_and_prompt():
    assert parse_verdict("1") == "1" and parse_verdict("**2**\nbecause") == "2"
    assert parse_verdict("Tie.") == "tie" and parse_verdict("\n\nResponse 2 is better") == "2"
    assert parse_verdict("I cannot decide") is None and parse_verdict("") is None
    assert parse_verdict("2. Response 2 is better.") == "2"  # one distinct token, repeated
    assert parse_verdict("tie_") == "tie"  # trailing punctuation is stripped
    for chatty in (
        "Comparing Response 1 and Response 2, Response 2 is better.",
        "Response 1 is worse than Response 2.",
        "Neither Response 1 nor Response 2 is correct: tie",
        "2, not 1",
    ):
        assert parse_verdict(chatty) is None, chatty
    prompt = build_prompt("Q?", "first", "second", reference="ref")
    assert "[Reference answer]\nref" in prompt and prompt.index("first") < prompt.index("second")


def _sources():
    def src(sid, model, answers):
        items = {f"r{i}": {"prompt": f"What is {i}?", "response": ans, "reference": str(i), "category": "math",
                           "difficulty": "easy", "valid": True} for i, ans in enumerate(answers)}
        return PreferenceSource(sid, model, "1", "local_lookup", items)

    a = src("run_a", "model-a", ["0", "wrong", "2", "wrong but very long answer"])
    b = src("run_b", "model-b", ["no", "1", "2", "3"])
    return a, b


def _correctness_judge(prompt: str) -> str:
    """Picks the response that equals the reference number; tie if both or neither."""
    q = int(prompt.split("[Question]\nWhat is ")[1].split("?")[0])
    r1 = prompt.split("[Response 1]\n")[1].split("\n\n[Response 2]")[0].strip()
    r2 = prompt.split("[Response 2]\n")[1].split("\n\nReply with")[0].strip()
    ok1, ok2 = r1 == str(q), r2 == str(q)
    return "tie" if ok1 == ok2 else ("1" if ok1 else "2")


def test_judge_consistent_correctness_judge():
    a, b = _sources()
    judge = PairwiseJudge(LocalCallableAdapter("judge-x", _correctness_judge), resamples=200)
    out = judge.judge_sources(a, b).to_dict()
    verdicts = {t["record_id"]: t["verdict"] for t in out["tasks"]}
    assert verdicts == {"r0": "A", "r1": "B", "r2": "tie", "r3": "B"}
    assert out["position_consistency_rate"] == 1.0 and out["judge_calls"] == 8
    assert out["judge"]["prompt_version"] == "pairwise-v1" and len(out["judge"]["prompt_sha256"]) == 64
    assert out["win_rate_a"] == pytest.approx((1 + 0 + 0.5 + 0) / 4)


def test_cli_judge_dry_run_and_limit(tmp_path, capsys, monkeypatch):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 4)
    a = evaluate(dataset, correct_answers(4), "model-a", tmp_path / "a.json")
    b = evaluate(dataset, correct_answers(4), "model-b", tmp_path / "b.json")
    args = ["judge", "--results", str(a), str(b), "--judge-provider", "local_callable",
            "--judge-model", "offline", "--no-cache", "--resamples", "200"]
    output = tmp_path / "report.json"

    def fail_provider(*args, **kwargs):
        raise AssertionError("dry run must not create a provider")

    monkeypatch.setattr("openbench.cli.create_provider", fail_provider)
    assert main([*args, "--dry-run", "--limit", "2", "--output", str(output)]) == 0
    text = capsys.readouterr().out
    assert text == "Pairs to judge: 2 of 4 matched pairs\nJudge requests: 4 (two per pair)\n"
    assert not output.exists()

    calls = []
    adapter = LocalCallableAdapter("offline", lambda prompt: calls.append(prompt) or "tie")
    monkeypatch.setattr("openbench.cli.create_provider", lambda *args, **kwargs: adapter)
    assert main([*args, "--limit", "2", "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["pairs_judged"] == 2 and result["pairs_available"] == 4
    assert [t["record_id"] for t in result["tasks"]] == sorted(t["record_id"] for t in result["tasks"])
    assert len(calls) == 4
    from openbench.reporting_v050 import render_judge

    assert "2 of 4 matched pairs" in render_judge(result, "markdown")
    assert "2 of 4 matched pairs" in render_judge(result, "html")
    assert "pairs_judged,pairs_available" in render_judge(result, "csv")
    calls.clear()
    assert main([*args, "--limit", "99", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["pairs_judged"] == 4
    assert len(calls) == 8
    with pytest.raises(SystemExit) as exc:
        main([*args, "--limit", "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize("show_reference", [True, False])
def test_cli_judge_dry_run_pricing(tmp_path, capsys, monkeypatch, show_reference):
    from openbench.performance import ceiling_tokens

    dataset = write_dataset(tmp_path / "dataset.jsonl", 2)
    a = evaluate(dataset, correct_answers(2), "a", tmp_path / "a.json")
    b = evaluate(dataset, correct_answers(2, wrong=(1, 2)), "b", tmp_path / "b.json", shuffle=True)
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"offline": {
        "prompt_cost_per_1k_tokens": 2, "completion_cost_per_1k_tokens": 5, "currency": "EUR",
    }}))
    criteria = tmp_path / "criteria.txt"
    criteria.write_text("Prefer a correct answer.")
    args = [
        "judge", "--results", str(a), str(b), "--judge-provider", "local_callable",
        "--judge-model", "offline", "--dry-run", "--pricing-file", str(prices),
        "--criteria", str(criteria), "--max-tokens", "8",
    ]
    if show_reference:
        args.append("--show-reference")
    counted = []

    def count(prompt):
        counted.append(prompt)
        return ceiling_tokens(prompt)

    def fail_provider(*args, **kwargs):
        pytest.fail("a priced dry run must not create a provider")

    monkeypatch.setattr("openbench.cli.create_provider", fail_provider)
    monkeypatch.setattr("openbench.cli.ceiling_tokens", count)
    assert main([*args, "--limit", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["Pairs to judge: 1 of 2 matched pairs", "Judge requests: 2 (two per pair)"]
    # The two orders cost the same, so the total alone would miss a repeated AB prompt.
    assert counted == [
        build_prompt(
            "Question number 1?", first, second,
            criteria="Prefer a correct answer.", reference="ans1" if show_reference else None,
        )
        for first, second in [("ans1", "wrong"), ("wrong", "ans1")]
    ]
    # Each request allows eight completion tokens. Both pairs have equal-length prompts.
    cost = (sum(map(ceiling_tokens, counted)) * 2 + 2 * 8 * 5) / 1000
    assert f"Estimated cost ceiling: {cost} EUR" in lines[2]
    assert "local token counts" in lines[2] and "user-supplied prices" in lines[2]
    assert main(args) == 0
    assert f"Estimated cost ceiling: {2 * cost} EUR" in capsys.readouterr().out


@pytest.mark.parametrize("priced", [True, False])
def test_cli_judge_says_the_most_it_can_cost_before_the_first_request(tmp_path, capsys, monkeypatch, priced):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 3)
    a = evaluate(dataset, correct_answers(3), "a", tmp_path / "a.json")
    b = evaluate(dataset, correct_answers(3, wrong=(1, 2)), "b", tmp_path / "b.json")
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"offline": {
        "prompt_cost_per_1k_tokens": 2, "completion_cost_per_1k_tokens": 5, "currency": "EUR",
    }}))
    args = ["judge", "--results", str(a), str(b), "--judge-provider", "local_callable", "--judge-model", "offline",
            "--no-cache", "--resamples", "200", "--limit", "2", "--format", "json", "--max-tokens", "8",
            *(["--max-cost", "50"] if priced else []),
            *(["--pricing-file", str(prices)] if priced else [])]
    assert main([*args, "--dry-run"]) == 0
    dry = capsys.readouterr()
    assert dry.err == ""
    before = []

    def answer(prompt):
        before.append(capsys.readouterr().err)
        return "tie"

    adapter = LocalCallableAdapter("offline", answer)
    monkeypatch.setattr("openbench.cli.create_provider", lambda *args, **kwargs: adapter)
    assert main(args) == 0
    assert len(before) == 4
    if priced:
        *_, amount, limit = dry.out.splitlines()
        assert amount.startswith("Estimated cost ceiling: ")
        assert limit == "Cost limit: 50.0 EUR."
        assert before[0] == f"Judge requests: 4 (two per pair). {amount}\n{limit}\n"
    else:
        assert before[0] == ""
    out, err = capsys.readouterr()
    json.loads(out)  # the report, and nothing else
    assert ("This run cost about" in err) == priced


@pytest.mark.parametrize("contents", ["{}", "not JSON"])
def test_cli_judge_pricing_error_precedes_loading_results(tmp_path, capsys, contents):
    prices = tmp_path / "prices.json"
    prices.write_text(contents)
    args = ["--pricing-file", str(prices), "--dry-run"]
    dataset = write_dataset(tmp_path / "dataset.jsonl", 1)
    assert main(["run", "--dataset", str(dataset), "--model", "offline",
                 "--provider", "mock", *args]) == 2
    error = capsys.readouterr().err
    assert str(prices) in error
    assert main(["judge", "--results", "missing-a.json", "missing-b.json",
                 "--judge-provider", "mock", "--judge-model", "offline", *args]) == 2
    captured = capsys.readouterr()
    assert captured.err == error and captured.out == ""


def test_judge_criteria_presets_change_the_prompt_hash():
    a, b = _sources()
    adapter = LocalCallableAdapter("judge-x", _correctness_judge)
    hashes = {name: PairwiseJudge(adapter, criteria_preset=name, resamples=200).prompt_sha256() for name in CRITERIA_PRESETS}
    assert len(set(hashes.values())) == len(CRITERIA_PRESETS)          # every preset is a different prompt
    assert hashes["correctness"] == PairwiseJudge(adapter, resamples=200).prompt_sha256()  # and the default is unchanged
    out = PairwiseJudge(adapter, criteria_preset="safety", resamples=200).judge_sources(a, b).to_dict()
    assert out["judge"]["criteria_preset"] == "safety"
    assert out["judge"]["criteria"] == CRITERIA_PRESETS["safety"]
    assert out["judge"]["prompt_sha256"] == hashes["safety"]
    # A file or the default records no preset, so the report never claims one was used.
    assert PairwiseJudge(adapter, resamples=200).judge_sources(a, b).to_dict()["judge"]["criteria_preset"] is None


def test_rigour_criteria_preset_is_accepted_and_recorded():
    a, b = _sources()
    adapter = LocalCallableAdapter("judge-x", _correctness_judge)
    out = PairwiseJudge(adapter, criteria_preset="rigour", resamples=200).judge_sources(a, b).to_dict()
    assert out["judge"]["criteria_preset"] == "rigour"
    assert out["judge"]["criteria"] == CRITERIA_PRESETS["rigour"]


def test_unknown_criteria_preset_is_refused():
    with pytest.raises(ConfigurationError, match="Unknown criteria preset"):
        PairwiseJudge(LocalCallableAdapter("judge-x", _correctness_judge), criteria_preset="nope")


def test_cli_refuses_criteria_and_preset_together(tmp_path, capsys):
    criteria_file = tmp_path / "criteria.txt"
    criteria_file.write_text("my criteria", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["judge", "--judge-provider", "local", "--judge-model", "m",
              "--criteria", str(criteria_file), "--criteria-preset", "safety"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_judge_position_bias_is_detected_and_scored_as_tie():
    a, b = _sources()
    out = PairwiseJudge(LocalCallableAdapter("judge-y", lambda p: "1"), resamples=200).judge_sources(a, b).to_dict()
    assert out["position_consistency_rate"] == 0.0
    assert all(t["status"] == "inconsistent" and t["verdict"] == "tie" for t in out["tasks"])
    assert out["position_bias"]["share_first_shown_wins"] == 1.0
    assert "low_position_consistency" in {w["code"] for w in out["warnings"]}


def test_judge_chatty_replies_are_unparsed_not_position_bias():
    a, b = _sources()
    reply = "Comparing Response 1 and Response 2, Response 2 is better."
    out = PairwiseJudge(LocalCallableAdapter("judge-z", lambda p: reply), resamples=200).judge_sources(a, b).to_dict()
    assert all(t["status"] == "unparsed_or_failed" and t["verdict"] is None for t in out["tasks"])
    assert out["inconsistent_pairs_scored_as_tie"] == 0
    assert out["position_bias"]["share_first_shown_wins"] is None
    assert out["position_bias"]["decisive_single_order_verdicts"] == 0
    codes = {w["code"] for w in out["warnings"]}
    assert "unparsed_verdicts" in codes
    assert not {"position_bias", "low_position_consistency"} & codes


def test_judge_self_preference_and_unparsed():
    a, b = _sources()
    out = PairwiseJudge(LocalCallableAdapter("model-a", lambda p: "maybe"), resamples=200).judge_sources(a, b).to_dict()
    codes = {w["code"] for w in out["warnings"]}
    assert {"self_preference_risk", "unparsed_verdicts"} <= codes
    assert out["win_rate_a"] is None


@pytest.mark.parametrize(
    ("filename", "format_args", "expected"),
    [
        ("judge.html", [], "html"),
        ("judge.htm", [], "html"),
        ("judge.html", ["--format", "markdown"], "markdown"),
        ("judge.txt", ["--format", "html"], "html"),
        ("judge.json", [], "json"),
        ("judge.csv", [], "csv"),
        ("judge.csv", ["--format", "json"], "json"),
        ("judge.txt", [], "markdown"),
        (None, [], "markdown"),
    ],
)
def test_cli_judge_output_format(tmp_path, capsys, monkeypatch, filename, format_args, expected):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 1)
    a = evaluate(dataset, correct_answers(1), "model-a", tmp_path / "a.json")
    b = evaluate(dataset, correct_answers(1, wrong=(1,)), "model-b", tmp_path / "b.json")
    adapter = LocalCallableAdapter("offline", lambda prompt: "tie")
    monkeypatch.setattr("openbench.cli.create_provider", lambda *args, **kwargs: adapter)
    args = [
        "judge", "--results", str(a), str(b), "--judge-provider", "local_callable",
        "--judge-model", "offline", "--no-cache", "--resamples", "200", *format_args,
    ]
    if filename is None:
        assert main(args) == 0
        text = capsys.readouterr().out
    else:
        output = tmp_path / filename
        assert main([*args, "--output", str(output)]) == 0
        assert capsys.readouterr().out == f"Judge report ({expected}) written to: {output}\n"
        text = output.read_text(encoding="utf-8")
    if expected == "json":
        from openbench.reporting_v050 import render_judge

        stored = json.loads(text)
        assert stored["tasks"][0]["verdict"] == "tie"
        stored["judge"]["criteria"] = "<script>criteria</script>"
        stored["model_a"]["model_name"] = "<script>model</script>"
        stored["warnings"] = [{"code": "sample", "message": "Small <sample>"}]
        page = render_judge(stored, "html")
        assert "Small &lt;sample&gt;" in page
        assert "&lt;script&gt;model" in page and "&lt;script&gt;criteria" in page
        assert "<script" not in page
    elif expected == "html":
        assert text.startswith("<!doctype html>")
        assert "Content-Security-Policy" in text
        for label in (
            "Win rate of A (A = 1, tie = 0.5)",
            "Position consistency (same verdict in both orders)",
            "Share of decisive verdicts for the first-shown response",
            "Share of consistent decisive wins by the longer response",
        ):
            assert f"<td>{label}</td>" in text
        # No interval is computed for position consistency; like the Markdown report, leave it blank.
        assert re.search(r"<td>Position consistency \(same verdict in both orders\)</td><td>[^<]*</td><td></td></tr>", text)
        assert "Per-pair results" in text
    elif expected == "csv":
        assert next(csv.DictReader(text.splitlines()))["verdict"] == "tie"
    else:
        assert text.startswith("# OpenBench AI LLM-judge report\n")


class _JudgeServer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        verdict = _correctness_judge(body["messages"][-1]["content"]) if "[Question]" in body["messages"][-1]["content"] else "tie"
        data = json.dumps({"choices": [{"message": {"content": verdict}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_cli_judge_with_human_agreement(tmp_path, capsys):
    ds = tmp_path / "ds.jsonl"
    ds.write_text("\n".join(json.dumps({"id": f"r{i}", "category": "math", "prompt": f"What is {i}?", "expected_answer": str(i)}) for i in range(6)) + "\n")
    a = evaluate(ds, {f"r{i}": (str(i) if i < 3 else "x") for i in range(6)}, "model-a", tmp_path / "a.json", metrics=("exact_match",))
    b = evaluate(ds, {f"r{i}": (str(i) if i >= 3 else "y") for i in range(6)}, "model-b", tmp_path / "b.json", metrics=("exact_match",))
    prefs_dir = tmp_path / "prefs"
    assert main(["preferences", "create", "--results", str(a), str(b), "--output", str(prefs_dir)]) == 0
    key = json.loads((prefs_dir / "tasks.key.json").read_text())
    rows = [{"annotation_id": f"h{n}", "task_id": t["task_id"], "annotator_id": "h1",
             "outcome": _display(key, t, "A" if int(t["record_id"][1:]) < 3 else "B")} for n, t in enumerate(key["tasks"])]
    ann = tmp_path / "ann.jsonl"
    ann.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JudgeServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        capsys.readouterr()
        code = main(["judge", "--results", str(a), str(b), "--judge-provider", "openai_compatible",
                     "--judge-endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--judge-model", "judge-z",
                     "--key", str(prefs_dir / "tasks.key.json"), "--annotations", str(ann),
                     "--cache-dir", str(tmp_path / "cache"), "--resamples", "200", "--format", "json"])
    finally:
        server.shutdown()
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["position_consistency_rate"] == 1.0
    assert out["human_agreement"]["percent_agreement"] == 1.0 and out["human_agreement"]["tasks_compared"] == 6
    assert out["judge"]["provider"] == "openai_compatible"


# ---------------------------------------------------------------------------------------------
# #30: a one-item stratum stays descriptive with stratum tests
# ---------------------------------------------------------------------------------------------
def test_single_item_stratum_stays_descriptive(tmp_path):
    ds = tmp_path / "ds.jsonl"
    records = [{"id": f"item_{i:03d}", "category": "solo" if i == 1 else "many", "prompt": f"Q{i}?", "expected_answer": f"ans{i}"} for i in range(1, 9)]
    ds.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    a = evaluate(ds, correct_answers(8, wrong=(2, 5)), "model-a", tmp_path / "a.json", metrics=("exact_match",))
    b = evaluate(ds, correct_answers(8, wrong=(1, 3)), "model-b", tmp_path / "b.json", metrics=("exact_match",))
    arms = [ComparisonArm.from_evaluation_file(p) for p in (a, b)]
    out = PairedComparisonEngine().compare(arms, ["exact_match"], ComparisonPolicy(stratum_tests=True, **FAST)).to_dict()
    cats = out["comparisons"][0]["breakdowns"]["by_category"]
    assert cats["solo"]["sample_count"] == 1
    assert cats["solo"]["descriptive_only"] is True and cats["solo"].get("test") is None
    assert "descriptive_only" not in cats["many"] and cats["many"]["test"] is not None and cats["many"]["p_value"] is not None



# ---------------------------------------------------------------------------------------------
# Bounded continuous equivalence (#20)
# ---------------------------------------------------------------------------------------------
def test_bernstein_p_value_inverts_the_bound():
    from openbench.stats.bernstein import _half_width, tost_empirical_bernstein

    rng = random.Random(4)
    diffs = [max(-1.0, min(1.0, rng.gauss(0.01, 0.1))) for _ in range(800)]
    res = tost_empirical_bernstein(diffs, 0.08, 0.05)
    scaled = [(d + 1) / 2 for d in diffs]
    m = sum(scaled) / len(scaled)
    var = sum((x - m) ** 2 for x in scaled) / (len(scaled) - 1)
    # At delta = p_upper the upper bound sits exactly on the margin.
    gap = (0.08 + 1) / 2 - m
    assert _half_width(var, len(diffs), res.p_upper) == pytest.approx(gap, rel=1e-9)
    assert res.p_tost == max(res.p_lower, res.p_upper)
    assert res.result_unadjusted == ("established" if res.p_tost <= 0.05 else "not_established")
    assert res.interval.lower < res.estimate < res.interval.upper


def test_bernstein_edge_cases():
    from openbench.stats.bernstein import tost_empirical_bernstein

    zero = tost_empirical_bernstein([0.0] * 500, 0.05)
    assert zero.result_unadjusted == "established" and zero.p_tost < 0.05
    assert tost_empirical_bernstein([0.0] * 30, 0.05).result_unadjusted == "not_established"
    assert tost_empirical_bernstein([0.5], 0.05).reason == "insufficient_items"
    assert tost_empirical_bernstein([0.5, 1.5], 0.05).reason == "differences_outside_bounds"
    far = tost_empirical_bernstein([0.4] * 300, 0.05)
    assert far.p_upper == 1.0 and far.result_unadjusted == "not_established"
    with pytest.raises(ValueError):
        tost_empirical_bernstein([0.0, 0.0], 0.0)


def test_analyze_cli_bounded_equivalence(tmp_path, capsys):
    ds = write_dataset(tmp_path / "ds.jsonl", 600)
    a = evaluate(ds, correct_answers(600), "model-a", tmp_path / "a.json", metrics=("keyword_coverage",))
    b = evaluate(ds, correct_answers(600), "model-b", tmp_path / "b.json", metrics=("keyword_coverage",))
    base = ["analyze", "--results", str(a), str(b), "--metrics", "keyword_coverage", "--equivalence-margin", "0.05",
            "--resamples", "200", "--permutations", "199"]
    assert main(base) == 0
    eq = json.loads(capsys.readouterr().out)["comparisons"][0]["equivalence"]
    assert eq["procedure"] == "bootstrap_t" or eq["descriptive_only"] is True
    assert main(base + ["--continuous-equivalence", "empirical_bernstein"]) == 0
    out = json.loads(capsys.readouterr().out)
    eq = out["comparisons"][0]["equivalence"]
    assert eq["procedure"] == "empirical_bernstein_tost" and eq["familywise_result"] == "established"
    assert out["parameters"]["continuous_equivalence"] == "empirical_bernstein"


def test_sign_flip_chunk_table_matches_bitwise_reference():
    from openbench.stats.rng import derive_stream
    from openbench.stats.tests import _monte_carlo_sign_flip, sign_flip_test

    rng = random.Random(19)
    for n, perms in ((25, 99), (60, 500), (155, 600)):
        diffs = [rng.uniform(-0.5, 0.5) for _ in range(n)]
        res = sign_flip_test(diffs, permutations=perms, analysis_seed=12, metric="m", arm_a="a", arm_b="b")
        ratios = [d.as_integer_ratio() for d in diffs]
        denom = max(den for _, den in ratios)
        ints = [num * (denom // den) for num, den in ratios]
        s_obs = sum(ints)
        tau_s = res.details["zero_tolerance"]
        # Direct bitwise check via _monte_carlo_sign_flip vs naive loop
        stream = derive_stream(12, "permutation", "m", "a", "b")
        naive_two = naive_ge = naive_le = 0
        import math
        from fractions import Fraction
        tau_int = int(Fraction(1e-12 * max(1.0, math.fsum(abs(d) for d in diffs))) * denom)
        abs_obs = abs(s_obs) - tau_int
        for _ in range(perms):
            bits = stream.getrandbits(n)
            total_s = sum(-v if (bits >> j) & 1 else v for j, v in enumerate(ints))
            if abs(total_s) >= abs_obs:
                naive_two += 1
            if total_s >= s_obs - tau_int:
                naive_ge += 1
            if total_s <= s_obs + tau_int:
                naive_le += 1
        assert tau_s > 0
        assert res.p_value == (1 + naive_two) / (perms + 1)
        assert res.details["p_greater"] == (1 + naive_ge) / (perms + 1)
        assert res.details["p_less"] == (1 + naive_le) / (perms + 1)
        # Also exercise _monte_carlo_sign_flip directly on a short vector
        direct = _monte_carlo_sign_flip(
            ints, perms, derive_stream(12, "permutation", "m", "a", "b").getrandbits,
            abs_obs, s_obs - tau_int, s_obs + tau_int,
        )
        assert direct == (naive_two, naive_ge, naive_le)


def test_bootstrap_and_rank_models_deterministic_with_seed():
    from openbench.stats.bootstrap import bootstrap_mean_ci

    rng = random.Random(99)
    values = [rng.random() for _ in range(50)]
    ci1 = bootstrap_mean_ci(values, resamples=400, analysis_seed=5, metric="m", arm_a="a")
    ci2 = bootstrap_mean_ci(values, resamples=400, analysis_seed=5, metric="m", arm_a="a")
    assert ci1 == ci2

    rows = [[rng.random() for _ in range(5)] for _ in range(60)]
    r1 = rank_models([f"m{i}" for i in range(5)], rows, resamples=300, permutations=599, analysis_seed=11, baseline="m0").to_dict()
    r2 = rank_models([f"m{i}" for i in range(5)], rows, resamples=300, permutations=599, analysis_seed=11, baseline="m0").to_dict()
    assert r1 == r2
