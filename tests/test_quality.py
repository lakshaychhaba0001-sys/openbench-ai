"""Dataset and experiment quality audits (plan E1, E3, section 7)."""

from __future__ import annotations

import html
import json
import random
import re
import shutil
from pathlib import Path

import pytest

from _v040_helpers import snapshot
from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
)
from openbench.cli import main
from openbench.quality import (
    DatasetAuditor,
    ExperimentAuditor,
    jaccard,
    normalise_prompt,
    shingles,
)

ROOT = Path(__file__).resolve().parents[1]


def _rec(rid, prompt="What is the capital of France?", answer="Paris", category="geo", **meta):
    return {"id": rid, "category": category, "prompt": prompt, "expected_answer": answer, "metadata": meta}


def _write(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _audit(path, **kw):
    kw.setdefault("use_review_notes", False)
    return DatasetAuditor(**kw).audit(path).to_dict()


def _checks(report):
    return [f["check_id"] for f in report["findings"]]


def _many(n, start=0):
    return [_rec(f"r{i:03d}", prompt=f"Unique question number {i} about topic {i * 7919 % 1000}?", answer=f"a{i}") for i in range(start, start + n)]


def test_clean_dataset_has_no_findings(tmp_path):
    rep = _audit(_write(tmp_path / "d.jsonl", _many(40)))
    assert rep["findings"] == [] and rep["summary"]["errors"] == 0


@pytest.mark.parametrize(("rows", "check", "severity"), [
    ([_rec("a"), _rec("a", prompt="Other?")], "DQ001", "error"),
    ([_rec("a"), _rec("b", prompt="  what is THE capital   of france? ")], "DQ002", "warning"),
    ([_rec("a", prompt="")], "DQ004", "error"),
    ([_rec("a", prompt=5)], "DQ004", "error"),
    ([{"id": "a", "category": "c", "prompt": "Why?"}], "DQ005", "error"),
    ([_rec("a", answer=7)], "DQ005", "error"),
    ([_rec("a", answer="  ")], "DQ006", "warning"),
    ([_rec("a", answer="TBD")], "DQ006", "warning"),
    ([_rec("a", answer="N/A")], "DQ006", "warning"),
    ([_rec("a", answer="Paris", keywords=["Paris", "France"])], "DQ007", "warning"),
    ([_rec("a", expected_schema="not an object")], "DQ008", "error"),
    ([_rec("a", version="0.1.0"), _rec("b", prompt="Q2?", version="0.2.0")], "DQ009a", "warning"),
    ([_rec("a", version="0.1.0"), _rec("b", prompt="Q2?")], "DQ009b", "info"),
    ([_rec("a", difficulty="extreme")], "DQ009c", "warning"),
    (["{not json"], "DQ012", "error"),
    (["[1, 2]"], "DQ012", "error"),
    ([{"category": "c", "prompt": "p", "expected_answer": "x"}], "DQ012", "error"),
    ([_rec("a", category="")], "DQ012", "error"),
])
def test_each_dataset_check_fires(tmp_path, rows, check, severity):
    rows = rows + _many(40, start=100)
    rep = _audit(_write(tmp_path / "d.jsonl", rows))
    hits = [f for f in rep["findings"] if f["check_id"] == check]
    assert hits, _checks(rep)
    assert hits[0]["severity"] == severity
    assert hits[0]["remediation"] or check == "DQ012"


def test_short_answers_are_not_placeholders(tmp_path):
    rep = _audit(_write(tmp_path / "d.jsonl", [_rec("a", answer="2"), _rec("b", prompt="Q?", answer="no")] + _many(40)))
    assert "DQ006" not in _checks(rep)


def test_category_vs_directory_and_cross_file_duplicate_ids(tmp_path):
    _write(tmp_path / "ds" / "geo" / "sample.jsonl", [_rec("a")] + _many(20))
    _write(tmp_path / "ds" / "math" / "sample.jsonl", [_rec("a", prompt="2+2?", category="geo")] + _many(20, start=500))
    rep = _audit(tmp_path / "ds")
    checks = _checks(rep)
    assert "DQ001" in checks and "DQ009d" in checks


def test_normalisation_nfkc_casefold_and_accents_kept():
    assert normalise_prompt("  ＡＢＣ\tSTRASSE  ") == normalise_prompt("abc strasse")
    assert normalise_prompt("Straße") == normalise_prompt("STRASSE")
    assert normalise_prompt("Gödel") != normalise_prompt("Godel")
    assert normalise_prompt("a, b") != normalise_prompt("a b")  # punctuation kept


def test_near_duplicates_threshold_boundary_and_short_prompts(tmp_path):
    base = "The quick brown fox jumps over the lazy dog near the river bank today"
    variant = base.replace("today", "now")
    sim = jaccard(shingles(normalise_prompt(base)), shingles(normalise_prompt(variant)))
    rows = [_rec("a", prompt=base), _rec("b", prompt=variant), _rec("c", prompt="Hi?"), _rec("d", prompt="Hi?")] + _many(40)
    at = _audit(_write(tmp_path / "d.jsonl", rows), near_duplicate_threshold=sim)
    above = _audit(_write(tmp_path / "e.jsonl", rows), near_duplicate_threshold=min(1.0, sim + 1e-6))
    dq3 = [f for f in at["findings"] if f["check_id"] == "DQ003"]
    assert dq3 and dq3[0]["record_ids"] == ["a", "b"] and "heuristic" in dq3[0]["message"]
    assert "DQ003" not in _checks(above)
    assert at["summary"]["short_prompts_not_compared"] == 2
    assert "DQ002" in _checks(at)  # short exact duplicates still caught


def _brute_near_duplicates(
    sets: dict[str, frozenset[str]],
    threshold: float,
) -> tuple[
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    tuple[tuple[str, str], float] | None,
]:
    keys = sorted(sets)
    floor = min(threshold, 0.3)
    brute = {(a, b): jaccard(sets[a], sets[b]) for i, a in enumerate(keys) for b in keys[i + 1 :]}
    above = {p: s for p, s in brute.items() if s >= threshold}
    best: tuple[tuple[str, str], float] | None = None
    for pair, sim in brute.items():
        if sim >= floor and (best is None or sim > best[1] or (sim == best[1] and pair < best[0])):
            best = (pair, sim)
    return brute, above, best


def _assert_near_duplicates_match_brute(
    auditor: DatasetAuditor,
    sets: dict[str, frozenset[str]],
    threshold: float,
) -> dict[tuple[str, str], float]:
    brute, ref_above, ref_best = _brute_near_duplicates(sets, threshold)
    got_above, got_best = auditor._near_duplicate_pairs_and_max(sets)
    assert set(got_above) == set(ref_above)
    for p, s in got_above.items():
        assert s == pytest.approx(ref_above[p])
    if ref_best is None:
        assert got_best is None
    else:
        assert got_best is not None
        assert got_best[0] == ref_best[0]
        assert got_best[1] == pytest.approx(ref_best[1])
    return brute


def test_prefix_filtering_matches_brute_force():
    rng = random.Random(3)
    words = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"]
    prompts = {f"p{i:02d}": " ".join(rng.choice(words) for _ in range(rng.randrange(3, 9))) for i in range(60)}
    sets = {k: shingles(normalise_prompt(v)) for k, v in prompts.items() if len(normalise_prompt(v)) >= 5}
    auditor = DatasetAuditor(near_duplicate_threshold=0.5, use_review_notes=False)
    brute = _assert_near_duplicates_match_brute(auditor, sets, 0.5)
    fast_all, _ = auditor._scan_prefix_candidates(auditor._prepare_prefix_order(sets), 0.3, collect_all=True)
    assert {p for p, s in brute.items() if s >= 0.3} == set(fast_all)
    for p, s in fast_all.items():
        assert s == pytest.approx(brute[p])


@pytest.mark.parametrize("threshold", [0.85, 0.5, 0.2])
def test_near_duplicate_pairs_and_max_matches_reference(threshold):
    datasets = []
    # 1. Random prompts with varying lengths
    rng = random.Random(17)
    words = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"]
    datasets.append({f"r{i:02d}": " ".join(rng.choice(words) for _ in range(rng.randrange(3, 10))) for i in range(50)})
    # 2. Templated prompts with sub-threshold similarities and ties
    datasets.append({
        f"t{i:02d}": f"Question {i}: what is {i} times {i % 5}?"
        for i in range(40)
    })
    # 3. Exact ties at the maximum similarity pair below threshold
    datasets.append({
        "a1": "common prefix alpha beta gamma 11111",
        "a2": "common prefix alpha beta gamma 22222",
        "b1": "common prefix alpha beta gamma 11111",
        "b2": "common prefix alpha beta gamma 22222",
        "z9": "completely different prompt altogether",
    })
    # 4. Pairs above threshold with ties
    datasets.append({
        "x0": "the quick brown fox jumps over the lazy dog near river",
        "x1": "the quick brown fox jumps over the lazy dog near rivers",
        "x2": "the quick brown fox jumps over the lazy dog near rivera",
        "y0": "unrelated math prompt about prime numbers",
    })

    auditor = DatasetAuditor(near_duplicate_threshold=threshold, use_review_notes=False)
    for prompts in datasets:
        sets = {k: shingles(normalise_prompt(v)) for k, v in prompts.items() if len(normalise_prompt(v)) >= 5}
        _assert_near_duplicates_match_brute(auditor, sets, threshold)


def test_near_duplicate_skip_is_reported_not_silent(tmp_path):
    rep = _audit(_write(tmp_path / "d.jsonl", _many(40)), max_records_for_pairwise=10)
    skipped = [f for f in rep["findings"] if f["check_id"] == "DQ014"]
    assert skipped and skipped[0]["severity"] == "info"
    assert rep["summary"]["near_duplicate_check"] == "skipped"


def test_long_prompts_are_skipped_with_info(tmp_path, monkeypatch):
    import openbench.quality as q

    monkeypatch.setattr(q, "MAX_PROMPT_CHARS_FOR_SHINGLES", 50)
    rows = [_rec("long", prompt="x" * 200)] + _many(40)
    rep = _audit(_write(tmp_path / "d.jsonl", rows))
    assert any(f["check_id"] == "DQ014" and f["record_ids"] == ["long"] for f in rep["findings"])


def test_small_dataset_findings(tmp_path):
    assert [f["severity"] for f in _audit(_write(tmp_path / "a.jsonl", _many(5)))["findings"]] == ["warning"]
    assert [f["severity"] for f in _audit(_write(tmp_path / "b.jsonl", _many(20)))["findings"]] == ["info"]


def test_metric_configuration_checks():
    rep = DatasetAuditor(metrics=["exact_match", "no_such_metric"], metric_options={"exact_match": {"bogus": 1}, "f1": {}}, use_review_notes=False).audit(ROOT / "datasets" / "coding" / "sample.jsonl").to_dict()
    dq8 = [f for f in rep["findings"] if f["check_id"] == "DQ008"]
    assert len(dq8) == 3 and all(f["severity"] == "error" for f in dq8)


def test_audit_never_modifies_files_and_is_deterministic(tmp_path):
    path = _write(tmp_path / "d.jsonl", [_rec("a"), _rec("a")] + _many(30))
    before = snapshot(tmp_path)
    one = _audit(path)
    two = _audit(path)
    assert snapshot(tmp_path) == before
    from _v040_helpers import strip_volatile

    assert strip_volatile(one) == strip_volatile(two)


def test_review_notes_only_apply_to_matching_content(tmp_path):
    rows = [json.loads(line) for line in (ROOT / "datasets" / "coding" / "sample.jsonl").read_text().splitlines()]
    edited = [dict(r) for r in rows]
    for r in edited:
        if r["id"] == "coding_003":
            r["prompt"] = r["prompt"] + " "
    path = _write(tmp_path / "coding" / "sample.jsonl", edited)
    rep = DatasetAuditor().audit(path).to_dict()
    f = next(f for f in rep["findings"] if f["record_ids"] == ["coding_003"])
    assert f["check_id"] == "DQ007" and f["classification"] is None  # content changed: note not applied
    other = next(f for f in rep["findings"] if f["record_ids"] == ["coding_007"])
    assert other["classification"] == "documented_historical_exception"


# -- experiment audits ------------------------------------------------------------------


def _fixture_runs(tmp_path) -> ExperimentManager:
    exp = tmp_path / "exp"
    shutil.copytree(ROOT / "tests" / "data" / "v031_run_fixture", exp)
    return ExperimentManager(exp)


def test_experiment_audit_legacy_partial_run(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    manager = _fixture_runs(tmp_path)
    before = snapshot(manager.root)
    rep = ExperimentAuditor(manager).audit_run("run_v031fixtureb").to_dict()
    checks = _checks(rep)
    assert {"EQ001", "EQ002", "EQ009", "EQ005"} <= set(checks)
    assert "EQ003" not in checks
    assert snapshot(manager.root) == before


def test_experiment_audit_detects_tampering_and_invalid_metrics(tmp_path):
    manager = _fixture_runs(tmp_path)
    path = manager.root / "run_v031fixturea" / "evaluation.json"
    data = json.loads(path.read_text())
    data["individual_results"][0]["metrics"]["exact_match"]["score"] = 7.0
    path.write_text(json.dumps(data))
    rep = ExperimentAuditor(manager).audit_run("run_v031fixturea").to_dict()
    assert {"EQ003", "EQ008"} <= set(_checks(rep))
    assert rep["summary"]["errors"] >= 2


def test_experiment_audit_unreadable_config(tmp_path):
    manager = _fixture_runs(tmp_path)
    (manager.root / "run_v031fixturea" / "config.json").write_text("{broken")
    rep = ExperimentAuditor(manager).audit_run("run_v031fixturea").to_dict()
    assert _checks(rep) == ["EQ011"]


def test_group_audit_incomplete_and_inconsistent(tmp_path):
    ds = DatasetLoader.load(str(ROOT / "datasets" / "reasoning" / "sample.jsonl"))
    manager = ExperimentManager(tmp_path / "exp")
    group = manager.execute_repeated(ds, MockModelProvider(), 3, evaluation_config=EvaluationConfig(metric_names=["exact_match"]), execution_config=ExecutionConfig(use_cache=False))
    shutil.rmtree(group.records[2].run_dir)
    rep = ExperimentAuditor(manager).audit_group(group.repeat_group_id).to_dict()
    assert "EQ004" in _checks(rep) and "EQ010" not in _checks(rep)
    clone = Path(group.records[0].run_dir).with_name("run_clone0000")
    shutil.copytree(group.records[0].run_dir, clone)
    cfg = json.loads((clone / "config.json").read_text())
    cfg["run_id"] = "run_clone0000"
    (clone / "config.json").write_text(json.dumps(cfg))
    rep2 = ExperimentAuditor(manager).audit_group(group.repeat_group_id).to_dict()
    assert "EQ010" in _checks(rep2)


def test_external_evaluation_unknown_ids(tmp_path):
    from openbench import Evaluator, ModelResponseSet, ResponseItem

    ds = DatasetLoader.load(str(ROOT / "datasets" / "reasoning" / "sample.jsonl"))
    rs = ModelResponseSet("ext", "1", [ResponseItem(id="reasoning_001", response="x"), ResponseItem(id="zzz_999", response="y")])
    ev = Evaluator(config=EvaluationConfig(metric_names=["exact_match"])).evaluate(ds, rs)
    manager = ExperimentManager(tmp_path / "exp")
    rec = manager.register_external_evaluation(ds, rs, ev)
    checks = _checks(ExperimentAuditor(manager).audit_run(rec.run_id).to_dict())
    assert {"EQ001", "EQ007", "EQ012"} <= set(checks)


def test_cli_quality_checks(tmp_path, capsys, monkeypatch):
    bad = _write(tmp_path / "bad.jsonl", [_rec("a"), _rec("a")] + _many(30))
    assert main(["validate-dataset", str(bad), "--quality-checks", "--output", str(tmp_path / "a.json")]) == 1
    assert json.loads((tmp_path / "a.json").read_text())["summary"]["errors"] == 1
    good = _write(tmp_path / "good.jsonl", [_rec("a", answer="x", keywords=["y"])] + _many(30))
    assert main(["validate-dataset", str(good), "--quality-checks"]) == 0  # warnings only: exit 0 (D18)
    monkeypatch.chdir(ROOT)
    manager = _fixture_runs(tmp_path)
    assert main(["runs", "verify", "run_v031fixturea", "--experiments-dir", str(manager.root), "--quality-checks"]) == 0
    assert main(["runs", "verify", "run_v031fixtureb", "--experiments-dir", str(manager.root), "--quality-checks",
                 "--format", "json", "--audit-output", str(tmp_path / "eq.json")]) == 0
    assert json.loads((tmp_path / "eq.json").read_text())["kind"] == "experiment_audit"


@pytest.mark.parametrize(
    ("filename", "format_args", "expected_format", "prefix"),
    [
        ("audit.md", [], "markdown", "# OpenBench AI quality audit (dataset_audit)"),
        ("audit.markdown", [], "markdown", "# OpenBench AI quality audit (dataset_audit)"),
        ("audit.csv", [], "csv", "check_id,severity,"),
        ("audit.CSV", [], "csv", "check_id,severity,"),
        ("audit.json", [], "json", "{"),
        ("audit.txt", [], "json", "{"),
        ("audit.html", [], "html", "<!doctype html>"),
        ("audit.htm", [], "html", "<!doctype html>"),
        ("audit.HTML", [], "html", "<!doctype html>"),
        ("audit.html", ["--format", "json"], "json", "{"),
        ("audit.json", ["--format", "html"], "html", "<!doctype html>"),
        ("audit", [], "json", "{"),
        ("audit.md", ["--format", "csv"], "csv", "check_id,severity,"),
    ],
)
def test_cli_dataset_audit_output_format(
    tmp_path, capsys, filename, format_args, expected_format, prefix
):
    dataset = _write(tmp_path / "data.jsonl", [_rec("a")])
    output = tmp_path / filename
    args = ["validate-dataset", str(dataset), "--quality-checks", "--output", str(output)]
    assert main([*args, *format_args]) == 0
    assert output.read_text(encoding="utf-8").startswith(prefix)
    message = capsys.readouterr().out.splitlines()[-1]
    assert message == f"Audit report ({expected_format}) written to: {output}"


def _audit_html_rows(page):
    return [
        [html.unescape(cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL)]
        for row in re.findall(r"<tr>(.*?)</tr>", page, re.DOTALL)
    ]


def _assert_audit_html_agrees(page, report):
    assert "<script" not in page.lower() and "Content-Security-Policy" in page
    assert html.escape(report["non_mutation"]) in page
    subject = report["subject"]
    subject_name = subject.get("path") or subject.get("run_id") or subject["repeat_group_id"]
    assert html.escape(subject_name) in page
    counts = report["summary"]
    summary = f"{counts['errors']} error(s), {counts['warnings']} warning(s), {counts['info']} info"
    assert summary in page
    rows = _audit_html_rows(page)
    expected_findings = [
        [
            f["check_id"], f["severity"], f["title"], " ".join(f["record_ids"] + f["run_ids"]),
            f["classification"] or "", f["message"], f["remediation"],
        ]
        for f in report["findings"]
    ]
    expected_parameters = [
        [name, "n/a" if value is None else str(value)]
        for name, value in report["parameters"].items()
    ]
    assert [row for row in rows if len(row) == 7] == expected_findings
    assert [row for row in rows if len(row) == 2] == expected_parameters


@pytest.mark.parametrize(("case", "expected_exit"), [("warning", 0), ("clean", 0), ("error", 1)])
def test_cli_dataset_audit_html_matches_json_and_escapes_values(tmp_path, case, expected_exit):
    marker = """<script>synthetic-id</script>&"'"""
    if case == "clean":
        records = _many(40)
    elif case == "warning":
        records = [_rec(marker, keywords=["absent-term"]), *_many(2)]
    else:
        records = [_rec(marker), _rec(marker, prompt="Different prompt?"), *_many(2)]
    dataset = _write(tmp_path / "data.jsonl", records)
    args = ["validate-dataset", str(dataset), "--quality-checks", "--output"]
    output_json = tmp_path / "audit.json"
    output_html = tmp_path / "audit.html"
    before = dataset.read_bytes()
    assert main([*args, str(output_json)]) == expected_exit
    assert main([*args, str(output_html)]) == expected_exit
    report = json.loads(output_json.read_text(encoding="utf-8"))
    page = output_html.read_text(encoding="utf-8")
    if case == "clean":
        assert report["findings"] == []
    else:
        assert report["findings"] and html.escape(marker) in page
    _assert_audit_html_agrees(page, report)
    assert dataset.read_bytes() == before


@pytest.mark.parametrize(
    "flags",
    [["--output", "audit.md"], ["--format", "json"], ["--output", "audit.md", "--format", "csv"]],
)
def test_cli_plain_validation_explains_audit_flags(tmp_path, capsys, monkeypatch, flags):
    monkeypatch.chdir(tmp_path)
    dataset = _write(tmp_path / "data.jsonl", [_rec("a")])
    assert main(["validate-dataset", str(dataset), *flags]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("Dataset valid:")
    assert "--output and --format only apply with --quality-checks" in captured.err
    assert not (tmp_path / "audit.md").exists()


@pytest.mark.parametrize(
    ("filename", "expected_format", "prefix"),
    [
        ("audit.md", "markdown", "# OpenBench AI quality audit (experiment_audit)"),
        ("audit.markdown", "markdown", "# OpenBench AI quality audit (experiment_audit)"),
        ("audit.csv", "csv", "check_id,severity,"),
        ("audit.json", "json", "{"),
        ("audit.txt", "json", "{"),
        ("audit.html", "html", "<!doctype html>"),
        ("audit.htm", "html", "<!doctype html>"),
        ("audit.HTML", "html", "<!doctype html>"),
    ],
)
def test_cli_runs_verify_audit_output_format(
    tmp_path, capsys, monkeypatch, filename, expected_format, prefix
):
    monkeypatch.chdir(ROOT)
    manager = _fixture_runs(tmp_path)
    output = tmp_path / filename
    assert main([
        "runs", "verify", "run_v031fixturea",
        "--experiments-dir", str(manager.root),
        "--quality-checks",
        "--audit-output", str(output),
    ]) == 0
    assert output.read_text(encoding="utf-8").startswith(prefix)
    message = capsys.readouterr().out.splitlines()[-1]
    assert message == f"Audit report ({expected_format}) written to: {output}"


@pytest.mark.parametrize(
    ("filename", "file_format"),
    [("audit.md", "markdown"), ("audit.html", "html"), ("audit.htm", "html")],
)
def test_cli_runs_verify_audit_output_json_keeps_stdout_valid(
    tmp_path, capsys, monkeypatch, filename, file_format
):
    monkeypatch.chdir(ROOT)
    manager = _fixture_runs(tmp_path)
    output = tmp_path / filename
    assert main([
        "runs", "verify", "run_v031fixturea",
        "--experiments-dir", str(manager.root),
        "--quality-checks",
        "--format", "json",
        "--audit-output", str(output),
    ]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["quality_audit"]["kind"] == "experiment_audit"
    assert f"Audit report ({file_format}) written to: {output}" in captured.err
    if file_format == "html":
        _assert_audit_html_agrees(output.read_text(encoding="utf-8"), parsed["quality_audit"])


def test_cli_runs_verify_audit_output_without_quality_checks_notes_stderr(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    manager = _fixture_runs(tmp_path)
    output = tmp_path / "audit.md"
    assert main([
        "runs", "verify", "run_v031fixturea",
        "--experiments-dir", str(manager.root),
        "--audit-output", str(output),
    ]) == 0
    captured = capsys.readouterr()
    assert "--audit-output only applies with --quality-checks" in captured.err
    assert not output.exists()


def test_audit_keeps_unicode_line_separators_in_prompts(tmp_path):
    path = tmp_path / "unicode.jsonl"
    row = _rec("a", prompt="one\u2028two")
    path.write_text(json.dumps(row, ensure_ascii=False) + "\r\n", encoding="utf-8")
    assert "DQ012" not in _checks(_audit(path))


def test_dq015_flags_accepted_answers_repeating_reference_or_earlier_entry(tmp_path):
    rows = [_rec("gas", prompt="Which gas?", answer="carbon dioxide",
                 accepted_answers=["Carbon Dioxide", "CO2", "co2"])] + _many(40, start=200)
    rep = _audit(_write(tmp_path / "d.jsonl", rows))
    hits = [f for f in rep["findings"] if f["check_id"] == "DQ015"]
    assert [f["details"]["redundant_answer"] for f in hits] == ["Carbon Dioxide", "co2"]
    assert all(f["severity"] == "info" and f["record_ids"] == ["gas"] for f in hits)


def test_dq015_silent_for_distinct_or_absent_accepted_answers(tmp_path):
    rows = [_rec("gas", prompt="Which gas?", answer="carbon dioxide",
                 accepted_answers=["CO2", "carbonic acid gas"])] + _many(40, start=300)
    rep = _audit(_write(tmp_path / "d.jsonl", rows))
    assert [f for f in rep["findings"] if f["check_id"] == "DQ015"] == []
