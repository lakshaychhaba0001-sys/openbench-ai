"""Unit tests for OpenBench AI evaluation metrics and normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.configuration import ProfileLoader
from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError, MetricError
from openbench.metrics import (
    METRIC_REGISTRY,
    AccuracyMetric,
    BaseMetric,
    ExactMatchMetric,
    KeywordCoverageMetric,
    MetricResult,
    NormalizationConfig,
    RegexMatchMetric,
    create_metric,
    list_registered_metrics,
    normalize_text,
    register_metric,
)


def _make_record(
    expected: str = "180",
    keywords: list[str] | None = None,
    disallow_substring: bool = False,
    answer_pattern: str | None = None,
) -> DatasetRecord:
    meta: dict = {"difficulty": "easy"}
    if keywords is not None:
        meta["keywords"] = keywords
    if disallow_substring:
        meta["disallow_substring"] = True
    if answer_pattern is not None:
        meta["answer_pattern"] = answer_pattern
    return DatasetRecord(
        id="test_001",
        category="reasoning",
        prompt="Sample prompt?",
        expected_answer=expected,
        metadata=meta,
    )


def test_normalization_default_preserves_punctuation_and_collapses_whitespace() -> None:
    """Default NormalizationConfig strips/collapses whitespace, lowercases, and keeps punctuation."""
    raw = "   Hello,   OpenBench-AI!  \n\t v0.1.0  "
    normalized = normalize_text(raw)
    assert normalized == "hello, openbench-ai! v0.1.0"


def test_normalization_configurable_case_and_punctuation() -> None:
    """NormalizationConfig respects case_sensitive=True and strip_punctuation=True."""
    cfg = NormalizationConfig(
        strip_whitespace=True,
        case_sensitive=True,
        collapse_whitespace=False,
        strip_punctuation=True,
    )
    assert normalize_text(" Answer: 42! ", cfg) == "Answer 42"


def test_normalization_unicode_nfkc() -> None:
    """NFKC normalizes full-width, Japanese, and compatibility characters."""
    cfg = NormalizationConfig(unicode_normalization="NFKC")
    assert normalize_text("\uff21\uff22\uff23\uff11\uff12\uff13", cfg) == "abc123"
    assert normalize_text("\uff83\uff7d\uff84", cfg) == "\u30c6\u30b9\u30c8"
    assert normalize_text("cafe\u0301 \ufb01", cfg) == "caf\u00e9 fi"


def test_normalization_unicode_nfc_hindi_and_latin() -> None:
    """NFC composes Latin accents; U+0958 is a Unicode composition exclusion."""
    cfg = NormalizationConfig(unicode_normalization="NFC")
    assert normalize_text("cafe\u0301", cfg) == "caf\u00e9"
    assert normalize_text("\u0915\u093c", cfg) == "\u0915\u093c"
    assert (
        normalize_text("\u0928\u092e\u0938\u094d\u0924\u0947", cfg)
        == "\u0928\u092e\u0938\u094d\u0924\u0947"
    )


def test_normalization_strip_unicode_punctuation() -> None:
    """strip_unicode_punctuation removes Unicode P* punctuation when enabled."""
    cfg = NormalizationConfig(strip_punctuation=True, strip_unicode_punctuation=True)
    raw = "\u201cHello\u2014world!\u201d \u0928\u092e\u0938\u094d\u0924\u0947\u0964"
    assert normalize_text(raw, cfg) == "helloworld \u0928\u092e\u0938\u094d\u0924\u0947"


def test_normalization_config_to_dict_and_defaults() -> None:
    """to_dict includes Unicode fields and default config preserves prior behavior."""
    default_cfg = NormalizationConfig()
    assert default_cfg.unicode_normalization is None
    assert default_cfg.strip_unicode_punctuation is False
    assert "unicode_normalization" not in default_cfg.to_dict()
    assert "strip_unicode_punctuation" not in default_cfg.to_dict()
    assert (
        normalize_text("  \u201cHello\u2014OpenBench!\u201d \uff21  ")
        == "\u201chello\u2014openbench!\u201d \uff41"
    )

    custom_dict = NormalizationConfig(
        unicode_normalization="NFKC",
        strip_unicode_punctuation=True,
    ).to_dict()
    assert custom_dict["unicode_normalization"] == "NFKC"
    assert custom_dict["strip_unicode_punctuation"] is True


def test_normalization_invalid_unicode_normalization_raises() -> None:
    """Invalid unicode_normalization mode raises ValueError."""
    with pytest.raises(ValueError):
        NormalizationConfig(unicode_normalization="NFD")


def test_normalization_profile_loader_unicode_options() -> None:
    """ProfileLoader accepts valid Unicode normalization options and rejects NFD."""
    profile = ProfileLoader.validate_dict(
        {
            "name": "test-prof",
            "normalization": {
                "unicode_normalization": "NFKC",
                "strip_unicode_punctuation": True,
                },
        }
    )
    assert profile.normalization.unicode_normalization == "NFKC"
    assert profile.normalization.strip_unicode_punctuation is True
    with pytest.raises(ConfigurationError):
        ProfileLoader.validate_dict({
            "name": "test-prof",
            "normalization": {"unicode_normalization": "NFD"},
            })


def test_exact_match_metric_passes_and_fails_accurately() -> None:
    """ExactMatchMetric scores 1.0 on normalized exact match and 0.0 on extra framing."""
    record = _make_record(expected="180")
    metric = ExactMatchMetric()

    res_pass = metric.compute_item(record, "  180 \n")
    assert res_pass.passed is True
    assert res_pass.score == 1.0

    res_fail = metric.compute_item(record, "The answer is 180.")
    assert res_fail.passed is False
    assert res_fail.score == 0.0


def test_exact_match_metric_case_sensitive_option() -> None:
    """ExactMatchMetric respects case_sensitive=True when configured."""
    record = _make_record(expected="ACKNOWLEDGED")
    metric = ExactMatchMetric(
        normalization=NormalizationConfig(case_sensitive=True)
    )

    assert metric.compute_item(record, "ACKNOWLEDGED").passed is True
    assert metric.compute_item(record, "acknowledged").passed is False


def test_accuracy_metric_bounded_substring_and_false_prefix_prevention() -> None:
    """AccuracyMetric recognizes bounded answers in sentences while rejecting partial number overlaps."""
    record = _make_record(expected="18")
    metric = AccuracyMetric(rule="exact_or_substring")

    # Should match when '18' appears as a distinct word/number
    res_good = metric.compute_item(record, "The final value is 18.")
    assert res_good.passed is True
    assert res_good.score == 1.0
    assert res_good.details["match_mode"] == "bounded_substring"

    # Must NOT match when '18' is merely a prefix of '180'
    res_bad = metric.compute_item(record, "The final value is 180.")
    assert res_bad.passed is False
    assert res_bad.score == 0.0


def test_accuracy_accepts_an_alternative_in_a_sentence() -> None:
    record = DatasetRecord(
        id="sci_001",
        category="science",
        prompt="Which gas do plants take in for photosynthesis?",
        expected_answer="carbon dioxide",
        metadata={"accepted_answers": ["CO2"]},
    )

    result = AccuracyMetric().compute_item(record, "It's CO2.")

    assert result.score == 1.0
    assert result.passed is True
    assert result.details == {
        "rule": "exact_or_substring",
        "match_mode": "bounded_substring",
        "normalized_expected": "carbon dioxide",
        "normalized_response": "it's co2.",
        "matched_answer": "CO2",
    }


@pytest.mark.parametrize(
    ("rule", "disallow_substring", "response", "mode"),
    [
        ("exact_or_substring", False, "CO20", "none"),
        ("exact_or_substring", True, "It's CO2.", "none"),
        ("exact_or_substring", True, " co2 ", "exact"),
        ("exact_only", False, "It's CO2.", "none"),
        ("exact_only", False, " co2 ", "exact"),
        ("word_boundary", False, "It's CO2.", "word_boundary"),
        ("word_boundary", False, "CO20", "none"),
        ("word_boundary", True, "It's CO2.", "none"),
    ],
)
def test_accuracy_alternatives_follow_the_record_rule(
    rule: str, disallow_substring: bool, response: str, mode: str
) -> None:
    record = _make_record(expected="carbon dioxide", disallow_substring=disallow_substring)
    record.metadata["accepted_answers"] = ["CO2"]

    result = AccuracyMetric(rule=rule).compute_item(record, response)

    assert result.passed is (mode != "none")
    assert result.score == float(result.passed)
    assert result.details["match_mode"] == mode
    assert result.details["matched_answer"] == ("CO2" if result.passed else None)


def test_accuracy_checks_primary_first_then_alternatives_in_list_order() -> None:
    record = _make_record(expected="carbon dioxide")
    record.metadata["accepted_answers"] = ["other", "CO2", "gas"]
    metric = AccuracyMetric()

    primary = metric.compute_item(record, "CO2 is carbon dioxide.")
    assert primary.details["matched_answer"] == "carbon dioxide"
    alternative = metric.compute_item(record, "The gas is co2.")
    assert alternative.details["matched_answer"] == "CO2"


def test_accuracy_normalizes_alternatives_with_the_configured_options() -> None:
    record = _make_record(expected="carbon dioxide")
    record.metadata["accepted_answers"] = ["...", "C.O.2"]
    metric = AccuracyMetric(
        normalization=NormalizationConfig(case_sensitive=True, strip_punctuation=True)
    )

    assert metric.compute_item(record, "CO2").details["matched_answer"] == "C.O.2"
    assert not metric.compute_item(record, "co2").passed
    assert not metric.compute_item(record, "...").passed


def test_accuracy_without_alternatives_preserves_details() -> None:
    record = _make_record(expected="18")
    metric = AccuracyMetric()
    result = metric.compute_item(record, "There are 18.")
    assert result.passed and result.score == 1.0
    assert result.details == {
        "rule": "exact_or_substring",
        "match_mode": "bounded_substring",
        "normalized_expected": "18",
        "normalized_response": "there are 18.",
    }

    # Direct Python input bypasses the dataset loader. A string is not a list.
    record.metadata["accepted_answers"] = "CO2"
    miss = metric.compute_item(record, "C")
    assert not miss.passed
    assert "matched_answer" not in miss.details


def test_accuracy_metric_respects_disallow_substring_metadata() -> None:
    """When record metadata sets disallow_substring=True, AccuracyMetric requires exact match."""
    record = _make_record(expected="ACKNOWLEDGED", disallow_substring=True)
    metric = AccuracyMetric(rule="exact_or_substring")

    assert metric.compute_item(record, "ACKNOWLEDGED").passed is True
    assert metric.compute_item(record, "Status: ACKNOWLEDGED").passed is False


def test_accuracy_metric_invalid_rule_raises_metric_error() -> None:
    """Passing an unsupported rule name to AccuracyMetric raises MetricError."""
    with pytest.raises(MetricError, match="Invalid accuracy correctness rule"):
        AccuracyMetric(rule="fuzzy_magic")


def test_keyword_coverage_partial_and_full_matches() -> None:
    """KeywordCoverageMetric returns matched/missing keywords and accurate coverage percentage."""
    record = _make_record(
        expected="Use Argon2id or bcrypt with a salt.",
        keywords=["Argon2id", "bcrypt", "salt", "plaintext"],
    )
    metric = KeywordCoverageMetric(pass_threshold=0.75)

    res = metric.compute_item(
        record,
        "Always hash passwords with Argon2id or bcrypt using a unique salt.",
    )
    assert res.details["matched_keywords"] == ["Argon2id", "bcrypt", "salt"]
    assert res.details["missing_keywords"] == ["plaintext"]
    assert res.score == 0.75
    assert res.details["coverage_percentage"] == 75.0
    assert res.passed is True


def test_metric_aggregation_penalizes_missing_responses_transparently() -> None:
    """BaseMetric.aggregate divides by total_dataset_items so missing items count as 0.0."""
    metric = ExactMatchMetric()
    item_results = [
        MetricResult(metric_name="exact_match", score=1.0, passed=True),
        MetricResult(metric_name="exact_match", score=1.0, passed=True),
    ]
    agg = metric.aggregate(item_results, total_dataset_items=4)
    assert agg.total_items == 4
    assert agg.evaluated_items == 2
    assert agg.passed_items == 2
    assert agg.score == 0.5
    assert agg.details["evaluated_only_score"] == 1.0
    assert agg.details["missing_items"] == 2


def test_custom_metric_registration_and_lookup() -> None:
    """Developers can subclass BaseMetric, register it, and instantiate it via create_metric."""

    class LengthCheckMetric(BaseMetric):
        name = "non_empty_length"
        version = "0.1.0"
        description = "Checks if response has at least 1 character."

        def __init__(self, normalization: NormalizationConfig | None = None) -> None:
            self.normalization = normalization

        def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult:
            ok = len(response_text.strip()) > 0
            return MetricResult(metric_name=self.name, score=1.0 if ok else 0.0, passed=ok)

    register_metric(LengthCheckMetric)
    inst = create_metric("non_empty_length")
    rec = _make_record("42")
    assert inst.compute_item(rec, "42").passed is True

    with pytest.raises(MetricError, match="Unknown metric"):
        create_metric("non_existent_metric_xyz")
    with pytest.raises(MetricError, match="No metric is called 'exact_match,accuracy'. Write a space between two names"):
        create_metric("exact_match,accuracy")


def test_regex_match_search_default() -> None:
    metric = RegexMatchMetric()
    record = _make_record("42", answer_pattern=r"\b42\b")
    assert metric.compute_item(record, "The answer is 42.").score == 1.0
    assert metric.compute_item(record, "The answer is 43.").score == 0.0
    record_upper = _make_record("ABC-123", answer_pattern=r"[A-Z]{3}-\d+")
    assert metric.compute_item(record_upper, "Ticket ABC-123 resolved").score == 1.0
    assert metric.compute_item(record_upper, "ticket abc-123 resolved").score == 0.0


def test_regex_match_fullmatch() -> None:
    metric = RegexMatchMetric(fullmatch=True)
    record = _make_record("42", answer_pattern=r"\d+")
    assert metric.compute_item(record, "42").score == 1.0
    assert metric.compute_item(record, "The answer is 42").score == 0.0


def test_regex_match_ignore_case() -> None:
    record = _make_record("ABC-123", answer_pattern=r"[A-Z]{3}-\d+")

    default_metric = RegexMatchMetric()
    default_result = default_metric.compute_item(record, "ticket abc-123 resolved")
    assert default_result.score == 0.0
    assert default_result.details["ignore_case"] is False
    assert default_metric.config_summary()["ignore_case"] is False

    ci_metric = RegexMatchMetric(ignore_case=True)
    ci_result = ci_metric.compute_item(record, "ticket abc-123 resolved")
    assert ci_result.score == 1.0
    assert ci_result.details["ignore_case"] is True
    assert ci_metric.config_summary()["ignore_case"] is True

    via_registry = create_metric("regex_match", ignore_case=True)
    assert isinstance(via_registry, RegexMatchMetric)
    assert via_registry.ignore_case is True
    assert via_registry.compute_item(record, "ticket abc-123 resolved").score == 1.0


def test_regex_match_fallback_to_exact_match() -> None:
    metric = RegexMatchMetric()
    record = _make_record("Paris")
    result = metric.compute_item(record, "  paris ")
    assert result.score == 1.0
    assert result.details["fallback"] == "exact_match"


def test_regex_match_invalid_pattern_raises() -> None:
    metric = RegexMatchMetric()
    record = _make_record("42", answer_pattern="[unclosed")
    with pytest.raises(MetricError, match=record.id):
        metric.compute_item(record, "42")


def test_regex_match_registry_lookup() -> None:
    assert "regex_match" in METRIC_REGISTRY
    assert "regex_match" in [m.name for m in list_registered_metrics()]
    assert isinstance(create_metric("regex_match"), RegexMatchMetric)


def test_regex_match_cli_list_and_evaluate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["metrics", "list"]) == 0
    assert "regex_match" in capsys.readouterr().out
    dataset_path = tmp_path / "dataset.jsonl"
    items = [
        {
            "id": "i1", "category": "reasoning", "prompt": "Ticket?",
            "expected_answer": "ABC-123", "metadata": {"answer_pattern": r"[A-Z]{3}-\d+"},
        },
        {
            "id": "i2", "category": "reasoning", "prompt": "Capital?",
            "expected_answer": "Paris", "metadata": {},
        },
    ]
    dataset_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    responses_path = tmp_path / "responses.json"
    responses_payload = {"model_name": "TestModel", "model_version": "1.0", "responses": [
        {"id": "i1", "response": "Ticket ABC-123 resolved"},
        {"id": "i2", "response": "Paris"},
        ]}
    responses_path.write_text(json.dumps(responses_payload), encoding="utf-8")
    out_dir = tmp_path / "out"
    rc = main([
        "evaluate", "--dataset", str(dataset_path), "--responses", str(responses_path),
        "--metrics", "regex_match", "--output", str(out_dir),
        ])
    assert rc == 0
    report_files = list(out_dir.glob("*.json"))
    assert report_files
    assert any("regex_match" in p.read_text(encoding="utf-8") for p in report_files)


def test_exact_match_accepted_answers() -> None:
    """ExactMatchMetric accepts expected_answer or any normalized entry in accepted_answers."""
    record = DatasetRecord(
        id="sci_001",
        category="science",
        prompt="Which gas do plants take in for photosynthesis?",
        expected_answer="carbon dioxide",
        metadata={"accepted_answers": ["CO2"]},
    )
    metric = ExactMatchMetric()

    res_expected = metric.compute_item(record, "  Carbon   dioxide ")
    assert res_expected.passed is True
    assert res_expected.score == 1.0
    assert res_expected.details["matched_answer"] == "carbon dioxide"

    res_alt = metric.compute_item(record, "co2")
    assert res_alt.passed is True
    assert res_alt.score == 1.0
    assert res_alt.details["matched_answer"] == "CO2"

    res_miss = metric.compute_item(record, "oxygen")
    assert res_miss.passed is False
    assert res_miss.score == 0.0
    assert res_miss.details["matched_answer"] is None

    plain_record = _make_record(expected="180")
    res_plain = metric.compute_item(plain_record, "180")
    assert res_plain.passed is True
    assert set(res_plain.details.keys()) == {"normalized_expected", "normalized_response"}


def test_exact_match_ignores_accepted_answers_that_are_not_a_list() -> None:
    """A plain string set from Python is not read one character at a time."""
    record = DatasetRecord(
        id="sci_002",
        category="science",
        prompt="Which gas do plants take in for photosynthesis?",
        expected_answer="carbon dioxide",
        metadata={"accepted_answers": "CO2"},
    )
    result = ExactMatchMetric().compute_item(record, "c")
    assert result.passed is False
    assert set(result.details.keys()) == {"normalized_expected", "normalized_response"}
