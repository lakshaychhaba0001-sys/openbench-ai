"""A run records where its prices came from, and the reports say it (#422)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.execution import ExecutionConfig
from openbench.experiments import ExperimentManager
from openbench.paired import ComparisonArm
from openbench.performance import (
    PricingConfig,
    format_cost_origin,
    load_pricing_file,
    price_source_columns,
    stored_price_source,
)
from openbench.spend import arm_spend

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"
FLAGS = ("--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "1.5")


@pytest.fixture
def pricing_file(tmp_path: Path) -> Path:
    path = tmp_path / "private-folder" / "prices.json"
    path.parent.mkdir()
    rates = {"prompt_cost_per_1k_tokens": 0.25, "completion_cost_per_1k_tokens": 0.75}
    path.write_text(json.dumps({"m": rates}), encoding="utf-8")
    return path


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    path = tmp_path / "profile.yaml"
    path.write_text(
        "name: priced\n"
        "performance:\n"
        "  pricing:\n"
        "    prompt_cost_per_1k_tokens: 1.0\n"
        "    completion_cost_per_1k_tokens: 2.0\n",
        encoding="utf-8",
    )
    return path


def _run(experiments: Path, *extra: str) -> Path:
    before = set(experiments.glob("run_*"))
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--limit", "3"]
    assert main([*command, "--no-cache", "--experiments-dir", str(experiments), *extra]) == 0
    (run_dir,) = set(experiments.glob("run_*")) - before
    return run_dir


def _performance(run_dir: Path) -> dict:
    return json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))


def _make_old(run_dir: Path) -> None:
    """Remove the new fields, as in a run stored before they existed."""
    for name in ("performance.json", "config.json"):
        path = run_dir / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        block = payload["estimated_cost" if name == "performance.json" else "execution_configuration"]
        block.pop("price_source")
        block.pop("price_source_file", None)
        path.write_text(json.dumps(payload), encoding="utf-8")


def _runs(capsys: pytest.CaptureFixture[str], experiments: Path, *arguments: str) -> str:
    capsys.readouterr()
    assert main(["runs", *arguments, "--experiments-dir", str(experiments)]) == 0
    return capsys.readouterr().out


def _cost_line(shown: str) -> str:
    return next(line for line in shown.splitlines() if "Est. cost" in line).split(":", 1)[1].strip()


def test_each_source_is_stored_in_the_order_the_prices_are_picked(
    tmp_path: Path, pricing_file: Path, profile: Path
) -> None:
    experiments = tmp_path / "experiments"
    from_file = ("--pricing-file", str(pricing_file))
    from_profile = ("--config", str(profile))
    cases = [
        (FLAGS, "cli_flags", None, 0.5),
        (from_file, "pricing_file", "prices.json", 0.25),
        (from_profile, "profile", None, 1.0),
        # The cost flags win over the file, and the file wins over a profile.
        ((*FLAGS, *from_file, *from_profile), "cli_flags", None, 0.5),
        ((*from_file, *from_profile), "pricing_file", "prices.json", 0.25),
    ]
    for arguments, source, name, rate in cases:
        run_dir = _run(experiments, *arguments)
        cost = _performance(run_dir)["estimated_cost"]
        assert cost["prompt_cost_per_1k_tokens"] == rate
        assert stored_price_source(cost) == (source, name)
        assert ("price_source_file" in cost) == (name is not None)

        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        stored = config["execution_configuration"]
        assert stored_price_source(stored) == (source, name)
        assert set(stored["pricing"]) == {
            "prompt_cost_per_1k_tokens", "completion_cost_per_1k_tokens", "currency",
        }
        assert ExperimentManager(experiments).verify_run(run_dir.name).valid


def test_a_run_without_prices_stores_no_source(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "experiments")
    assert _performance(run_dir)["estimated_cost"] is None
    for path in run_dir.iterdir():
        if path.is_file():
            assert "price_source" not in path.read_text(encoding="utf-8")


def test_only_the_name_of_the_pricing_file_is_stored(tmp_path: Path, pricing_file: Path) -> None:
    run_dir = _run(tmp_path / "experiments", "--pricing-file", str(pricing_file))
    texts = [p.read_text(encoding="utf-8") for p in run_dir.rglob("*") if p.is_file()]
    assert any("prices.json" in text for text in texts)
    assert not any("private-folder" in text for text in texts)


def test_runs_show_names_the_source(
    tmp_path: Path, pricing_file: Path, profile: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiments = tmp_path / "experiments"
    for arguments, words in (
        (FLAGS, "prices from the command line"),
        (("--pricing-file", str(pricing_file)), "prices from prices.json"),
        (("--config", str(profile)), "prices from the profile"),
    ):
        run_dir = _run(experiments, *arguments)
        cost = _performance(run_dir)["estimated_cost"]
        line = _cost_line(_runs(capsys, experiments, "show", run_dir.name))
        assert line.endswith(f" USD ({words}; tokens reported by the provider)")
        shown = json.loads(_runs(capsys, experiments, "show", run_dir.name, "--format", "json"))
        assert shown["performance"]["estimated_cost"] == cost


def test_runs_compare_names_the_source_in_every_format(
    tmp_path: Path, pricing_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiments = tmp_path / "experiments"
    ids = [
        _run(experiments, "--pricing-file", str(pricing_file)).name,
        _run(experiments, *FLAGS).name,
        _run(experiments).name,
        _run(experiments, *FLAGS).name,
    ]
    _make_old(experiments / ids[3])
    sources = ["pricing_file", "cli_flags", None, "not_recorded"]
    names = ["prices.json", None, None, None]
    words = [
        "USD (prices from prices.json; tokens reported by the provider)",
        "USD (prices from the command line; tokens reported by the provider)",
        "not estimated (no prices given)",
        "USD (prices from: not recorded; tokens reported by the provider)",
    ]

    models = json.loads(_runs(capsys, experiments, "compare", *ids, "--format", "json"))["models"]
    assert [m["price_source"] for m in models] == sources
    assert [m["price_source_file"] for m in models] == names

    text = _runs(capsys, experiments, "compare", *ids, "--format", "csv")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [row["price_source"] for row in rows] == [s or "n/a" for s in sources]
    assert [row["price_source_file"] for row in rows] == [n or "n/a" for n in names]

    for report_format in ("text", "markdown"):
        report = _runs(capsys, experiments, "compare", *ids, "--format", report_format)
        for run_id, expected in zip(ids, words, strict=True):
            line = next(line for line in report.splitlines() if f"- `{run_id}`" in line)
            assert f"{expected} | Cost/item:" in line

    page = _runs(capsys, experiments, "compare", *ids, "--format", "html")
    for expected in words:
        assert f"{expected}</td>" in page


def test_an_old_run_still_loads_and_shows_not_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiments = tmp_path / "experiments"
    run_dir = _run(experiments, *FLAGS)
    _make_old(run_dir)
    line = _cost_line(_runs(capsys, experiments, "show", run_dir.name))
    assert line.endswith(" USD (prices from: not recorded; tokens reported by the provider)")
    record = ExperimentManager(experiments).load_run_record(run_dir.name)
    assert "price_source" not in record.execution_configuration


class _FailsOnce(MockModelProvider):
    """Fails its first request, so the run has something left to resume."""

    failed = False

    def generate_one(self, record):
        if not self.failed:
            self.failed = True
            raise ConfigurationError("no answer")
        return super().generate_one(record)


@pytest.mark.parametrize("old", [False, True])
def test_a_resumed_run_keeps_its_source(
    tmp_path: Path, pricing_file: Path, old: bool
) -> None:
    from openbench.dataset import DatasetLoader

    manager = ExperimentManager(tmp_path / "experiments")
    record, _, _ = manager.execute_and_record(
        dataset=DatasetLoader.load(SAMPLE),
        provider=_FailsOnce(model_name="m"),
        execution_config=ExecutionConfig(
            use_cache=False, pricing=load_pricing_file(pricing_file, "m")
        ),
    )
    assert record.failed_items == 1
    run_dir = Path(record.run_dir)
    if old:
        _make_old(run_dir)

    resumed, _, _ = manager.resume_run(record.run_id, provider=MockModelProvider(model_name="m"))
    assert resumed.failed_items == 0
    expected = (None, None) if old else ("pricing_file", "prices.json")
    assert stored_price_source(_performance(run_dir)["estimated_cost"]) == expected
    assert stored_price_source(resumed.execution_configuration) == expected


def test_every_repetition_records_the_source_and_spend_reads_it(
    tmp_path: Path, pricing_file: Path
) -> None:
    experiments = tmp_path / "experiments"
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--limit", "2"]
    command += ["--no-cache", "--experiments-dir", str(experiments), "--repetitions", "2"]
    assert main([*command, "--pricing-file", str(pricing_file)]) == 0
    manager = ExperimentManager(experiments)
    first, second = manager.list_runs()

    group = ComparisonArm.from_experiments(manager, first.repeat_group_id)
    spend = arm_spend(group, manager, metric="exact_match")
    assert (spend["price_source"], spend["price_source_file"]) == ("pricing_file", "prices.json")

    _make_old(Path(second.run_dir))
    spend = arm_spend(group, manager, metric="exact_match")
    assert spend["price_source"] == "mixed"
    assert "price_source_file" not in spend

    _make_old(Path(first.run_dir))
    assert arm_spend(group, manager, metric="exact_match")["price_source"] is None


def test_the_source_is_not_part_of_the_prices() -> None:
    plain = PricingConfig(0.5, 1.5)
    marked = PricingConfig(0.5, 1.5, source="pricing_file", source_file="prices.json")
    assert plain == marked and hash(plain) == hash(marked)
    assert plain.to_dict() == marked.to_dict()
    assert not {"price_source", "price_source_file"} & set(plain.estimate_cost(1, 1))
    assert "price_source" not in ExecutionConfig(pricing=plain).to_dict()
    with pytest.raises(ConfigurationError, match="Unknown price source 'website'"):
        PricingConfig(0.5, 1.5, source="website")


@pytest.mark.parametrize(
    ("cost", "words", "source"),
    [
        (None, "", None),
        ({"estimated_total_cost": None, "price_source": "profile"}, "", None),
        ({"estimated_total_cost": 1.0}, "prices from: not recorded", "not_recorded"),
        ({"estimated_total_cost": 1.0, "price_source": ["x"]}, "prices from: not recorded", "not_recorded"),
        ({"estimated_total_cost": 1.0, "price_source": "pricing_file"}, "prices from a pricing file", "pricing_file"),
        (
            {"estimated_total_cost": 1.0, "price_source": "pricing_file", "price_source_file": "a\nb\x1b.json"},
            "prices from a?b?.json",
            "pricing_file",
        ),
        (
            {"estimated_total_cost": 1.0, "price_source": "profile", "token_source": "locally_estimated"},
            "prices from the profile; tokens estimated locally",
            "profile",
        ),
        (
            {
                "estimated_total_cost": 1.0,
                "price_source": "cli_flags",
                "token_source": "mixed_provider_and_estimated",
            },
            "prices from the command line; some tokens estimated locally",
            "cli_flags",
        ),
    ],
)
def test_wording_and_damaged_data(cost: dict | None, words: str, source: str | None) -> None:
    performance = {"estimated_cost": cost}
    assert format_cost_origin(performance) == words
    assert price_source_columns(performance)["price_source"] == source


def test_missing_performance_data_has_no_source() -> None:
    for performance in (None, {}, [], {"estimated_cost": "x"}):
        assert format_cost_origin(performance) == ""
        assert price_source_columns(performance) == {"price_source": None, "price_source_file": None}
