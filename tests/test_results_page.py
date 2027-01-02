"""``openbench results-page``: web pages with what stored runs showed (v0.6.0, issue #93)."""

from __future__ import annotations

import html
import json
import os
import random
import re
import shlex
from html.parser import HTMLParser
from pathlib import Path

import pytest

import _verdict_examples as ex
from openbench import EvaluationConfig, ExecutionConfig, ExperimentManager
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.exceptions import ConfigurationError
from openbench.metrics import METRIC_REGISTRY
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.metrics.normalization import NormalizationConfig
from openbench.report_results import (
    MARKER,
    _groups,
    _places,
    _result,
    render_results,
    results_report,
    write_pages,
)

VOID = {"meta", "br", "line", "circle"}


class Page(HTMLParser):
    """The IDs and links of a page. Fails on a tag that isn't closed in the right place."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.links: list[str] = []
        self.tags: set[str] = set()
        self.open: list[str] = []
        self.feed(text)
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        found = dict(attrs)
        assert not {"src", "srcset", "onclick", "onerror", "onload"} & set(found)
        if "id" in found:
            self.ids.append(found["id"])
        if tag == "a":
            self.links.append(found["href"])
        if tag not in VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag


def words(page: str) -> str:
    text = re.sub(r"</t[dh]>", " | ", page.partition("<main>")[2])
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def run(manager, tasks: Path, run_id: str, model: str, failed, *, count: int = 40, prefix="support",
        metrics=("exact_match",), **kwargs) -> str:
    options = {k: kwargs.pop(k) for k in ("repetitions",) if k in kwargs}
    provider = ex.Invented(model, ex.replies(count, set(failed), prefix), **kwargs)
    return ex.store_run(manager, tasks, run_id, provider, metrics=metrics, **options)


def report(manager, runs, **kwargs):
    return results_report(ex.load(manager, runs), **{"resamples": 500, **kwargs})


def tables(payload):
    return [t for d in payload["datasets"] for t in d["tables"]]


@pytest.fixture
def three(tmp_path):
    """model-a and model-b can't be told apart; both did better than model-c."""
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 40)
    return manager, [
        run(manager, tasks, "run_a1", "model-a", range(4)),
        run(manager, tasks, "run_b1", "model-b", range(2, 8)),
        run(manager, tasks, "run_c1", "model-c", range(30)),
    ]


# --- the folder from mock runs ----------------------------------------------------------------


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A demo built from mock runs on two datasets, with the commands that anyone would use."""
    root = tmp_path_factory.mktemp("demo")
    runs = []
    for dataset, model, extra in (
        ("reasoning", "demo-a", []), ("reasoning", "demo-b", ["--repetitions", "2"]), ("coding", "demo-a", []),
    ):
        before = {p.name for p in (root / "exp").glob("run_*")}
        assert main(["run", "--dataset", f"datasets/{dataset}/sample.jsonl", "--provider", "mock", "--model", model,
                     "--no-cache", "--experiments-dir", str(root / "exp"), *extra]) == 0
        new = [p for p in (root / "exp").glob("run_*") if p.name not in before]
        group = json.loads((new[0] / "config.json").read_text(encoding="utf-8"))["lineage"]["repeat_group_id"]
        runs.append(group or new[0].name)
    assert main(["results-page", "--runs", *runs, "--experiments-dir", str(root / "exp"), "--output", str(root / "site"),
                 "--resamples", "500"]) == 0
    return root / "site", runs


def test_the_demo_has_a_table_per_dataset_and_metric_and_a_page_per_model(site):
    folder, runs = site
    index = (folder / "index.html").read_text(encoding="utf-8")
    assert "Test data: demo-a and demo-b used the mock provider" in words(index)
    assert "Other tasks can come out differently. So this page doesn't say which model is best in general." in words(index)
    assert index.count("<h2>reasoning/sample</h2>") == index.count("<h2>coding/sample</h2>") == 1
    assert index.count("<h3") == 6
    names = sorted(p.name for p in (folder / "models").iterdir())
    assert [n.rpartition("-")[0] for n in names] == ["demo-a", "demo-b"]
    assert all(run_id in index for run_id in runs)


def test_every_link_leads_somewhere_and_nothing_is_loaded(site):
    folder, _ = site
    files = sorted(folder.rglob("*.html"))
    pages = {p.resolve(): Page(p.read_text(encoding="utf-8")) for p in files}
    for path, page in pages.items():
        assert len(set(page.ids)) == len(page.ids)
        assert not {"script", "img", "iframe", "link", "form", "object"} & page.tags
        text = path.read_text(encoding="utf-8")
        assert "default-src 'none'" in text and "@import" not in text and "url(" not in text
        for link in page.links:
            if link.startswith("https://"):
                assert "openbench-ai" in link  # the documentation links that every report has
                continue
            target, _, anchor = link.partition("#")
            other = (path.parent / target).resolve() if target else path
            assert other in pages, link
            assert not anchor or anchor in pages[other].ids, link


def test_every_score_leads_to_its_run_with_date_and_dataset_hash(site):
    folder, runs = site
    index = (folder / "index.html").read_text(encoding="utf-8")
    for run_id in runs:
        assert re.search(rf'<td class="num"><a [^>]*href="models/[a-z0-9-]+\.html#{run_id}">[\d.]+%</a></td>', index)
    page = words(next((folder / "models").glob("demo-b-*")).read_text(encoding="utf-8"))
    assert re.search(r"Dataset SHA-256 \| [0-9a-f]{64} \|", page)
    assert len(re.findall(r"run_[0-9a-f]{12} \| completed \| 20\d\d-\d\d-\d\dT", page)) == 2


# --- the numbers ------------------------------------------------------------------------------


def test_the_command_under_a_table_gives_the_same_numbers(three, tmp_path, capsys):
    manager, runs = three
    table = tables(report(manager, runs[::-1], analysis_seed=7))[0]
    command = shlex.split(table["command"])
    assert command[-4:] == ["--resamples", "500", "--seed", "7"]
    capsys.readouterr()
    assert main([*command[1:], "--experiments-dir", str(manager.root), "--format", "json"]) == 0
    ranked = json.loads(capsys.readouterr().out)["models"]
    assert [(m["model"], m["mean"], m["rank_interval"]) for m in ranked] == [
        (r["arm_id"], r["score"], r["places"]) for r in table["rows"]
    ]
    for m, r in zip(ranked, table["rows"], strict=True):
        assert r["interval"] == [m["mean_confidence_interval"]["lower"], m["mean_confidence_interval"]["upper"]]


def test_ranges_and_groups_instead_of_one_order(three):
    payload = report(*three)
    (table,) = tables(payload)
    assert table["groups"] == [["run_a1", "run_b1"], ["run_c1"]]
    assert [r["places"] for r in table["rows"]] == [[1, 2], [1, 2], [3, 3]]
    assert [r["not_settled_against"] for r in table["rows"]] == [["run_b1"], ["run_a1"], []]
    page = words(render_results(payload)["index.html"])
    assert ("model-a and model-b did better than model-c, by more than luck would explain. "
            "The order of model-a and model-b is not settled yet.") in page
    assert "Model | Possible place | Score |" in page
    assert "model-a | 1st or 2nd | 90% |" in page and "model-c | 3rd | 25% |" in page
    assert "40 tasks compared" in page and "That is few" not in page


def test_the_order_of_the_runs_changes_nothing(three):
    manager, runs = three
    one, other = report(manager, runs), report(manager, runs[::-1])
    one["provenance"] = other["provenance"] = None
    assert one == other


@pytest.mark.parametrize(
    ("better", "groups"),
    [
        ({"a": "", "b": "", "c": ""}, ["abc"]),
        ({"a": "bc", "b": "c", "c": ""}, ["a", "b", "c"]),
        ({"a": "bc", "b": "", "c": ""}, ["a", "bc"]),
        ({"a": "c", "b": "", "c": ""}, ["abc"]),  # a and c differ, but b joins them
        ({"a": "bd", "b": "d", "c": "d", "d": ""}, ["abc", "d"]),  # a and b differ, but c is in between
    ],
)
def test_a_split_needs_every_pair_across_it(better, groups):
    found = _groups(sorted(better), {a: set(b) for a, b in better.items()})
    assert found == [list(g) for g in groups]


def test_groups_on_random_results():
    rng = random.Random(4)
    for _ in range(300):
        order = list("abcdef")[: rng.randint(1, 6)]
        better = {a: {b for b in order[i + 1:] if rng.random() < 0.8} for i, a in enumerate(order)}
        groups = _groups(order, better)
        assert [a for g in groups for a in g] == order
        cuts = {sum(map(len, groups[:i])) for i in range(1, len(groups))}
        for cut in range(1, len(order)):
            clean = all(b in better[a] for a in order[:cut] for b in order[cut:])
            assert (cut in cuts) == clean


@pytest.mark.parametrize(
    ("failed_a", "failed_b", "sentence"),
    [
        (range(3), range(30), "model-a did better than model-b, by more than luck would explain."),
        (range(3), range(2, 6), "Not settled yet: these runs don't show that any of these models did better than another."),
    ],
)
def test_two_models_in_a_sentence(tmp_path, failed_a, failed_b, sentence):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 40)
    runs = [run(manager, tasks, "run_a1", "model-a", failed_a), run(manager, tasks, "run_b1", "model-b", failed_b)]
    assert sentence in words(render_results(report(manager, runs))["index.html"])


def test_partly_settled_and_one_clear_leader(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 40)
    for run_id, failed in (("run_a", range(8)), ("run_b", range(14)), ("run_c", range(20)), ("run_z", range(40))):
        run(manager, tasks, run_id, run_id.replace("run", "model"), failed)
    page = words(render_results(report(manager, ["run_a", "run_b", "run_c"]))["index.html"])
    assert "The order of model_a, model_b and model_c is only partly settled." in page
    page = words(render_results(report(manager, ["run_a", "run_c", "run_z"]))["index.html"])
    assert ("model_a did better than model_c and model_z, by more than luck would explain. "
            "model_c did better than model_z.") in page
    assert "not known: all tasks scored alike" in page  # 0 of 40: the interval would have no width


def test_tasks_without_a_score_are_counted_and_explained(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 20)
    odd = ex.replies(20, {5}) | {"support_003": "  "}
    ex.store_run(manager, tasks, "run_a1", ex.Invented("model-a", odd, fail_on_ids=["support_002"]), metrics=("exact_match",))
    run(manager, tasks, "run_b1", "model-b", {5}, count=20)
    payload = report(manager, ["run_a1", "run_b1"])
    assert tables(payload)[0]["tasks_compared"] == 19
    page = words(render_results(payload)["index.html"])
    assert "Left out because of model-a: 1 task with a failed request. No model's score counts them." in page
    assert page.count("model-a: 1 of 19 answers was refused or empty, which counts as not solved: 1 empty without a reason.") == 1
    assert "Left out because of model-b" not in page
    assert "19 tasks compared: those with a score for every model here. That is few, so expect wide ranges." in page


def _with_gaps(manager, tasks: Path, failed_b) -> list[str]:
    """model-a is right wherever it answered, but its first 20 of 60 requests failed."""
    odd = ex.Invented("model-a", ex.replies(60, set()), fail_on_ids=[f"support_{i:03}" for i in range(20)])
    ex.store_run(manager, tasks, "run_a1", odd, metrics=("exact_match",))
    return ["run_a1", run(manager, tasks, "run_b1", "model-b", failed_b, count=60)]


def test_missing_results_that_could_turn_it_around_are_named_on_both_pages(tmp_path, capsys):
    manager = ExperimentManager(tmp_path / "exp")
    runs = _with_gaps(manager, ex.write_tasks(tmp_path / "tasks.jsonl", 60), range(20, 35))
    warning = ("model-a (run_a1) and model-b (run_b1): 20 of 60 items are left out, because model-a (run_a1) has no result "
               "for them. If those are the ones it got wrong, the result can turn around.")
    pages = render_results(report(manager, runs))
    index = words(pages["index.html"])
    assert f"did better than model-b, by more than luck would explain. {warning}" in index
    assert "<code>openbench verdict</code> takes that into account." in pages["index.html"]
    own = {name: words(page) for name, page in pages.items() if name != "index.html"}
    assert len(own) == 2 and all(f"exact_match: {warning}" in page for page in own.values())
    for page in pages.values():
        Page(page)
    # `openbench rank` says the same about the same runs, and has the same model first.
    assert main(["rank", "--runs", *runs, "--metric", "exact_match", "--experiments-dir", str(tmp_path / "exp"),
                 "--resamples", "500"]) == 0
    assert warning in capsys.readouterr().out


def test_no_warning_when_the_missing_results_cant_change_it(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    runs = _with_gaps(manager, ex.write_tasks(tmp_path / "tasks.jsonl", 60), range(58))
    pages = render_results(report(manager, runs))
    assert "did better than model-b" in words(pages["index.html"])
    assert "Left out because of model-a: 20 tasks with a failed request." in words(pages["index.html"])
    assert not any("are left out, because" in page for page in pages.values())


def test_a_metric_where_lower_is_better(tmp_path, monkeypatch):
    class Slips(BaseMetric):
        name, score_kind, higher_is_better = "slips", "bounded_continuous", False

        def compute_item(self, record, response_text):
            return MetricResult(self.name, float(response_text != ex.SOLVED), True, {})

    monkeypatch.setitem(METRIC_REGISTRY, "slips", Slips)
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 40)
    runs = [run(manager, tasks, f"run_{m}", m, failed, metrics=("slips",))
            for m, failed in (("a", range(30)), ("b", range(3)), ("c", range(2, 6)))]
    payload = report(manager, runs)
    (table,) = tables(payload)
    assert table["groups"] == [["run_b", "run_c"], ["run_a"]]
    assert [(r["arm_id"], r["places"]) for r in table["rows"]] == [
        ("run_b", [1, 2]), ("run_c", [1, 2]), ("run_a", [3, 3])
    ]
    assert "Lower is better for this metric." in words(render_results(payload)["index.html"])


def _sentences(groups, settled=()):
    """The sentences for groups of models named by one letter, and pairs settled inside a group."""
    better = {a: set("".join(groups[i + 1:])) for i, group in enumerate(groups) for a in group}
    for a, b in settled:
        better[a].add(b)
    rows = [{"arm_id": a, "did_better_than": sorted(better[a])} for a in "".join(groups)]
    return " ".join(_result({"groups": [list(g) for g in groups], "rows": rows}, {a: a.upper() for a in better}))


@pytest.mark.parametrize(
    ("groups", "settled", "text"),
    [
        (["a", "bc"], (), "A did better than B and C, by more than luck would explain. The order of B and C is not settled yet."),
        (["abc"], ["ac"], "The order of A, B and C is only partly settled."),
        (["abcde", "fghij", "k"], (), "The first 5 models in the table did better than every model below, by more than "
         "luck would explain. The order of these models is not settled yet. The next 5 models in the table did better "
         "than K. The order of these models is not settled yet."),
        (["a", "bcdef"], (), "A did better than every model below, by more than luck would explain. "
         "The order of the last 5 models is not settled yet."),
    ],
)
def test_the_sentences_above_a_table(groups, settled, text):
    assert _sentences(groups, settled) == text


@pytest.mark.parametrize(
    ("places", "text"),
    [([1, 1], "1st"), ([1, 2], "1st or 2nd"), ([2, 4], "2nd to 4th"), ([3, 11], "3rd to 11th"), ([12, 13], "12th or 13th"),
     ([21, 23], "21st to 23rd")],
)
def test_places_in_words(places, text):
    assert _places({"places": places}) == text


# --- which runs share a table -----------------------------------------------------------------


def test_one_run_alone_is_shown_without_a_place(three):
    manager, runs = three
    payload = report(manager, runs[:1])
    page = words(render_results(payload)["index.html"])
    assert "| 90% |" in page and "| 40 | run_a1 |" in page
    assert "Not compared: no other run here answered the same tasks" in page
    assert "Possible place" not in page and "How to read the tables" not in page


def test_other_tasks_of_the_same_dataset_get_their_own_table(three, tmp_path):
    manager, runs = three
    data = DatasetLoader.load(str(tmp_path / "tasks.jsonl"))
    some = EvaluationConfig(metric_names=["exact_match"], selected_ids=[r.id for r in data.records[:12]])
    manager.execute_and_record(
        data, ex.Invented("model-d", ex.replies(40, {1})), some, ExecutionConfig(use_cache=False), run_id="run_d1",
    )
    payload = report(manager, [*runs, "run_d1"])
    found = {d["tasks"]: {r["arm_id"] for t in d["tables"] for r in t["rows"]} for d in payload["datasets"]}
    assert found == {40: set(runs), 12: {"run_d1"}}  # the short run doesn't shrink the table of the others


def test_runs_that_were_scored_differently_stand_apart(three, tmp_path):
    manager, runs = three
    data = DatasetLoader.load(str(tmp_path / "tasks.jsonl"))
    evaluation = EvaluationConfig(metric_names=["exact_match"], normalization=NormalizationConfig(case_sensitive=True))
    manager.execute_and_record(
        data, ex.Invented("model-d", ex.replies(40, {1})), evaluation, ExecutionConfig(use_cache=False), run_id="run_d1",
    )
    payload = report(manager, [*runs, "run_d1"])
    together, alone = tables(payload)
    assert [r["arm_id"] for r in alone["rows"]] == ["run_d1"] and len(together["rows"]) == 3
    page = words(render_results(payload)["index.html"])
    assert "In a table of its own: Text normalization configuration differs between arms." in page


def test_runs_with_hardly_a_common_score_are_not_compared(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 6)
    for run_id, failing in (("run_a1", range(3)), ("run_b1", range(3, 6))):
        provider = ex.Invented(run_id, ex.replies(6, ()), fail_on_ids=[f"support_{i:03d}" for i in failing])
        ex.store_run(manager, tasks, run_id, provider, metrics=("exact_match",))
    page = words(render_results(report(manager, ["run_a1", "run_b1"]))["index.html"])
    assert "Not compared: these runs share fewer than two tasks with a score." in page
    assert "3 tasks with a failed request. The score doesn't count them." in page


def test_two_runs_of_one_model_share_a_page_and_keep_their_names_apart(three, tmp_path):
    manager, runs = three
    run(manager, tmp_path / "tasks.jsonl", "run_a2", "model-a", range(5))
    pages = render_results(report(manager, [*runs, "run_a2"]))
    assert len(pages) == 4
    assert "model-a (run_a1)" in words(pages["index.html"]) and "model-a (run_a2)" in words(pages["index.html"])
    (own,) = [text for name, text in pages.items() if name.startswith("models/model-a-")]
    assert 'id="run_a1"' in own and 'id="run_a2"' in own


def test_only_the_chosen_metrics(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    runs = [
        run(manager, tasks, "run_a1", "model-a", {1}, count=10, metrics=("exact_match", "accuracy")),
        run(manager, tasks, "run_b1", "model-b", {2}, count=10, metrics=("exact_match",)),
    ]
    assert [t["metric"] for t in tables(report(manager, runs))] == ["exact_match", "accuracy"]
    payload = report(manager, runs, metrics=["accuracy"])
    assert [t["metric"] for t in tables(payload)] == ["accuracy"]
    assert "run_b1 has none of the metrics shown here." in words(render_results(payload)["index.html"])
    with pytest.raises(ConfigurationError, match="No run was scored with f1. These runs have: exact_match, accuracy."):
        report(manager, runs, metrics=["f1"])


@pytest.fixture
def unscored(tmp_path):
    """Answers with a checklist that nobody and nothing has scored, as ``openbench paste`` stores them."""
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 40)
    runs = [run(manager, tasks, f"run_{m}", m, {1}) for m in "xy"]
    for run_id in runs:
        stored = manager.root / run_id / "evaluation.json"
        data = json.loads(stored.read_text(encoding="utf-8"))
        data["aggregate_results"], data["metrics_used"], data["configuration"]["metric_names"] = {}, [], []
        for item in data["individual_results"]:
            item["metrics"] = {}
        stored.write_text(json.dumps(data), encoding="utf-8")
    return manager, runs


def _words(command: str) -> list[str]:
    """The words of a printed command. Windows prints paths with backslashes and double quotes."""
    windows = os.name == "nt"
    return [word.strip('"') if windows else word for word in shlex.split(command, posix=not windows)]


def test_answers_that_only_people_marked_are_refused_with_the_way_to_their_page(
    unscored, tmp_path, monkeypatch, capsys
):
    manager, runs = unscored
    out = tmp_path / "site"
    assert main(["results-page", "--runs", *runs, "--experiments-dir", str(manager.root), "--output", str(out)]) == 1
    message = capsys.readouterr().err
    assert message.startswith("Error: run_x, run_y: no scores to show yet.") and not out.exists()
    verdict, create = (_words(line) for line in message.splitlines() if line.startswith("  openbench"))

    # The printed commands lead from unmarked answers to the page.
    monkeypatch.chdir(tmp_path)
    assert main(create[1:]) == 0
    sheet = tmp_path / "review" / "marks-me.jsonl"
    lines = [json.loads(line) for line in sheet.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        line["points"] = {point: "no" if point == "no_promise" else "yes" for point in line["points"]}
    sheet.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert main(["review", "report", "review"]) == 0
    assert main([*verdict[1:], "--resamples", "200"]) == 0
    assert "Marked by 1 person, without a judge" in (tmp_path / "verdict.html").read_text(encoding="utf-8")
    with pytest.raises(ConfigurationError, match="no scores"):
        report(manager, runs)


def test_one_run_without_scores_gets_no_command(unscored, tmp_path, capsys):
    manager, runs = unscored
    assert main(["results-page", "--runs", runs[0], "--experiments-dir", str(manager.root), "--output", str(tmp_path / "s")]) == 1
    assert "openbench verdict" not in capsys.readouterr().err  # it needs two runs


def test_a_run_without_scores_beside_others_is_named(three, unscored, tmp_path, capsys):
    manager, runs = three
    out = tmp_path / "site"
    assert main(["results-page", "--runs", *runs, "run_x", "--experiments-dir", str(manager.root), "--output", str(out),
                 "--resamples", "200"]) == 0
    assert "Without a score there: run_x." in capsys.readouterr().out
    page = words((out / "index.html").read_text(encoding="utf-8"))
    assert "Scores of 3 models on 1 dataset" in page and "run_x has none of the metrics shown here." in page
    own = words(next((out / "models").glob("x-*")).read_text(encoding="utf-8"))
    assert "None yet: these runs have no score for the metrics on this page." in own


def test_a_run_that_is_also_in_a_group_is_refused(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 5)
    group = run(manager, tasks, "grp_" + "a" * 12, "model-a", {1}, count=5, repetitions=2)
    member = manager.list_runs(repeat_group_id=group)[0].run_id
    with pytest.raises(ConfigurationError, match=f"{member} is part of both"):
        report(manager, [group, member])


# --- safe to share ----------------------------------------------------------------------------


def test_no_prompt_answer_system_prompt_or_path_on_any_page(three, tmp_path):
    manager, runs = three
    provider = ex.Invented("model-d", ex.replies(40, {1}))
    provider.inference_config = {"system_prompt": "You work for Example Shop.", "endpoint": "https://private.example",
                                 "temperature": 0.2}
    ex.store_run(manager, tmp_path / "tasks.jsonl", "run_d1", provider, metrics=("exact_match",))
    pages = "".join(render_results(report(manager, [*runs, "run_d1"])).values())
    for secret in ("charged twice", ex.SOLVED, "time, polite", "Example Shop", "private.example", str(tmp_path), "exp/run"):
        assert html.escape(secret) not in pages, secret
    assert "temperature 0.2, a system prompt (its text isn&#x27;t shown here)" in pages


def test_names_are_only_ever_text(tmp_path):
    name = '../../<img src=x onerror=alert(1)>"&'
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    runs = [run(manager, tasks, "run_a1", name, {1}, count=10), run(manager, tasks, "run_b1", "模型", {2}, count=10),
            run(manager, tasks, "run_c1", "con", {2}, count=10)]
    pages = render_results(report(manager, runs))
    for text in pages.values():
        assert "img" not in Page(text).tags
    assert [re.sub(r"-[0-9a-f]{8}\.html$", "", p) for p in list(pages)[1:]] == [
        "models/img-src-x-onerror-alert-1", "models/model", "models/con"
    ]


def test_an_ai_judge_is_named(tmp_path, monkeypatch):
    monkeypatch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    runs = [run(manager, tasks, f"run_{m}", m, {1}, count=10, metrics=("checklist_solved",)) for m in "ab"]
    page = words(render_results(report(manager, runs))["index.html"])
    assert "Scored by an AI judge: example/judge-1. This page doesn't show whether people checked it." in page


# --- the folder and the command ---------------------------------------------------------------


def test_building_again_replaces_only_our_own_pages(three, tmp_path):
    manager, runs = three
    folder = tmp_path / "site"
    folder.mkdir()
    (folder / "CNAME").write_text("results.example.com", encoding="utf-8")
    index = write_pages(render_results(report(manager, runs)), folder)
    (folder / "models" / "mine.html").write_text("my own page", encoding="utf-8")
    assert index == folder / "index.html" and MARKER in index.read_text(encoding="utf-8")
    write_pages(render_results(report(manager, runs[:2])), folder)
    left = sorted(re.sub(r"-[0-9a-f]{8}\.", ".", p.relative_to(folder).as_posix()) for p in folder.rglob("*") if p.is_file())
    assert left == ["CNAME", "index.html", "models/mine.html", "models/model-a.html", "models/model-b.html"]


def test_a_page_that_is_not_ours_is_never_replaced(three, tmp_path):
    pages = render_results(report(*three))
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "index.html").write_text("<h1>My site</h1>", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="wasn't made by this command"):
        write_pages(pages, folder)
    assert [p.name for p in folder.iterdir()] == ["index.html"]
    with pytest.raises(ConfigurationError, match="is a file"):
        write_pages(pages, folder / "index.html")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "models").write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="is a file"):
        write_pages(pages, tmp_path / "other")
    assert not (tmp_path / "other" / "index.html").exists()


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["--runs", "run_a1", "run_a1"], 2, "names the same run twice"),
        (["--runs", "run_a1", "run_zz"], 1, "'run_zz' does not exist"),
        (["--runs", "run_a1", "--metric", "f1"], 1, "No run was scored with f1"),
        (["--runs", "run_a1", "--alpha", "2"], 1, "alpha must be"),
    ],
)
def test_wrong_input_is_explained_and_writes_nothing(three, tmp_path, capsys, args, code, message):
    out = tmp_path / "site"
    assert main(["results-page", *args, "--experiments-dir", str(three[0].root), "--output", str(out)]) == code
    assert message in capsys.readouterr().err
    assert not out.exists()
