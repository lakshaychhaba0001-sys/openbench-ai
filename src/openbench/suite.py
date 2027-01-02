"""The suite file: one test, kept in a file and repeated the same way every time (v0.6.0).

A suite names the tasks, the models, how the answers are marked and the gap that matters.

* :func:`load_suite` reads and checks the file. It is JSON; YAML works with the ``config`` extra.
* :func:`open_suite` also reads what the file points to, and works out the test's **fingerprint**:
  a hash of everything that can change an answer or its mark.
* :func:`plan_suite` hands the test to :func:`openbench.pick.plan_pick`, which has the only cost
  estimate, and :func:`run_suite` runs it. :func:`stopped_suite` finds one that can be finished.
* :func:`suite_runs` finds the stored runs of a test again, and :func:`suite_report` compares the
  models of the last one. :func:`suite_check` asks whether a model is worse than the baseline.

The link between a run and its suite is the run's ``experiment_id``:
``suite:<name>:<fingerprint>:<when>``. All runs of one ``suite run`` share it. A run whose
fingerprint is another one was a different test, so it is listed and never compared.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.adapters.base import ROOM_TO_THINK
from openbench.exceptions import ConfigurationError, RunNotWholeError
from openbench.filewrite import write_text
from openbench.jsonread import TOO_DEEP, TOO_LARGE, read_json, read_limited
from openbench.judging import (
    CHECKLIST_METRICS,
    DEFAULT_JUDGE_PROVIDER,
    endpoint_for,
    help_without_judge,
    judge_metrics,
    key_variable_for,
    pace_with_the_models,
    sends_key_elsewhere,
    takes_key_variable,
    with_judge,
    with_judge_pace,
)
from openbench.lineage import record_content_hashes
from openbench.shell import command_line
from openbench.terminal import is_one_line

if TYPE_CHECKING:
    from openbench.adapters.base import BaseModelAdapter
    from openbench.cache import ResponseCache
    from openbench.dataset import Dataset
    from openbench.experiments import ExperimentManager, ExperimentRecord
    from openbench.paired import ComparisonArm
    from openbench.pick import PickPlan, PickResult
    from openbench.reuse import StartedRun, StoredAnswers

SUITE_VERSION = 1

_FIELDS = (
    "suite_version", "name", "tasks", "repetitions", "gap", "models", "metrics", "judge", "pricing_file",
    "max_cost", "baseline", "temperature", "max_tokens", "seed", "system_prompt_file",
)
_REQUIRED = ("suite_version", "name", "tasks", "gap", "models")
_MODEL_FIELDS = ("id", "provider", "model", "model_version", "endpoint", "api_key_env", "mock_error_rate")
_JUDGE_FIELDS = (
    "provider", "model", "model_version", "endpoint", "api_key_env", "pass_mark", "per_point", "cache_dir",
    "concurrency", "timeout_seconds", "max_requests_per_minute", "max_tokens", "prompt_cost_per_1k_tokens",
    "completion_cost_per_1k_tokens", "currency",
)
#: Judge options that change how long the marking takes, or what it costs, and no mark.
_JUDGE_FIELDS_WITHOUT_EFFECT = frozenset((
    "api_key_env", "cache_dir", "concurrency", "timeout_seconds", "max_requests_per_minute",
    "prompt_cost_per_1k_tokens", "completion_cost_per_1k_tokens", "currency",
))
_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPERIMENT_ID = re.compile(r"suite:(?P<name>[^:]+):(?P<fingerprint>[0-9a-f]{16}):(?P<batch>[0-9TZ]+-[0-9a-f]{4})")


class SuiteError(ConfigurationError):
    """A suite file, or something it points to, is wrong. Commands exit with code 2."""


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteModel:
    """One model of a suite. ``id`` is the user's own short name for it."""

    id: str
    provider: str
    model: str
    model_version: str = "1.0"
    endpoint: str | None = None
    api_key_env: str | None = None
    #: Only for the mock provider: the share of answers it gets wrong, to try out a suite.
    mock_error_rate: float | None = None

    @property
    def label(self) -> str:
        return self.id if self.id == self.model else f"{self.id} ({self.model})"


@dataclass(frozen=True)
class Suite:
    """The checked content of a suite file. Paths are already read from the file's folder."""

    path: Path
    name: str
    tasks: str
    gap: float
    models: tuple[SuiteModel, ...]
    repetitions: int = 1
    metrics: tuple[str, ...] | None = None
    judge: Mapping[str, Any] = field(default_factory=dict)
    pricing_file: Path | None = None
    max_cost: float | None = None
    baseline: str | None = None
    temperature: float = 0.0
    max_tokens: int = ROOM_TO_THINK
    seed: int | None = None
    system_prompt_file: Path | None = None
    #: A path in it leads out of its folder, and that was allowed.
    outside: bool = False


def load_suite(path: str | Path, *, allow_outside: bool = False) -> Suite:
    """Read and check a suite file. Raises :class:`SuiteError` with the file and the field.

    A path in the file may only lead out of its folder with ``allow_outside``.
    """
    target = Path(path)
    try:
        data = read_limited(target)
        if data is None:
            raise SuiteError(f"{target} {TOO_LARGE}, too much for a test file")
        # As a file opened for text does, so that a file from Windows reads the same.
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except FileNotFoundError:
        raise SuiteError(f"test file not found: {target}") from None
    except UnicodeDecodeError:
        raise SuiteError(f"{target} is not valid UTF-8") from None
    except OSError as exc:
        raise SuiteError(f"cannot read the test file {target}: {exc.strerror or exc}") from exc
    if target.suffix.lower() in (".yaml", ".yml"):
        return parse_suite(_read_yaml(text, target), target, allow_outside=allow_outside)
    try:
        return parse_suite(read_json(text, _no_duplicates), target, allow_outside=allow_outside)
    except json.JSONDecodeError as exc:
        raise SuiteError(f"{target} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})") from None
    except _DuplicateFieldError as exc:
        raise SuiteError(f"{target}: the field '{exc}' is there twice") from None


class _DuplicateFieldError(Exception):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateFieldError(key)
        result[key] = value
    return result


def _read_yaml(text: str, target: Path) -> Any:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        raise SuiteError(
            f'reading {target} needs the optional YAML support: pip install "openbench-ai[config]". '
            "A test file in JSON needs nothing extra."
        ) from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SuiteError(f"{target} is not valid YAML: {' '.join(str(exc).split())}") from None
    except RecursionError:
        raise SuiteError(f"{target} is not valid YAML: {TOO_DEEP}") from None
    except ValueError as exc:  # a date that doesn't exist, or a number with thousands of digits
        raise SuiteError(f"{target} has a value that can't be read: {exc}") from None


def parse_suite(data: Any, path: str | Path, *, allow_outside: bool = False) -> Suite:
    """Check the content of a suite file. ``path`` is where it is, or will be, stored."""
    path = Path(path)
    paths = _Paths(path.parent, allow_outside)
    read = _Fields(data, str(path), _FIELDS, _REQUIRED)
    version = data["suite_version"]
    if isinstance(version, bool) or version != SUITE_VERSION:
        read.fail("suite_version", f"must be {SUITE_VERSION}, the only version there is")
    name = read.text("name")
    if len(name) > 100 or not name.isprintable():
        read.fail("name", "must be one line of at most 100 characters")
    if not isinstance(data["models"], list) or len(data["models"]) < 2:
        read.fail("models", "must be a list of at least two models")
    models = tuple(_parse_model(m, f"{path}, model {i}") for i, m in enumerate(data["models"], 1))
    _check_models(models, read)
    baseline = read.optional_text("baseline")
    if baseline is not None and baseline not in {m.id for m in models}:
        read.fail("baseline", f"must be the id of a model in this file ({', '.join(m.id for m in models)})")
    tasks = read.text("tasks")
    prompt_file = read.optional_text("system_prompt_file")
    pricing_file = read.optional_text("pricing_file")
    return Suite(
        path=path,
        name=name,
        tasks=tasks if tasks.startswith("plugin:") else str(paths.read(read, "tasks", tasks)),
        gap=read.number("gap", above=0.0, below=1.0, hint=", for example 0.1 for 10 percentage points"),
        models=models,
        repetitions=read.whole("repetitions", 1, at_least=1),
        metrics=_parse_metrics(data.get("metrics"), read),
        judge=_parse_judge(data.get("judge"), path, paths),
        pricing_file=paths.read(read, "pricing_file", pricing_file) if pricing_file else None,
        max_cost=None if data.get("max_cost") is None else read.number("max_cost", at_least=0.0),
        baseline=baseline,
        temperature=0.0 if data.get("temperature") is None else read.number("temperature", at_least=0.0),
        max_tokens=read.whole("max_tokens", ROOM_TO_THINK, at_least=1),
        seed=None if data.get("seed") is None else read.whole("seed", 0),
        system_prompt_file=paths.read(read, "system_prompt_file", prompt_file) if prompt_file else None,
        outside=paths.outside,
    )


class _Fields:
    """Reads the fields of one JSON object. Every message names the place and the field."""

    def __init__(self, data: Any, place: str, allowed: Sequence[str], required: Sequence[str]) -> None:
        self.data, self.place = data, place
        if not isinstance(data, dict):
            raise SuiteError(f"{place}: expected an object with the fields {', '.join(required)}")
        unknown = [str(key) for key in data if key not in allowed]
        if unknown:
            hint = " A key never goes in the file: name its environment variable in api_key_env." if any(
                "key" in key.lower() or "token" in key.lower() for key in unknown
            ) else ""
            raise SuiteError(
                f"{place}: unknown field{'s' if len(unknown) > 1 else ''} {', '.join(sorted(unknown))}.{hint} "
                f"Allowed: {', '.join(allowed)}"
            )
        missing = [key for key in required if data.get(key) is None]
        if missing:
            raise SuiteError(f"{place}: missing {' and '.join(missing)}.{_WHY.get(missing[0], '')}")

    def fail(self, key: str, problem: str) -> None:
        raise SuiteError(f"{self.place}: {key} {problem}")

    def text(self, key: str) -> str:
        value = self.data[key]
        if not isinstance(value, str) or not value.strip():
            self.fail(key, "must be text, and not empty")
        if not is_one_line(value.strip()):
            self.fail(key, "must be one line, without control characters")
        return str(value).strip()

    def optional_text(self, key: str) -> str | None:
        return None if self.data.get(key) is None else self.text(key)

    def variable(self, key: str) -> str | None:
        value = self.optional_text(key)
        if value is not None and not _VARIABLE.fullmatch(value):
            # The value isn't shown: it may be the key itself.
            self.fail(key, "must be the name of an environment variable, such as MY_API_KEY. The key itself never goes in the file")
        return value

    def whole(self, key: str, default: int, *, at_least: int | None = None) -> int:
        value = self.data.get(key)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int) or (at_least is not None and value < at_least):
            self.fail(key, "must be a whole number" + (f", {at_least} or more" if at_least is not None else ""))
        return int(value)

    def number(
        self, key: str, *, above: float | None = None, below: float | None = None, at_least: float | None = None,
        hint: str = "",
    ) -> float:
        value = self.data[key]
        good = isinstance(value, (int, float)) and not isinstance(value, bool) and _is_finite(value)
        good = good and (above is None or value > above) and (below is None or value < below)
        good = good and (at_least is None or value >= at_least)
        if not good:
            limits = f"{at_least:g} or more" if at_least is not None else f"above {above:g} and below {below:g}"
            self.fail(key, f"must be a number, {limits}{hint}")
        return float(value)


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # a whole number with hundreds of digits
        return False


_WHY = {
    "gap": " It is the smallest difference in solved tasks that would matter to you: 0.1 means 10 percentage points, such as "
           "70% against 80% solved. There is no default, and it should be chosen before you see results.",
}


def _parse_model(data: Any, place: str) -> SuiteModel:
    read = _Fields(data, place, _MODEL_FIELDS, ("id", "provider", "model"))
    model_id = read.text("id")
    if not _ID.fullmatch(model_id):
        read.fail("id", "must be 1 to 64 letters, digits, dots, dashes or underscores")
    given = read.text("provider")
    provider = _provider_name(given, place)
    error_rate = None
    if data.get("mock_error_rate") is not None:
        if provider != "mock":
            read.fail("mock_error_rate", "is only for the provider mock, which is not a real model")
        error_rate = read.number("mock_error_rate", at_least=0.0)
        if error_rate > 1:
            read.fail("mock_error_rate", "must be a number from 0 to 1")
    return SuiteModel(
        id=model_id, provider=provider, model=read.text("model"), mock_error_rate=error_rate,
        model_version=read.optional_text("model_version") or "1.0",
        endpoint=endpoint_for(given, read.optional_text("endpoint")),
        api_key_env=read.variable("api_key_env"),
    )


def _provider_name(name: str, place: str) -> str:
    """The provider's own name, as stored in a run, also when the file uses an alias."""
    from openbench.adapters import PROVIDER_REGISTRY
    from openbench.adapters.base import format_registered_providers
    from openbench.plugins import load_plugins

    key = name.lower()
    if key not in PROVIDER_REGISTRY:
        load_plugins("providers")
    if key not in PROVIDER_REGISTRY:
        raise SuiteError(f"{place}: unknown provider '{name}'. There are: {format_registered_providers()}")
    return str(PROVIDER_REGISTRY[key].provider_name)


def _check_models(models: Sequence[SuiteModel], read: _Fields) -> None:
    ids = [m.id for m in models]
    for model_id in ids:
        if ids.count(model_id) > 1:
            read.fail("models", f"has the id '{model_id}' twice")
    seen: dict[tuple[str, str, str], str] = {}
    for m in models:
        first = seen.setdefault(_identity(m), m.id)
        if first != m.id:
            read.fail("models", f"names the same model twice, as '{first}' and '{m.id}'. If they do differ, for "
                                "example because they run on two servers, give each its own model_version")


def _identity(model: SuiteModel) -> tuple[str, str, str]:
    return model.provider, model.model, model.model_version


def _parse_metrics(value: Any, read: _Fields) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(m, str) and m.strip() for m in value):
        read.fail("metrics", "must be a list of metric names, such as [\"accuracy\"]")
    names = tuple(m.strip().lower() for m in value)
    if len(set(names)) != len(names):
        read.fail("metrics", "names a metric twice")
    return names


class _Paths:
    """Reads the paths in a suite file. One that leads out of the file's folder has to be allowed.

    Whoever wrote the file chose its paths, and what they lead to is sent to the models or written to.
    Links are followed first, so that a link can't hide where a path ends.
    """

    def __init__(self, folder: Path, allow_outside: bool) -> None:
        self.folder = folder
        self.allowed = allow_outside
        self.outside = False

    def read(self, read: _Fields, key: str, value: str | Path) -> Path:
        """The path as the suite uses it: with its real place if it leads outside, so that the plan names that."""
        given = self.folder / value
        # Not even looked up when it isn't allowed: on Windows, this can be another computer.
        if isinstance(value, str) and value.replace("\\", "/").startswith("//") and not self.allowed:
            self._refuse(read, key, value)
        try:
            real, home = given.resolve(), self.folder.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            read.fail(key, f"can't be followed: {exc}")
        if real.is_relative_to(home):
            return given
        if not self.allowed:
            self._refuse(read, key, str(real))
        self.outside = True
        return real

    def _refuse(self, read: _Fields, key: str, place: str) -> None:
        read.fail(
            key, f"leads out of the test file's folder, to {place}. What a test needs belongs next to its file. If "
                 "you know that place and want it used, add --allow-outside"
        )


def _parse_judge(value: Any, path: Path, paths: _Paths) -> dict[str, Any]:
    if value is None:
        return {}
    read = _Fields(value, f"{path}, judge", _JUDGE_FIELDS, ("model",))
    judge = {key: option for key, option in value.items() if option is not None}
    for key, option in judge.items():
        if isinstance(option, str):
            judge[key] = read.text(key)
    judge["model"] = read.text("model")
    given = read.optional_text("provider") or DEFAULT_JUDGE_PROVIDER
    judge["provider"] = _provider_name(given, read.place)
    if "endpoint" in judge:
        read.text("endpoint")
    endpoint = endpoint_for(given, judge.get("endpoint"))
    if endpoint:
        judge["endpoint"] = endpoint
    if "api_key_env" in judge:
        judge["api_key_env"] = read.variable("api_key_env")
    if "cache_dir" in judge:
        folder = paths.read(read, "cache_dir", read.text("cache_dir"))
        judge["cache_dir"] = str(folder)
        for name in ("cache_entries.jsonl", "cache_entries.lock"):  # written to, so a link there counts too
            paths.read(read, "cache_dir", folder.absolute() / name)
    return judge


# ---------------------------------------------------------------------------
# The test: the file and what it points to
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteTest:
    """A suite with its tasks and prompt as they are now. Made by :func:`open_suite`."""

    suite: Suite
    dataset: Dataset
    #: The metric that says solved or not solved, and all metrics to compute.
    metric: str
    metrics: tuple[str, ...]
    system_prompt: str | None
    #: Content hash of every task, by task ID.
    task_hashes: Mapping[str, str]
    fingerprint: str

    @property
    def models(self) -> tuple[SuiteModel, ...]:
        return self.suite.models


def open_suite(suite: Suite | str | Path, *, allow_outside: bool = False) -> SuiteTest:
    """Read the tasks and the system prompt of a suite and work out its fingerprint.

    ``allow_outside`` is for a file whose paths may lead out of its folder: see :func:`load_suite`.

    The fingerprint covers the content of the tasks, the models with their version and endpoint, the
    metrics, the judge, the repetitions, the generation settings and the system prompt. It leaves out
    what changes no answer and no mark: the suite's name, the models' IDs and their order, the gap,
    the baseline, prices, the cost limit, names of key variables and the layout of the file.
    """
    from openbench.dataset import DatasetLoader
    from openbench.pick import choose_metric
    from openbench.verdict import _is_solved_or_not

    if not isinstance(suite, Suite):
        suite = load_suite(suite, allow_outside=allow_outside)
    # Checked here, because the loader would go on to look for a built-in dataset of that name.
    if not suite.tasks.startswith("plugin:") and not Path(suite.tasks).exists():
        raise SuiteError(
            f"{suite.path}: tasks not found at {suite.tasks}. Paths are read from the test file's folder."
        )
    if not suite.outside and not allow_outside and Path(suite.tasks).is_dir():
        home = Path(suite.tasks).resolve()
        for part in sorted(home.rglob("*.jsonl")):
            if not part.resolve().is_relative_to(home):
                raise SuiteError(
                    f"{suite.path}: {part.name} in the tasks' folder is a link to a place outside it. Put a copy of the "
                    "file there. If you know that place and want it used, add --allow-outside"
                )
    dataset = DatasetLoader.load(suite.tasks)
    if suite.metrics is None:
        metric, metrics = choose_metric(dataset)
    else:
        metrics = list(suite.metrics)
        metric = next((name for name in metrics if _is_solved_or_not(name)), metrics[0])
    marked = judge_metrics(metrics)
    if marked and not suite.judge:
        raise SuiteError(f'{suite.path}: the metric {marked[0]} needs a judge model. Add "judge": {{"provider": "...", '
                         '"model": "..."}.')
    if suite.judge and not marked:
        raise SuiteError(f"{suite.path}: there is a judge, but none of the metrics uses one ({', '.join(metrics)}).")
    system_prompt = _read_prompt(suite.system_prompt_file)
    task_hashes = record_content_hashes(dataset.records)
    content = {
        "tasks": task_hashes,
        "models": sorted(
            [
                *_identity(m), (m.endpoint or "").rstrip("/"),
                *([str(m.mock_error_rate)] if m.mock_error_rate is not None else []),
            ]
            for m in suite.models
        ),
        "metrics": [metric, *sorted(set(metrics) - {metric})],
        "judge": {k: v for k, v in suite.judge.items() if k not in _JUDGE_FIELDS_WITHOUT_EFFECT},
        "repetitions": suite.repetitions,
        "temperature": suite.temperature,
        "max_tokens": suite.max_tokens,
        "seed": suite.seed,
        "system_prompt": system_prompt,
    }
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=True)
    return SuiteTest(
        suite=suite, dataset=dataset, metric=metric, metrics=tuple(metrics), system_prompt=system_prompt,
        task_hashes=task_hashes, fingerprint=hashlib.sha256(canonical.encode("ascii")).hexdigest()[:16],
    )


def _read_prompt(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise SuiteError(f"cannot read the system prompt file {path}: {exc}") from None
    text = text.removesuffix("\n")
    if not text.strip():
        raise SuiteError(f"the system prompt file {path} is empty")
    return text


def suite_slug(name: str) -> str:
    """The suite's name as it stands in an ``experiment_id``, with a short hash if letters were lost."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")[:40]
    if re.sub(r"[\s-]+", "-", name).strip("-") == slug:
        return slug
    return f"{slug}-{hashlib.sha256(name.encode('utf-8')).hexdigest()[:8]}".lstrip("-")


def new_experiment_id(test: SuiteTest) -> str:
    """The ID that all runs of one ``suite run`` share. Later ones sort after earlier ones."""
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"suite:{suite_slug(test.suite.name)}:{test.fingerprint}:{now}-{uuid.uuid4().hex[:4]}"


#: Folder in the experiments root with one small file for every ``suite run``.
_STARTS = "suite_starts"


#: States of a ``suite run``. ``open`` is one that didn't say how it ended: it is still going, or the
#: computer went off. ``stopped`` is only written by the command itself, when it ends a run early.
OPEN, STOPPED, FINISHED = "open", "stopped", "finished"
_MAYBE_RUNNING = "it may still be running in another window, or the computer went off"


class SuiteStillOpenError(ConfigurationError):
    """The last ``suite run`` didn't say how it ended, so it may still be going."""


@dataclass(frozen=True)
class SuiteStart:
    """What is noted about a ``suite run`` from before its first request.

    If it stops before any answer is stored, this note is all that is left of it. Without it, the run
    before would look like the last one, and nobody would know that this one can be finished.
    """

    experiment_id: str
    #: ``open``, ``stopped`` or ``finished``. Finished means that every model was asked everything;
    #: requests that failed don't change that.
    state: str = OPEN
    #: What it cost so far, by its own count, and the part of it that no provider reported.
    spent: float = 0.0
    assumed: float = 0.0
    currency: str | None = None
    budget_id: str | None = None

    @property
    def batch(self) -> str:
        return self.experiment_id.rpartition(":")[2]

    def store(self, manager: ExperimentManager) -> None:
        path = manager.root / _STARTS / f"{self.batch}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_text(path, json.dumps({"schema_version": "0.6.0", **asdict(self)}, indent=2) + "\n")
        except OSError as exc:
            raise ConfigurationError(f"cannot write to {path.parent}: {exc}") from None


def _starts(test: SuiteTest, manager: ExperimentManager) -> dict[str, SuiteStart]:
    """Every noted start of this test, by the last part of its ID (time and number)."""
    found = {}
    for path in (manager.root / _STARTS).glob("*.json"):
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            start = SuiteStart(
                str(stored["experiment_id"]), str(stored.get("state", FINISHED)),
                float(stored.get("spent") or 0.0), float(stored.get("assumed") or 0.0), stored.get("currency"),
                stored.get("budget_id"),
            )
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        link = _EXPERIMENT_ID.fullmatch(start.experiment_id)
        if link and (link["name"], link["fingerprint"]) == (suite_slug(test.suite.name), test.fingerprint):
            found[start.batch] = start
    return found


@dataclass(frozen=True)
class StoppedSuite:
    """A ``suite run`` that was stopped, with the answers that it has. Made by :func:`stopped_suite`."""

    start: SuiteStart
    started_at: datetime
    #: For each model of the suite: its complete run, the run to finish, or ``None``.
    models: tuple[StoredAnswers | StartedRun | None, ...]

    @property
    def answers(self) -> int:
        return sum(model.answers for model in self.models if model is not None)


def stopped_suite(test: SuiteTest, manager: ExperimentManager, *, go_on: bool = False) -> StoppedSuite | None:
    """The last ``suite run`` of this test, if it was stopped and has answers that can be kept.

    ``None`` when it ran to its end, also if some requests failed: then the next ``suite run`` asks
    every model again, because only new answers can show that a model has changed.

    Raises :class:`SuiteStillOpenError` when the last run didn't say how it ended, because it may still
    be going, and the same answers would be paid for twice. ``go_on`` says that it isn't. Then such a
    run is finished like one that was stopped, and it is an error if there is none to finish.
    """
    try:
        return _stopped_suite(test, manager, go_on=go_on)
    except RunNotWholeError as exc:  # v0.6.1
        raise SuiteError(f"{exc}. This test can't go on with it. To ask every model everything again, use --restart.") from exc


def _stopped_suite(test: SuiteTest, manager: ExperimentManager, *, go_on: bool) -> StoppedSuite | None:
    from openbench.experiments import _is_finished
    from openbench.reuse import StartedRun, StoredAnswers, describe_stored

    starts = _starts(test, manager)
    start = starts[max(starts)] if starts else None
    if start is None or start.state not in (OPEN, STOPPED):
        if go_on:
            raise ConfigurationError(f"No run of the test '{test.suite.name}' is waiting to be finished.")
        return None
    records = [r for r in manager.list_runs() if r.lineage.get("experiment_id") == start.experiment_id]
    models: list[StoredAnswers | StartedRun | None] = []
    for model in test.models:
        runs = sorted(_runs_of(model, records), key=lambda r: r.repetition_index)
        if not runs or any(r.lineage.get("record_content_sha256") != test.task_hashes for r in runs):
            models.append(None)
            continue
        identifier = runs[0].repeat_group_id or runs[0].run_id
        if len(runs) == test.suite.repetitions and all(map(_is_finished, runs)):
            models.append(describe_stored(manager, identifier, runs, metric=test.metric))
        else:
            by_repetition = {r.repetition_index: _answered(manager, r) for r in runs}
            models.append(StartedRun(
                identifier, tuple(by_repetition.get(i, frozenset()) for i in range(test.suite.repetitions))
            ))
    stopped = StoppedSuite(start, _started_at(start.batch), tuple(models))
    if all(isinstance(model, StoredAnswers) for model in models):
        return None  # it was finished with `runs resume`
    if start.state == OPEN and not go_on:
        raise SuiteStillOpenError(
            f"The last run of this test, of {stopped.started_at:%Y-%m-%d %H:%M} UTC, didn't say how it ended: "
            f"{_MAYBE_RUNNING}."
        )
    if not stopped.answers:
        return None
    try:  # before a request, because the runs couldn't be compared afterwards
        manager._check_judge_instructions(records, test.suite.judge.get("api_key_env"))
    except ConfigurationError as exc:
        raise SuiteError(f"{str(exc).removesuffix('Start a new run instead.')}To ask every model everything again, use --restart.") from exc
    return stopped


def _answered(manager: ExperimentManager, record: ExperimentRecord) -> frozenset[str]:
    from openbench.experiments import _stored_answers

    try:
        results = manager.load_evaluation(record.run_id).individual_results
    except RunNotWholeError:  # a full disk: the answers may be there without their scores
        return frozenset(_stored_answers(record))
    return frozenset(item.id for item in results if item.status == "evaluated")


def _runs_of(model: SuiteModel, records: Iterable[ExperimentRecord]) -> list[ExperimentRecord]:
    return [r for r in records if (r.model_provider, r.model_name, r.model_version) == _identity(model)]


def _started_at(batch: str) -> datetime:
    return datetime.strptime(batch.partition("-")[0], "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Plan and run
# ---------------------------------------------------------------------------


def plan_suite(
    test: SuiteTest,
    *,
    concurrency: int = 1,
    timeout_seconds: float = 30.0,
    max_requests_per_minute: float | None = None,
    use_cache: bool = False,
    stopped: StoppedSuite | None = None,
) -> PickPlan:
    """Return the checked plan of a suite, with its cost. Nothing is sent or written.

    The models are asked again on every run unless ``use_cache`` is set: a stored answer can't show
    that a model has changed. With ``stopped``, only what that run doesn't have yet is asked for.
    """
    from openbench.evaluator import EvaluationConfig, Evaluator
    from openbench.execution import ExecutionConfig
    from openbench.performance import load_pricing_file
    from openbench.pick import PickModel, plan_pick

    suite = test.suite
    options: dict[str, dict[str, Any]] = {}
    for name in judge_metrics(test.metrics):
        options[name] = dict(suite.judge)
        if name not in CHECKLIST_METRICS:
            for key in ("pass_mark", "per_point"):
                options[name].pop(key, None)
    evaluation = with_judge(
        EvaluationConfig(metric_names=list(test.metrics), metric_options=options), pricing_file=suite.pricing_file
    )
    try:
        evaluation = with_judge_pace(evaluation, pace_with_the_models(timeout_seconds), keep_own=True)
        Evaluator(config=evaluation)
    except (TypeError, ValueError) as exc:  # a judge option of the wrong type, such as "ten"
        raise SuiteError(f"{suite.path}, judge: {exc}") from exc
    plan = plan_pick(
        test.dataset,
        [
            PickModel(
                make_provider(test, model, timeout_seconds=timeout_seconds),
                load_pricing_file(suite.pricing_file, model.model) if suite.pricing_file else None,
            )
            for model in suite.models
        ],
        evaluation,
        metric=test.metric,
        gap=suite.gap,
        repetitions=suite.repetitions,
        execution=ExecutionConfig(
            timeout_seconds=timeout_seconds, concurrency=concurrency, use_cache=use_cache,
            max_requests_per_minute=max_requests_per_minute,
        ),
        generation_base_seed=suite.seed,
        max_cost=suite.max_cost,
        earlier=stopped.models if stopped else (),
    )
    asked = [step.model.provider for step in plan.models if step.requests]
    prompt = suite.system_prompt_file
    return replace(
        plan, fresh_option="--restart", keys_to_confirm=tuple(_keys_to_confirm(suite, plan)),
        prompt_files=((str(prompt), len(test.system_prompt)),) if prompt and test.system_prompt and asked else (),
    )


def _keys_to_confirm(suite: Suite, plan: PickPlan) -> list[str]:
    """Who gets a key at an address that isn't the provider's own, because the file names both."""
    named = [
        (step.model.label, model.provider, model.endpoint, model.api_key_env)
        for step, model in zip(plan.models, suite.models, strict=True) if step.requests
    ]
    if plan.judge_calls:
        judge = suite.judge
        named.append((
            f"{judge['provider']}/{judge['model']} (judge)", judge["provider"], judge.get("endpoint"),
            judge.get("api_key_env"),
        ))
    return [
        f"{who} gets the key in {variable}, at {endpoint}"
        for who, provider, endpoint, variable in named if sends_key_elsewhere(provider, endpoint, variable)
    ]


def make_provider(test: SuiteTest, model: SuiteModel, *, timeout_seconds: float = 30.0) -> BaseModelAdapter:
    """Make the provider of one model with the suite's settings. Sends nothing.

    A setting that the provider would ignore is refused, because the models would then not take
    the same test.
    """
    from openbench.adapters.base import GenerationConfig
    from openbench.adapters.mock import MockModelProvider
    from openbench.cli import _instantiate_provider_from_args_or_profile

    settings: dict[str, Any] = {"api_key_env": model.api_key_env, "system_prompt": test.system_prompt}
    settings = {key: value for key, value in settings.items() if value is not None}
    if takes_key_variable(model.provider):
        # Also when it is None: without it, the adapter would send its usual key anywhere.
        settings["api_key_env"] = key_variable_for(model.provider, model.endpoint, model.api_key_env)
    provider: BaseModelAdapter = _instantiate_provider_from_args_or_profile(
        provider_name=model.provider, model_name=model.model, model_version=model.model_version,
        endpoint=model.endpoint,
        gen_cfg=GenerationConfig(
            temperature=test.suite.temperature, max_tokens=test.suite.max_tokens, seed=test.suite.seed
        ),
        timeout_seconds=timeout_seconds,
        extra_prov_cfg=settings,
    )
    provider.endpoint_option = "the endpoint in the test file"  # what a message tells people to look at
    if model.mock_error_rate is not None and isinstance(provider, MockModelProvider):
        provider = MockModelProvider(
            model.model, model.model_version, simulated_latency_ms=provider.simulated_latency_ms,
            generation_config=provider.generation_config, timeout_seconds=timeout_seconds,
            stochastic_error_rate=model.mock_error_rate,
        )
    for given, attribute, what in (
        (model.endpoint, "endpoint", "endpoint"),
        (model.api_key_env, "_api_key_env", "api_key_env"),
        (test.system_prompt, "system_prompt", "system_prompt_file"),
    ):
        if given is not None and getattr(provider, attribute, None) is None:
            raise SuiteError(f"{test.suite.path}, model {model.id}: the provider {model.provider} has no use for {what}")
    return provider


def run_suite(
    test: SuiteTest,
    plan: PickPlan,
    manager: ExperimentManager,
    *,
    cache: ResponseCache | None = None,
    on_progress: Callable[[str], None] | None = None,
    stopped: StoppedSuite | None = None,
) -> PickResult:
    """Run the plan with :func:`openbench.pick.run_pick`, and link the runs to the suite.

    ``stopped`` is the run to finish, the same as for :func:`plan_suite`. Without it, a new one starts.

    Raises :class:`ConfigurationError` before the first request when the plan can't start. For the
    comparison with the suite's own names, see :func:`suite_report`.
    """
    from openbench.pick import run_pick, spend_guard_for

    blockers = plan.blockers()
    if blockers:  # nothing began, so nothing is noted
        raise ConfigurationError(" ".join(blockers))
    start = stopped.start if stopped else SuiteStart(new_experiment_id(test))
    known = bool(plan.currencies) and start.currency == plan.currencies[0]
    guard = spend_guard_for(
        plan, spent=start.spent if known else 0.0, assumed=start.assumed if known else 0.0,
        budget_id=start.budget_id if known else None,
    )

    def note(state: str = OPEN) -> None:
        nonlocal start
        if guard is not None:
            start = replace(
                start, spent=guard.spent, assumed=guard.assumed, currency=guard.currency, budget_id=guard.budget_id
            )
        start = replace(start, state=state)
        start.store(manager)

    def tell(message: str) -> None:
        note()  # after each model, so that a crash doesn't lose the count
        if on_progress is not None:
            on_progress(message)

    note()
    try:
        result = run_pick(
            plan, manager, cache=cache, experiment_id=start.experiment_id, on_progress=tell, spend_guard=guard
        )
    except BaseException:  # also Ctrl+C: this run is over, and the next one may go on with it
        note(STOPPED)
        raise
    note(STOPPED if result.stopped else FINISHED)
    return result


# ---------------------------------------------------------------------------
# Find the runs again
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteRuns:
    """The stored runs of a suite: those of the last ``suite run``, and those left out."""

    #: The ``experiment_id`` that the runs of the last ``suite run`` share.
    experiment_id: str
    #: When that ``suite run`` started, in UTC.
    started_at: datetime
    #: Run ID (``run_...``) or repeat group ID (``grp_...``) by the model's ID in the suite.
    #: Models without a single answer aren't in it.
    arms: Mapping[str, str]
    #: Models of the suite that can't be compared, by ID, with the reason.
    missing: Mapping[str, str]
    #: Models with fewer finished repetitions than the suite asks for, by ID.
    short: Mapping[str, int]
    #: ``(run ID, reason)`` of runs that carry this suite's name but not this test.
    not_matching: tuple[tuple[str, str], ...]
    #: ``experiment_id`` of earlier runs of the same test, oldest first.
    earlier: tuple[str, ...]
    #: The last ``suite run`` was stopped before every model was asked everything.
    stopped: bool = False
    #: It didn't say how it ended: it is still going, or the computer went off.
    still_open: bool = False


#: Code of the warning in a report that the same test was run before.
RUN_BEFORE = "run_before"
_CHANGED = "the test file or its tasks have changed since"
_OTHER_TASKS = "the tasks had changed when they were finished"
#: How many runs that don't match are named in a warning. The JSON report names all.
_SHOWN_RUNS = 5


def suite_runs(test: SuiteTest, manager: ExperimentManager) -> SuiteRuns:
    """Find the runs of the last ``suite run`` that match the suite as it is now.

    Runs with the suite's name and another fingerprint are listed in ``not_matching``. So is a run
    that was resumed after its tasks had changed. If the last ``suite run`` stopped before it stored
    an answer, no model has a run: an earlier one never takes its place. Raises
    :class:`ConfigurationError` when no run matches.
    """
    slug = suite_slug(test.suite.name)
    batches: dict[str, list[ExperimentRecord]] = {}
    not_matching: list[tuple[str, str]] = []
    for record in manager.list_runs():
        link = _EXPERIMENT_ID.fullmatch(str(record.lineage.get("experiment_id") or ""))
        if link is None or link["name"] != slug:
            continue
        if link["fingerprint"] != test.fingerprint:
            not_matching.append((record.run_id, _CHANGED))
        else:
            batches.setdefault(link["batch"], []).append(record)
    starts = _starts(test, manager)
    if not batches and not starts:
        raise ConfigurationError(
            f"No stored run in {manager.root} matches the test '{test.suite.name}' as it is now."
            + (f" {_runs(len(not_matching))} left out: {_CHANGED}." if not_matching else "")
            + f" Run it with: {_run_command(test)}"
        )
    last = max({**batches, **starts})
    stored = batches.get(last, [])
    arms: dict[str, str] = {}
    missing: dict[str, str] = {}
    short: dict[str, int] = {}
    for model in test.models:
        runs = _runs_of(model, stored)
        # A repeat group is read as a whole, so one such run rules out all of it.
        if any(record.lineage.get("record_content_sha256") != test.task_hashes for record in runs):
            not_matching += [(record.run_id, _OTHER_TASKS) for record in runs]
            runs = []
        if not runs:
            missing[model.id] = (
                "it has no matching run" if stored
                else "the last run hasn't stored any answers yet" if last in starts and starts[last].state == OPEN
                else "the last run stopped before it stored any answers"
            )
        elif not any(record.completed_items for record in runs):
            missing[model.id] = "every request failed"
        else:
            arms[model.id] = runs[0].repeat_group_id or runs[0].run_id
            if len(runs) < test.suite.repetitions:
                short[model.id] = len(runs)
    return SuiteRuns(
        experiment_id=str(stored[0].lineage["experiment_id"]) if stored else starts[last].experiment_id,
        started_at=_started_at(last),
        arms=arms, missing=missing, short=short, not_matching=tuple(sorted(not_matching)),
        earlier=tuple(str(batches[b][0].lineage["experiment_id"]) for b in sorted(batches) if b != last),
        stopped=last in starts and starts[last].state == STOPPED,
        still_open=last in starts and starts[last].state == OPEN,
    )


def outside_option(suite: Suite) -> list[str]:
    """What a command on this suite needs so that it takes the file's paths."""
    return ["--allow-outside"] if suite.outside else []


def _run_command(test: SuiteTest) -> str:
    return command_line(["openbench", "suite", "run", str(test.suite.path), *outside_option(test.suite)])


def _runs(number: int) -> str:
    return f"{number} stored run{'s were' if number != 1 else ' was'}"


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def suite_arms(test: SuiteTest, manager: ExperimentManager, runs: SuiteRuns) -> dict[str, ComparisonArm]:
    """Load the runs of ``runs.arms``, by model ID. Each carries the model's name in the suite."""
    from openbench.paired import ComparisonArm

    labels = {model.id: model.label for model in test.models}
    return {
        model_id: replace(ComparisonArm.from_experiments(manager, arm_id), label=labels[model_id])
        for model_id, arm_id in runs.arms.items()
    }


def suite_report(
    test: SuiteTest,
    manager: ExperimentManager,
    *,
    alpha: float = 0.05,
    resamples: int = 10_000,
    analysis_seed: int = 0,
) -> dict[str, Any]:
    """Compare the models of the last ``suite run`` with the gap of the suite.

    The result is that of :func:`openbench.report_verdict.verdict_report`, for
    :func:`~openbench.report_verdict.render_verdict`, with a ``suite`` block that says which runs were
    used and which were left out. What was left out is also in ``warnings``, so every format shows it.
    """
    from openbench.report_verdict import verdict_report

    runs = suite_runs(test, manager)
    if len(runs.arms) < 2:
        raise ConfigurationError(
            f"The last run of the test '{test.suite.name}' has answers from {len(runs.arms)} of "
            f"{len(test.models)} models, and a comparison needs two. "
            + " ".join(f"{model_id}: {why}." for model_id, why in runs.missing.items())
            + f" Run it again with: {_run_command(test)}"
        )
    payload = verdict_report(
        list(suite_arms(test, manager, runs).values()), manager, gap=test.suite.gap, metric=test.metric, alpha=alpha,
        resamples=resamples, analysis_seed=analysis_seed,
    )
    payload["warnings"] += _suite_warnings(test, runs)
    if runs.earlier:
        payload["warnings"].append({"code": RUN_BEFORE, "message": _run_before(len(runs.earlier))})
    payload["suite"] = {
        "name": test.suite.name,
        "file": test.suite.path.name,
        "fingerprint": test.fingerprint,
        "experiment_id": runs.experiment_id,
        "started_at": runs.started_at.isoformat(timespec="seconds"),
        "baseline": test.suite.baseline,
        "models": [
            {"id": m.id, "provider": m.provider, "model": m.model, "model_version": m.model_version,
             "arm_id": runs.arms.get(m.id), "missing_because": runs.missing.get(m.id)}
            for m in test.models
        ],
        "earlier_runs": list(runs.earlier),
        "not_matching": [{"run_id": run_id, "reason": why} for run_id, why in runs.not_matching],
    }
    return payload


def _run_before(times: int) -> str:
    """Every new run gives luck another chance, so a report says that there were others."""
    how_often = "once" if times == 1 else f"{times:,} times"
    return f"This test was run {how_often} before. This report is about the last run only."


def _suite_warnings(test: SuiteTest, runs: SuiteRuns) -> list[dict[str, str]]:
    found = [
        ("model_not_compared", f"The model {model_id} of this test isn't compared, because {why}.")
        for model_id, why in runs.missing.items()
    ]
    found += [
        ("repetitions_missing",
         f"The model {model_id} has {number} of {test.suite.repetitions} repetitions of the tasks.")
        for model_id, number in runs.short.items()
    ]
    for reason in (_CHANGED, _OTHER_TASKS):
        ids = [run_id for run_id, why in runs.not_matching if why == reason]
        if ids:
            shown = ", ".join(ids[:_SHOWN_RUNS]) + (f" and {len(ids) - _SHOWN_RUNS} more" if len(ids) > _SHOWN_RUNS else "")
            found.append((
                "runs_do_not_match", f"{_runs(len(ids))} left out ({shown}): {reason}."
            ))
    return [{"code": code, "message": message} for code, message in found]


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

#: Outcomes of :func:`suite_check`.
PASS, WORSE, INCOMPLETE, NOT_SETTLED = "pass", "worse", "incomplete", "not_settled"


def suite_check(test: SuiteTest, manager: ExperimentManager, *, alpha: float = 0.05) -> dict[str, Any]:
    """Ask for every candidate of the last ``suite run`` whether it is worse than the baseline.

    See :func:`openbench.gate.compare_with_baseline` for the two tests. ``outcome`` is:

    * ``worse`` when a candidate is worse, also if something else is missing;
    * ``incomplete`` when a run, a repetition or an answer is missing. It never passes, because what
      is missing could be what a model gets wrong. The same goes for a mark, unless every candidate
      passes however the missing marks come out. A baseline that solved nothing is incomplete too;
    * ``not_settled`` when the tasks don't settle it for some candidate;
    * ``pass`` when every candidate is better than the baseline or no worse.

    Raises :class:`ConfigurationError` when the suite names no baseline or no run matches.
    """
    from openbench.gate import (
        BETTER,
        PASSING,
        ask_both_ways,
        compare_with_baseline,
        speaks_of_luck,
    )
    from openbench.gate import WORSE as CANDIDATE_WORSE
    from openbench.missing_marks import (
        NO_USE_ASKING_AGAIN,
        asking_again_can_help,
        resume_command,
    )
    from openbench.verdict import NO_RESULT, decide, outcomes_from_arms

    baseline = test.suite.baseline
    if baseline is None:
        raise SuiteError(
            f"{test.suite.path}: a check needs a baseline, the model that you use now. Add \"baseline\": "
            f"\"{test.models[0].id}\", or the id of another model in the file."
        )
    runs = suite_runs(test, manager)
    arms = suite_arms(test, manager, runs)
    problems = [f"{model_id} has no answers: {why}" for model_id, why in runs.missing.items()]
    problems += [
        f"{model_id} has {number} of {test.suite.repetitions} repetitions" for model_id, number in runs.short.items()
    ]
    for model_id, arm in arms.items():
        failed = sum(int(record["failed_items"]) for record in arm.run_records)
        if failed:
            answers = "1 answer" if failed == 1 else f"{failed} answers"
            why = "the run was stopped" if runs.stopped else "the run hasn't ended" if runs.still_open else f"the request{'s' if failed > 1 else ''} failed"
            problems.append(f"{model_id} is missing {answers}, because {why}")
        elif any(record["status"] != "completed" for record in arm.run_records):
            problems.append(f"{model_id} has a run that didn't finish")
    if problems and runs.stopped:
        problems.append(f"the last run was stopped. Finish it with: {_run_command(test)}")
    elif problems and runs.still_open:
        problems.append(
            f"the last run didn't say how it ended: {_MAYBE_RUNNING}. If it isn't running, finish it with: "
            f"{_run_command(test)} --go-on"
        )
    warnings: list[dict[str, str]] = _suite_warnings(test, runs)
    by_arm: Mapping[str, Mapping[str, float | None]] = {}
    gaps: list[str] = []
    unmarked: list[str] = []
    if len(arms) >= 2:
        found, details = outcomes_from_arms(list(arms.values()), test.metric)
        warnings = [dict(w) for w in details.warnings] + warnings
        by_arm = found
        for model_id, arm in arms.items():
            lost = len(test.dataset) - len(found[arm.arm_id])
            if lost > 0:  # only if somebody changed the stored files
                problems.append(f"the stored run of {model_id} lacks {'1 task' if lost == 1 else f'{lost} tasks'}")
            number = list(details.reasons[arm.arm_id].values()).count(NO_RESULT)
            if number:
                tasks = "1 task" if number == 1 else f"{number} tasks"
                gaps.append(f"{model_id} has {tasks} with answers that {test.metric} couldn't mark")
            count = details.answers[arm.arm_id]
            if count["no_mark"]:
                unmarked.append(
                    f"{count['no_mark']} of {model_id}'s {count['answers']} answers "
                    f"{'has' if count['no_mark'] == 1 else 'have'} no mark"
                )
    # Every model of the suite is in the family, also one without answers.
    outcomes = {m.id: by_arm.get(runs.arms.get(m.id, ""), {}) for m in test.models}
    rows = compare_with_baseline(outcomes, baseline=baseline, gap=test.suite.gap, alpha=alpha)
    pairs: list[dict[str, Any]] = []
    if any(speaks_of_luck(row, alpha) for row in rows):  # what `suite report` finds for the same pairs
        models = {arm_id: model_id for model_id, arm_id in runs.arms.items()}
        verdict = decide(by_arm, gap=test.suite.gap, alpha=alpha, resamples=1, details=details)
        pairs = [{**pair, "a": models[pair["a"]], "b": models[pair["b"]]} for pair in verdict["pairs"]]
    ask_both_ways(rows, pairs, baseline=baseline, alpha=alpha)
    if any(row["tasks"] and not row["baseline_solved"] and row["result"] != BETTER for row in rows):
        problems.append(f"the baseline {baseline} solved no task, so nothing could be worse")
    if any(row["result"] == CANDIDATE_WORSE for row in rows):
        outcome = WORSE
    elif problems:
        outcome = INCOMPLETE
    elif all(row["result"] in PASSING for row in rows):
        outcome = PASS  # the two tests already count every missing mark against the candidate
    else:
        outcome = INCOMPLETE if gaps else NOT_SETTLED
    if outcome == PASS and unmarked:
        warnings.append({
            "code": "marks_missing",
            "message": f"{', and '.join(unmarked)}. That can't change the result: every candidate would pass "
                       "however they are marked.",
        })
    elif outcome != PASS:
        problems += gaps
        for arm_id in (arm.arm_id for arm in arms.values() if gaps and details.answers[arm.arm_id]["no_mark"]):
            by_rule = help_without_judge(test.metric)
            if by_rule:
                problems.append(f"to get a result for them, {by_rule}")
                break  # the same for every model
            if not asking_again_can_help(manager, arm_id):
                problems.append(
                    f"{NO_USE_ASKING_AGAIN[0].lower()}{NO_USE_ASKING_AGAIN[1:].rstrip('.')}. Name another judge in the "
                    "test file and run the test again (it asks the models again too)"
                )
                continue
            command = resume_command(manager, arm_id, marks=True)
            if command:
                problems.append(f"to ask the judge again, only for the missing marks: {command}")
    return {
        "schema_version": "0.6.0",
        "analysis": "suite_check",
        "outcome": outcome,
        "suite": test.suite.name,
        "fingerprint": test.fingerprint,
        "experiment_id": runs.experiment_id,
        "started_at": runs.started_at.isoformat(timespec="seconds"),
        "metric": test.metric,
        "gap": test.suite.gap,
        "alpha": alpha,
        "baseline": baseline,
        "candidates": rows,
        "runs": dict(runs.arms),
        "mock": [model_id for model_id, arm in arms.items() if arm.is_mock],
        "problems": problems,
        "warnings": warnings,
    }


def describe_check(payload: Mapping[str, Any]) -> list[str]:
    """The result of :func:`suite_check` for people to read, one paragraph to a line."""
    from openbench.gate import describe_row, what_it_rests_on

    rows, gap, alpha = payload["candidates"], payload["gap"], payload["alpha"]
    when = payload["started_at"][:16].replace("T", " ")
    lines = [f"Test: {payload['suite']}, last run on {when} UTC, scored by {payload['metric']}."]
    if payload["mock"]:
        lines.append(f"Test data: {', '.join(payload['mock'])} used the mock provider, which is not a real model.")
    lines += [
        describe_row(row, name=row["model"], baseline=payload["baseline"], gap=gap, alpha=alpha) for row in rows
    ]
    # A command at the end of a line has to work when it is pasted, so no full stop follows it.
    lines += [f"Incomplete: {problem}{'' if ': openbench ' in problem else '.'}" for problem in payload["problems"]]
    lines += [f"Note: {warning['message']}" for warning in payload["warnings"] if warning["code"] != "mock_provider"]
    return [*lines, *what_it_rests_on(rows, gap=gap, alpha=alpha)]
