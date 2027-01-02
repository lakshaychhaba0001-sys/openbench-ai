"""The judge of a run: its options, and what every call can cost before the first request (v0.6.0).

What a command with a judge has to do before it sends anything:

* :func:`with_judge` puts a judge named on the command line into the options of the metrics that
  use one (``llm_judge``, ``checklist_solved`` and ``checklist``);
* :func:`cost_ceiling` adds up the most that the model **and** its judges can cost. The dry run,
  the line before a run and ``--max-cost`` all read this one number;
* :func:`endpoint_for` and :func:`key_variable_for` say where a model is and which API key may go
  there, so that a key never reaches an address it wasn't meant for. The commands with several
  models use them too.

The amounts are estimates at the prices the user gives. OpenBench has no prices built in.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openbench.adapters.anthropic import DEFAULT_ANTHROPIC_API_KEY_ENV, DEFAULT_ANTHROPIC_ENDPOINT
from openbench.adapters.gemini import DEFAULT_GEMINI_API_KEY_ENV, DEFAULT_GEMINI_ENDPOINT
from openbench.adapters.openai_compatible import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_OPENAI_COMPATIBLE_ENDPOINT,
)
from openbench.evaluator import EvaluationConfig
from openbench.exceptions import ConfigurationError
from openbench.metrics import METRIC_REGISTRY, BaseMetric, comma_message
from openbench.metrics.base import JudgeCallPlan
from openbench.performance import (
    PricingConfig,
    _read_pricing_file,
    format_cost_amount,
    load_pricing_file,
)

CHECKLIST_METRICS = ("checklist_solved", "checklist")
#: The built-in metrics that take a judge model through ``metric_options``.
JUDGE_METRICS = ("llm_judge", *CHECKLIST_METRICS)
DEFAULT_JUDGE_PROVIDER = "openai_compatible"
OPENAI_ENDPOINT = "https://api.openai.com/v1"

#: For each provider that takes a key: its usual variable, the address that this variable's key
#: belongs to, and the address used when none is given.
_KEY_OWNERS = {
    "openai_compatible": (DEFAULT_API_KEY_ENV, OPENAI_ENDPOINT, DEFAULT_OPENAI_COMPATIBLE_ENDPOINT),
    "anthropic": (DEFAULT_ANTHROPIC_API_KEY_ENV, DEFAULT_ANTHROPIC_ENDPOINT, DEFAULT_ANTHROPIC_ENDPOINT),
    "gemini": (DEFAULT_GEMINI_API_KEY_ENV, DEFAULT_GEMINI_ENDPOINT, DEFAULT_GEMINI_ENDPOINT),
}
_KEY_OWNERS["openai"] = _KEY_OWNERS["openai-compatible"] = _KEY_OWNERS["openai_compatible"]
_THIS_COMPUTER = frozenset({"localhost", "127.0.0.1", "::1"})
#: Our providers that run the model here and have no address.
LOCAL_PROVIDERS = ("mock", "huggingface_transformers", "huggingface", "hf")

_PRICE_OPTIONS = (
    "prompt_cost_per_1k_tokens",
    "completion_cost_per_1k_tokens",
    "currency",
    "price_source",
    "price_source_file",
)

#: How fast a judge is asked and how long to wait for it. They don't change a mark.
PACE_OPTIONS = ("timeout_seconds", "concurrency", "max_requests_per_minute")
#: The usual ``max_tokens`` of a judge when a run began. Only ``runs resume`` sets it, so that all marks of a run get the
#: same room, also after the usual one has changed (v0.6.1).
STORED_ROOM = "stored_max_tokens"
#: How long a judge has for a reply when nothing says so.
JUDGE_TIMEOUT_SECONDS = 30.0


class JudgeOptionError(ConfigurationError):
    """The judge options of a command are wrong or incomplete. Commands exit with code 2."""


# -- options ----------------------------------------------------------------------------------


def _key(name: str) -> str:
    return name.strip().lower()


def judge_metrics(names: Sequence[str]) -> list[str]:
    """Return the names, as given, of the metrics that take a judge model."""
    return [name for name in names if _key(name) in JUDGE_METRICS]


def parse_judge_model(value: str, *, option: str = "--judge-model") -> tuple[str | None, str]:
    """Read ``NAME`` or ``PROVIDER=NAME``, split at the first ``=``, as ``(provider, model)``.

    ``option`` is where the value came from, for the error.
    """
    provider, separator, model = value.partition("=")
    if not separator:
        provider, model = "", value
    provider, model = provider.strip(), model.strip()
    if not model or (separator and not provider):
        raise JudgeOptionError(
            f"{option} must be NAME or PROVIDER=NAME, got {value!r}. Write a model name that "
            f"has '=' in it as PROVIDER=NAME, for example {DEFAULT_JUDGE_PROVIDER}=NAME."
        )
    return provider or None, model


def endpoint_for(provider: str, endpoint: str | None = None) -> str | None:
    """Return the address of a model whose provider was written as ``provider``.

    ``openai`` without an address is OpenAI itself in ``pick``, ``init`` and suite files. In ``run``
    it stays what it was in 0.5.1, another word for ``openai_compatible``: any server of that kind,
    one on this computer unless told otherwise. ``None`` leaves the address to the provider.
    """
    return endpoint or (OPENAI_ENDPOINT if _key(provider) == "openai" else None)


# -- which key goes where ---------------------------------------------------------------------


def _address(endpoint: str | None) -> tuple[str, str, int | None] | None:
    """Scheme, host and port of an endpoint, or ``None`` if it can't be read."""
    try:
        parts = urlparse(str(endpoint or "").strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if not host:
        return None
    return parts.scheme, host, port or {"https": 443, "http": 80}.get(parts.scheme)


def same_address(first: str | None, second: str | None) -> bool:
    """Whether two endpoints are the same server: the same scheme, host and port."""
    address = _address(first)
    return address is not None and address == _address(second)


def key_variable_for(provider: str, endpoint: str | None = None, given: str | None = None) -> str | None:
    """Return the environment variable whose API key may be sent to ``endpoint``, or ``None``.

    ``given`` is the variable that the user named **for this address**, and it always counts.
    Without one, a provider's usual variable is used at the provider's own address and on this
    computer, where a gateway may ask for it: ``OPENAI_API_KEY`` at ``https://api.openai.com`` and
    at ``localhost``, and nowhere else. ``None`` means that no key is sent, so hand it to the
    adapter as ``api_key_env=None``. Leaving the argument out there would bring the usual variable
    back. ``[REDACTED]``, which stands for the name in a stored run, counts as not given.

    A variable named once for several models may be given only for those at the
    :func:`same_address`. The same goes for the models' variable and the judge.
    """
    if given is not None and given.strip() not in ("", "[REDACTED]"):
        return given.strip()
    if _key(provider) not in _KEY_OWNERS:
        return None
    variable, owner, usual = _KEY_OWNERS[_key(provider)]
    address = _address(endpoint or usual)
    here = address is not None and address[1] in _THIS_COMPUTER
    return variable if here or same_address(endpoint or usual, owner) else None


def no_key_note(
    who: str, provider: str, endpoint: str | None = None, given: str | None = None, *, option: str
) -> str | None:
    """Return a line that says ``who`` gets no API key, or ``None`` if there is nothing to say.

    ``option`` is how to name the variable.
    """
    if _key(provider) not in _KEY_OWNERS or key_variable_for(provider, endpoint, given) is not None:
        return None
    address = _address(endpoint or _KEY_OWNERS[_key(provider)][2])
    if address is None:
        return None
    return f"{who} at {address[1]} gets no API key. If it needs one, name its variable with {option}."


def takes_key_variable(provider: str) -> bool:
    """Whether the adapter of ``provider`` is one of ours that reads an API key."""
    return _key(provider) in _KEY_OWNERS


def usual_address(provider: str) -> tuple[str, str]:
    """The usual key variable of one of our providers, and the address used when none is given."""
    variable, _, address = _KEY_OWNERS[_key(provider)]
    return variable, address


def on_this_computer(endpoint: str | None) -> bool:
    """Whether an endpoint is a server on this computer."""
    address = _address(endpoint)
    return address is not None and address[1] in _THIS_COMPUTER


def is_ollama_cloud(model: str) -> bool:
    """Whether a name is that of an Ollama cloud model, such as ``gpt-oss:120b-cloud`` or ``minimax-m2:cloud``.

    An Ollama server on this computer passes what such a model gets on to Ollama's own servers. Only the
    name can say so here. A model copied to another name isn't recognized.
    """
    tag = model.strip().lower().rpartition(":")
    return bool(tag[1]) and (tag[2] == "cloud" or tag[2].endswith("-cloud"))


def key_in_words(provider: str, variable: str | None) -> str:
    """Which key a model gets, by the name of its variable.

    ``""`` for a model that runs here, and for a plugin, which may do anything.
    """
    if variable:
        there = os.environ.get(variable, "").strip()
        return f"with the key in {variable}" if there else f"without a key, because {variable} isn't set"
    return "without a key" if takes_key_variable(provider) or _key(provider) == "ollama" else ""


def sends_key_elsewhere(provider: str, endpoint: str | None, variable: str | None) -> bool:
    """Whether the key in ``variable`` would leave this computer for an address that isn't the provider's own.

    That is only right if someone who knows the address named the variable for it. So a command asks,
    when a file named both. ``False`` when the variable isn't set, because then no key is sent.
    """
    if not endpoint or not variable or not os.environ.get(variable, "").strip() or on_this_computer(endpoint):
        return False
    return _key(provider) not in _KEY_OWNERS or not same_address(endpoint, _KEY_OWNERS[_key(provider)][1])


def judge_key_notes(config: EvaluationConfig) -> list[str]:
    """One line for each judge that is on another computer and gets no API key."""
    notes = []
    for name in judge_metrics(config.metric_names):
        options = judge_options(config, name)
        if options.get("model"):
            notes.append(
                no_key_note(
                    f"the judge {options['model']}",
                    str(options.get("provider") or DEFAULT_JUDGE_PROVIDER),
                    options.get("endpoint"),
                    options.get("api_key_env"),
                    option="--judge-api-key-env, or with api_key_env in its metric_options",
                )
            )
    return list(dict.fromkeys(note for note in notes if note))


def judge_options(config: EvaluationConfig, name: str) -> dict[str, Any]:
    """Return a copy of the options that metric ``name`` would be made with."""
    source = METRIC_REGISTRY[_key(name)].options_from if _key(name) in METRIC_REGISTRY else None
    options = config.metric_options.get(name) or (config.metric_options.get(source) if source else None)
    return dict(options) if isinstance(options, dict) else {}


def with_profile_price_source(metric_options: dict[str, Any]) -> dict[str, Any]:
    """Return a profile's metric options, with the profile named as the source of judge prices.

    Only OpenBench sets the source, so one written in the profile itself is left out.
    """
    marked = dict(metric_options)
    for name, options in metric_options.items():
        if _key(str(name)) in JUDGE_METRICS and isinstance(options, dict):
            options = {k: v for k, v in options.items() if k not in ("price_source", "price_source_file")}
            if options.get("prompt_cost_per_1k_tokens") is not None:
                options["price_source"] = "profile"
            marked[name] = options
    return marked


def with_judge_pace(config: EvaluationConfig, pace: Mapping[str, Any], *, keep_own: bool = False) -> EvaluationConfig:
    """Return ``config`` with these :data:`PACE_OPTIONS` for every judge. ``None`` takes a setting out.

    With ``keep_own``, a judge keeps the settings that its own options have. So the time that a command
    gives every reply counts for the judge too, but never in place of one that is written for the judge.
    """
    metric_options = dict(config.metric_options)
    for name, options in config.metric_options.items():  # where they are written: a metric can take another's
        if _key(str(name)) in JUDGE_METRICS and isinstance(options, dict) and options.get("model"):
            new = {**pace, **options} if keep_own else {**options, **pace}
            metric_options[name] = {k: v for k, v in new.items() if k not in PACE_OPTIONS or v is not None}
    return replace(config, metric_options=metric_options)


def with_judge_timeout(config: EvaluationConfig, seconds: float | None) -> EvaluationConfig:
    """Return ``config`` with this time for each reply of the judge. For a command that asks no other model."""
    if seconds is None:
        return config
    if not judge_metrics(config.metric_names):
        raise JudgeOptionError("--timeout is how long to wait for the judge, and no selected metric uses one.")
    if not (math.isfinite(seconds) and seconds > 0):
        raise JudgeOptionError("--timeout must be a number of seconds above 0.")
    return with_judge_pace(config, {"timeout_seconds": float(seconds)})


def pace_with_the_models(timeout_seconds: float) -> dict[str, Any]:
    """What a judge gets from the time that a command gives the models: the same, if it is more than the usual."""
    return {"timeout_seconds": float(timeout_seconds)} if timeout_seconds > JUDGE_TIMEOUT_SECONDS else {}


def judge_pace(config: EvaluationConfig) -> dict[str, Any]:
    """The :data:`PACE_OPTIONS` of a configuration's judge, with ``None`` for each that isn't set.

    ``pick`` and ``suite run`` have one judge, so the first one is it.
    """
    options = next((o for o in (judge_options(config, n) for n in judge_metrics(config.metric_names)) if o), {})
    return {key: options.get(key) for key in PACE_OPTIONS}


def has_judge_prices(config: EvaluationConfig) -> bool:
    """Whether a selected judge has token prices."""
    return any(
        judge_options(config, name).get("prompt_cost_per_1k_tokens") is not None
        for name in judge_metrics(config.metric_names)
    )


def with_judge(
    config: EvaluationConfig,
    *,
    model: str | None = None,
    endpoint: str | None = None,
    api_key_env: str | None = None,
    pass_mark: float | None = None,
    pricing_file: str | Path | None = None,
    max_tokens: int | None = None,
) -> EvaluationConfig:
    """Return ``config`` with these judge settings in place of those in its metric options.

    ``model`` is ``NAME`` or ``PROVIDER=NAME``. Every setting given here wins over the profile's.
    Naming another judge drops what the profile says about its own: the prices and the version,
    and for another provider also the endpoint and the key variable. Naming another address drops
    the profile's key variable as well, so that a key is never sent where it doesn't belong.
    ``openai=NAME`` without an address is OpenAI itself. Prices come from ``pricing_file`` when it
    has the judge.
    """
    given = [value for value in (model, endpoint, api_key_env, pass_mark, max_tokens) if value is not None]
    if not given and pricing_file is None:
        return config
    names = judge_metrics(config.metric_names)
    if given and not names:
        for name in config.metric_names:
            if "," in name and _key(name) not in METRIC_REGISTRY:
                raise JudgeOptionError(comma_message(name))
        raise JudgeOptionError(
            "--judge-model, --judge-endpoint, --judge-api-key-env, --judge-max-tokens and --pass-mark need a metric that "
            f"uses a judge model. Add --metrics with {' or '.join(JUDGE_METRICS)}. The checklist "
            "metrics are chosen for you only when every task has a checklist."
        )
    if pass_mark is not None:
        if not any(_key(name) in CHECKLIST_METRICS for name in names):
            raise JudgeOptionError(
                "--pass-mark is for the metrics checklist_solved and checklist. For llm_judge, set "
                "pass_threshold in its metric_options."
            )
        if not 0 <= pass_mark <= 1:
            raise JudgeOptionError("--pass-mark must be a number from 0 to 1, for example 0.7.")
    if max_tokens is not None and max_tokens < 1:
        raise JudgeOptionError("--judge-max-tokens must be a whole number above 0.")
    for flag, value in (("--judge-endpoint", endpoint), ("--judge-api-key-env", api_key_env)):
        if value is not None and not value.strip():
            raise JudgeOptionError(f"{flag} must not be empty.")
    provider, judge_model = parse_judge_model(model) if model is not None else (None, None)

    metric_options = dict(config.metric_options)
    for name in names:
        options = judge_options(config, name)
        if judge_model is not None:
            old_provider = _key(str(options.get("provider") or DEFAULT_JUDGE_PROVIDER))
            other_provider = provider is not None and _key(provider) != old_provider
            if other_provider:
                options.pop("endpoint", None)
                options.pop("api_key_env", None)
            if other_provider or options.get("model") != judge_model:
                for key in ("model_version", STORED_ROOM, *_PRICE_OPTIONS):
                    options.pop(key, None)
            if provider is not None:
                options["provider"] = provider
                address = endpoint_for(provider, options.get("endpoint"))
                if address is not None and endpoint is None:
                    options["endpoint"] = address
            options["model"] = judge_model
        if endpoint is not None:
            if not same_address(endpoint, options.get("endpoint")):
                options.pop("api_key_env", None)
            options["endpoint"] = endpoint.strip()
        if api_key_env is not None:
            options["api_key_env"] = api_key_env.strip()
        if pass_mark is not None and _key(name) in CHECKLIST_METRICS:
            options["pass_mark"] = pass_mark
        if max_tokens is not None:
            options.pop(STORED_ROOM, None)
            options["max_tokens"] = max_tokens
        if pricing_file is not None and options.get("model"):
            pricing = _price_of(pricing_file, str(options["model"]))
            if pricing is not None:
                options.update(pricing.to_dict())
                options.update(pricing.source_fields())
            elif judge_model is not None and options.get("prompt_cost_per_1k_tokens") is None:
                raise JudgeOptionError(
                    f"pricing file {pricing_file} has no entry for the judge model {judge_model!r}. "
                    "Add one, with prices of 0 if the judge costs nothing."
                )
        if options:
            metric_options[name] = options
            source = METRIC_REGISTRY[_key(name)].options_from
            if source and source not in names:
                metric_options.pop(source, None)  # taken over above, and used by nothing else
    return replace(config, metric_options=metric_options)


def _price_of(path: str | Path, model: str) -> PricingConfig | None:
    try:
        _, entries = _read_pricing_file(path)
        return load_pricing_file(path, model) if model in entries else None
    except ConfigurationError as exc:
        raise JudgeOptionError(str(exc)) from exc


def require_judge_model(config: EvaluationConfig, *, chosen_by_default: bool = False) -> None:
    """Raise :class:`JudgeOptionError` if a checklist metric has no judge model."""
    for name in judge_metrics(config.metric_names):
        if _key(name) in CHECKLIST_METRICS and not judge_options(config, name).get("model"):
            if chosen_by_default:
                raise JudgeOptionError(
                    "every task here has a checklist, and a judge model has to mark it. Name the "
                    "judge with --judge-model NAME or --judge-model PROVIDER=NAME, or choose other "
                    "metrics with --metrics."
                )
            raise JudgeOptionError(
                f"the metric {_key(name)} needs a judge model. Name it with --judge-model NAME or "
                "--judge-model PROVIDER=NAME, or set metric_options.checklist.model in a profile."
            )


def help_without_judge(metric: str | None) -> str | None:
    """What helps when a metric without a judge has no result for an answer. ``None`` for a judge (v0.6.1)."""
    if metric is None or _key(metric) in JUDGE_METRICS:
        return None
    if _key(metric) == "regex_match":
        return (
            "write the answer_pattern of these tasks in a simpler way, because it took too long or too much memory "
            "on these answers, and score the answers again"
        )
    return f"check these tasks, because {metric} can't score these answers, and score them again"


def comparable_options(options: Any) -> Any:
    """Return metric options without the judge's prices, pace and cache folder, which don't change a score.

    Two runs with the same judge stay comparable when its price changed in between, or when the second
    one gave it more time.
    """
    if not isinstance(options, dict):
        return options
    left_out = (*_PRICE_OPTIONS, *PACE_OPTIONS, "cache_dir", STORED_ROOM)
    return {key: value for key, value in options.items() if key not in left_out}


def judge_rooms(metrics_used: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """The longest reply that the judge of each metric was given, from :meth:`BaseMetric.config_summary` (v0.6.1)."""
    rooms = {}
    for summary in metrics_used:
        judge = summary.get("judge")
        room = (judge.get("generation") or {}).get("max_tokens") if isinstance(judge, dict) else None
        if isinstance(room, int):
            rooms[str(summary.get("name"))] = room
    return rooms


def usual_room_before(metric: str) -> int:
    """The longest reply of a judge in v0.6.0 and earlier, if nothing else was said."""
    return 16 if _key(metric) == "llm_judge" else 1024


def with_stored_rooms(config: EvaluationConfig, rooms: Mapping[str, Any] | None) -> EvaluationConfig:
    """Return ``config`` with the room that its judges had when the run began (v0.6.1).

    ``rooms`` is what the run stored. One from before v0.6.1 stored nothing: then it was the usual one of that time.
    """
    metric_options = dict(config.metric_options)
    for name, options in config.metric_options.items():
        if _key(str(name)) in JUDGE_METRICS and options.get("model") and options.get("max_tokens") is None:
            room = (rooms or {}).get(_key(str(name))) or usual_room_before(str(name))
            metric_options[name] = {**options, STORED_ROOM: room}
    return replace(config, metric_options=metric_options)


def room_note(rooms: Sequence[int], labels: Sequence[str], metrics: Sequence[str]) -> str | None:
    """That judges had more room for some of these results than for others. ``None`` if they hadn't (v0.6.1)."""
    if len(set(rooms)) < 2:
        return None
    split = "; ".join(
        f"{room:,} tokens for {' and '.join(label for own, label in zip(rooms, labels, strict=True) if own == room)}"
        for room in sorted(set(rooms))
    )
    return (
        f"the judge of {' and '.join(metrics)} had different room for its reply ({split}). A judge that thinks first can "
        "run out of it, and then an answer has no mark. So with less room, more marks can be missing. To treat them "
        "alike, have the older answers marked again."
    )


# -- cost -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CostCeiling:
    """The most a run can cost at the given prices, worked out before its first request."""

    #: The model's own requests, from ``PricingConfig.estimate_cost``. ``None`` without prices.
    model: dict[str, Any] | None
    #: How the model's prompt tokens were counted.
    note: str = "prompt tokens estimated locally"
    judges: Sequence[JudgeCallPlan] = field(default_factory=tuple)

    @property
    def currency(self) -> str | None:
        return str(self.model["currency"]) if self.model is not None else None

    def _is_counted(self, plan: JudgeCallPlan) -> bool:
        return (
            self.currency is not None
            and plan.pricing is not None
            and plan.pricing.currency.strip().upper() == self.currency.strip().upper()
        )

    @property
    def not_counted(self) -> list[JudgeCallPlan]:
        """Judge calls that the total leaves out: no prices, or prices in another currency."""
        return [plan for plan in self.judges if plan.calls and not self._is_counted(plan)]

    @property
    def total(self) -> float | None:
        """Model and judges together, in the model's currency. ``None`` without model prices."""
        if self.model is None:
            return None
        judges = sum(judge_cost(plan) for plan in self.judges if self._is_counted(plan))
        return round(float(self.model["estimated_total_cost"]) + judges, 6)

    def within(self, limit: float) -> bool:
        # Written so that a total that isn't a number is never within a limit.
        return self.total is not None and self.total <= limit

    def basis(self) -> str:
        """What the total covers and how it was counted, for the brackets behind an amount."""
        counted = any(self._is_counted(plan) for plan in self.judges)
        note = f"model and judge; {self.note}" if counted else self.note
        left_out = self.not_counted
        if left_out:
            names = " and ".join(dict.fromkeys(plan.metric for plan in left_out)) + " " if counted else ""
            note += f", {names}judge calls not included"
        return f"{note}; completions counted at max_tokens"

    def lines(self) -> list[str]:
        """The estimate for people to read. Empty when nothing has a price."""
        lines = []
        priced = [plan for plan in self.judges if plan.pricing is not None and plan.calls]
        if self.model is not None and any(self._is_counted(plan) for plan in priced):
            amount = format_cost_amount(self.model["estimated_total_cost"])
            lines.append(f"Estimated model cost ceiling: {amount} {self.currency}")
        for plan in priced:
            assert plan.pricing is not None
            other = "" if self._is_counted(plan) or self.model is None else f"; not added to the {self.currency} total"
            lines.append(
                f"Estimated judge cost ceiling: {format_cost_amount(judge_cost(plan))} {plan.pricing.currency} "
                f"({plan.metric}: up to {plan.calls} call(s) with {plan.judge}{other})"
            )
        if self.model is not None:
            assert self.total is not None
            lines.append(f"Estimated cost ceiling: {format_cost_amount(self.total)} {self.currency} ({self.basis()})")
        elif priced:
            lines.append("The model has no prices, so its own cost is not in this estimate.")
        return lines


def why_not_limited(plan: JudgeCallPlan) -> str:
    """Why a cost limit can't count these judge calls, as half a sentence."""
    return "it has no prices" if plan.pricing is None else f"its prices are in {plan.pricing.currency}"


def judge_cost(plan: JudgeCallPlan) -> float:
    """The most the planned calls can cost, in the currency of the plan's prices."""
    if plan.pricing is None:
        raise ConfigurationError(f"The judge of '{plan.metric}' has no prices")
    return float(plan.pricing.estimate_cost(plan.prompt_tokens, plan.completion_tokens)["estimated_total_cost"])


def judge_plans(
    metrics: Sequence[BaseMetric],
    records: Sequence[Any],
    *,
    max_response_tokens: int,
    repetitions: int = 1,
) -> list[JudgeCallPlan]:
    """Return the judge calls these metrics would make. Metrics that share a judge count once.

    Take ``metrics`` from an :class:`~openbench.evaluator.Evaluator`, which sets up the sharing.
    """
    plans = (
        metric.plan_judge_calls(records, max_response_tokens=max_response_tokens, repetitions=repetitions)
        for metric in metrics
    )
    return [plan for plan in plans if plan is not None]
