"""The judge of a run: its options, and what every call can cost before the first request (v0.6.0).

Two jobs that a command with a judge has to do before it sends anything:

* :func:`with_judge` puts a judge named on the command line into the options of the metrics that
  use one (``llm_judge``, ``checklist_solved`` and ``checklist``);
* :func:`cost_ceiling` adds up the most that the model **and** its judges can cost. The dry run,
  the line before a run and ``--max-cost`` all read this one number.

The amounts are estimates at the prices the user gives. OpenBench has no prices built in.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from openbench.evaluator import EvaluationConfig
from openbench.exceptions import ConfigurationError
from openbench.metrics import METRIC_REGISTRY, BaseMetric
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

_PRICE_OPTIONS = (
    "prompt_cost_per_1k_tokens",
    "completion_cost_per_1k_tokens",
    "currency",
    "price_source",
    "price_source_file",
)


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
) -> EvaluationConfig:
    """Return ``config`` with these judge settings in place of those in its metric options.

    ``model`` is ``NAME`` or ``PROVIDER=NAME``. Every setting given here wins over the profile's.
    Naming another judge drops what the profile says about its own: the prices and the version,
    and for another provider also the endpoint and the key variable, so that a key is never sent
    to a provider it doesn't belong to. Prices come from ``pricing_file`` when it has the judge.
    """
    given = [value for value in (model, endpoint, api_key_env, pass_mark) if value is not None]
    if not given and pricing_file is None:
        return config
    names = judge_metrics(config.metric_names)
    if given and not names:
        raise JudgeOptionError(
            "--judge-model, --judge-endpoint, --judge-api-key-env and --pass-mark need a metric that "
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
                for key in ("model_version", *_PRICE_OPTIONS):
                    options.pop(key, None)
            if provider is not None:
                options["provider"] = provider
            options["model"] = judge_model
        if endpoint is not None:
            options["endpoint"] = endpoint.strip()
        if api_key_env is not None:
            options["api_key_env"] = api_key_env.strip()
        if pass_mark is not None and _key(name) in CHECKLIST_METRICS:
            options["pass_mark"] = pass_mark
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


def comparable_options(options: Any) -> Any:
    """Return metric options without the judge's prices, which change the bill and not a score.

    Two runs with the same judge stay comparable when its price changed in between.
    """
    if not isinstance(options, dict):
        return options
    return {key: value for key, value in options.items() if key not in _PRICE_OPTIONS}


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
