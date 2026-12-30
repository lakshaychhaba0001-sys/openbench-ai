"""What `run` and `evaluate` say about where the tasks and the keys go, before the first request (v0.6.0).

``pick`` and ``suite run`` have a plan for this. These two have only their options and a profile, so this
reads them. It makes no model and sends nothing, so a dry run can say it before anything is set up.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from openbench.adapters.base import PROVIDER_REGISTRY
from openbench.adapters.ollama import DEFAULT_OLLAMA_ENDPOINT
from openbench.cache import ResponseCache
from openbench.evaluator import EvaluationConfig
from openbench.judging import (
    DEFAULT_JUDGE_PROVIDER,
    judge_metrics,
    judge_options,
    key_variable_for,
    sends_key_elsewhere,
    takes_key_variable,
    usual_address,
)
from openbench.metrics.llm_judge import JUDGE_CACHE_DIR
from openbench.pick import (
    Destination,
    StoredMarks,
    count_stored_replies,
    place_of,
    tasks_as_shown,
)
from openbench.security import sanitize_error_message


@dataclass(frozen=True)
class RunNotice:
    """Who gets the tasks, with which key, and which stored answers and marks can be used."""

    tasks: str
    prompt: str | None
    destinations: tuple[Destination, ...]
    stored: tuple[str, ...]
    #: Keys that go to an address only because the profile names both.
    keys_to_confirm: tuple[str, ...]
    #: A file with answers for the judge, when they weren't asked for now.
    answers: str | None = None

    @property
    def leaves_this_computer(self) -> bool:
        return any("this computer" not in service.where for service in self.destinations)

    @property
    def may_cost(self) -> bool:
        """Whether a model at some address elsewhere is asked. What a plugin does with a prompt isn't known (v0.6.1)."""
        return any(may_cost(service.where) for service in self.destinations)

    def lines(self) -> list[str]:
        found = [*self.stored, "What is sent:", f"  the tasks in {tasks_as_shown(self.tasks)}"]
        if self.prompt:
            found.append(f"  the system prompt {self.prompt}")
        if self.answers:
            found.append(f"  the answers in {self.answers}")
        found += ["Who gets your tasks:", *(f"  {service}" for service in self.destinations)]
        return [sanitize_error_message(line) for line in found]


def notice_of(
    *,
    tasks: str,
    provider: str,
    model: str,
    endpoint: str | None,
    settings: Mapping[str, Any],
    prompt_from: str | None,
    evaluation: EvaluationConfig,
    answers_from: str | None,
    key_from_profile: bool,
    judge_from_profile: bool,
) -> RunNotice:
    """Work out the notice of a run.

    ``endpoint`` is the one that was given, if any, and ``settings`` are the provider's settings, with
    ``api_key_env`` as it will be used. ``answers_from`` is a folder with stored answers that the
    profile names. The two flags say whether address and key both come from the profile.
    """
    variable = settings.get("api_key_env") if takes_key_variable(provider) else None
    if takes_key_variable(provider) and "api_key_env" not in settings:
        variable = usual_address(provider)[0]
    endpoint or _default_address(provider)
    prompt = settings.get("system_prompt") if prompt_from else None
    name = f"{provider}/{model}"
    services = [Destination(
        name, goes_to(provider, endpoint, model), "the tasks and the system prompt" if prompt else "the tasks", provider, variable
    )]
    to_confirm = []
    if key_from_profile and sends_key_elsewhere(provider, endpoint, variable):
        to_confirm.append(f"{name} gets the key in {variable}, at {endpoint}")
    stored = []
    if answers_from:
        replies = count_stored_replies(ResponseCache(cache_dir=answers_from), f"{_own_name(provider)}/{model}")
        if replies:
            stored.append(
                f"{name}: {replies} of its answers are stored in {answers_from}, which the profile names. Where one "
                "fits, it is used, and the model isn't asked."
            )
    judges = judges_of(evaluation, from_profile=judge_from_profile)
    return RunNotice(
        tasks, f"{prompt_from} ({len(str(prompt))} characters)" if prompt else None,
        (*services, *judges.destinations), (*stored, *judges.stored), (*to_confirm, *judges.keys_to_confirm),
    )


def judges_of(
    evaluation: EvaluationConfig, *, from_profile: bool, tasks: str = "", answers: str | None = None
) -> RunNotice:
    """Work out the judges' part of a notice, which is all there is when stored answers are marked.

    ``from_profile`` says whether a judge's address and key can both come from the profile.
    """
    services, stored, to_confirm = [], [], []
    for metric in judge_metrics(evaluation.metric_names):
        options = judge_options(evaluation, metric)
        if not options.get("model"):
            continue
        judge = str(options.get("provider") or DEFAULT_JUDGE_PROVIDER)
        judge_endpoint, given = options.get("endpoint"), options.get("api_key_env")
        key = key_variable_for(judge, judge_endpoint, given) if takes_key_variable(judge) else given
        name = f"{judge}/{options['model']}"
        services.append(Destination(
            f"{name} (judge)", goes_to(judge, judge_endpoint, str(options["model"])),
            "the tasks and every answer", judge, key,
        ))
        if from_profile and given and sends_key_elsewhere(judge, judge_endpoint, key):
            to_confirm.append(f"{name} (judge) gets the key in {key}, at {judge_endpoint}")
        folder = str(options.get("cache_dir") or JUDGE_CACHE_DIR)
        replies = count_stored_replies(ResponseCache(cache_dir=folder), f"{_own_name(judge)}/{options['model']}")
        if replies:
            stored.append(str(StoredMarks(name, replies, folder)))
    return RunNotice(
        tasks, None, tuple(dict.fromkeys(services)), tuple(dict.fromkeys(stored)), tuple(dict.fromkeys(to_confirm)),
        answers,
    )


def _own_name(provider: str) -> str:
    """The name that stored replies carry, also when an alias such as ``openai`` was given."""
    found = PROVIDER_REGISTRY.get(provider.strip().lower())
    return str(getattr(found, "provider_name", None) or provider)


def may_cost(where: str) -> bool:
    """Whether a request to this place, as :func:`goes_to` says it, can cost something (v0.6.1)."""
    return "this computer" not in where and "://" in where


def goes_to(provider: str, endpoint: str | None, model: str) -> str:
    """Where a model gets its prompts, in words. Without an ``endpoint``, at the provider's own address (v0.6.1)."""
    return place_of(provider, endpoint or _default_address(provider), model)


def _default_address(provider: str) -> str | None:
    if takes_key_variable(provider):
        return usual_address(provider)[1]
    return DEFAULT_OLLAMA_ENDPOINT if provider.strip().lower() == "ollama" else None
