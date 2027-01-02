"""``openbench pick``: compare models on your own tasks, from the plan to the verdict (v0.6.0)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.commands.verdict import _WHAT_A_GAP_IS, _gap
from openbench.exceptions import OpenBenchError
from openbench.filelock import FileLock, FileLockTimeoutError

if TYPE_CHECKING:
    from openbench.cache import ResponseCache
    from openbench.experiments import ExperimentManager
    from openbench.pick import PickModel, PickPlan, PickResult

NAME = "pick"
_MADE_BY = "openbench pick"
#: Held in the folder of the stored runs while a pick is at work.
_LOCK = "pick.lock"
#: How a stopped test with looks is finished. Its runs hold the answers, so it needs neither cache nor resume.
_GO_ON_LOOKS = "To go on with this test without paying for its answers again, use the same command{}."
_VARIANT_SETTINGS = ("system-prompt-file", "temperature", "max-tokens", "reasoning-effort")


def register(subparsers: Any) -> None:
    from openbench.cli import _add_judge_arguments, _positive_int
    from openbench.confirm import YES_HELP
    from openbench.output_file import OVERWRITE_HELP

    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Ask two or more models your own tasks and say which one did better, in one go.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Ask every model the same tasks, score the answers and write the verdict. The plan comes first: requests, "
            "cost and who gets your tasks. With --dry-run it stops there."
        ),
        epilog=(
            "examples:\n"
            "  openbench pick --tasks my_tasks/ --models ollama=llama3.2:3b ollama=qwen2.5:7b --gap 0.2 --dry-run\n"
            "  openbench pick --tasks my_tasks/ --models ollama=llama3.2:3b openai_compatible=MODEL-A --gap 0.2 "
            "--pricing-file prices.json --max-cost 2 --output verdict.html"
        ),
    )
    add = parser.add_argument
    add("--tasks", required=True, metavar="PATH",
        help="v0.6.0: Your tasks: a folder of text files, a JSONL file or a folder of JSONL files.")
    add("--models", nargs="+", required=True, metavar="[PROVIDER=]NAME",
        help="v0.6.0: Two or more models, or one with two --variant. A NAME alone uses --provider. Split at the "
             "first '='.")
    add("--variant", action="append", nargs="+", default=None, metavar=("NAME", "SETTING=VALUE"),
        help="v0.6.0: Ask every model with these settings, under a short name, for example --variant brief "
             "system-prompt-file=brief.txt. Repeat it for each variant. Settings: system-prompt-file, temperature, "
             "max-tokens, reasoning-effort (openai_compatible only). What it doesn't set is as for every model.")
    add("--looks", type=int, default=None, metavar="N",
        help="v0.6.0: Look at the results N times (3, 4 or 5) while the test runs, and stop as soon as a look settles "
             "it. For two models and 40 to 500 tasks. The tasks are asked in a random order.")
    add("--go-on", action="store_true",
        help="v0.6.0: Finish a test with --looks that didn't say how it ended, for example because the computer went "
             "off. Make sure that it isn't still running in another window: both would then be paid for.")
    add("--provider", default=None, help="v0.6.0: Provider of the models that name none.")
    add("--gap", type=_gap, default=None,
        help="v0.6.0: The smallest difference in solved tasks that matters to you, between 0 and 1. 0.1 is 10 percentage points. "
             "Needed, except with --dry-run; there is no default.")
    add("--metric", default=None,
        help="v0.6.0: The metric that says solved or not solved (default: checklist_solved when every task has a "
             "checklist, accuracy when none has).")
    _add_judge_arguments(parser)
    add("--pricing-file", default=None, metavar="FILE",
        help="v0.6.0: JSON file with the token prices of every model, and of the judge, keyed by model name.")
    add("--max-cost", type=float, default=None, metavar="AMOUNT",
        help="v0.6.0: Start nothing if all models and the judge together could cost more than this, and stop "
             "before they would spend more. Needs prices.")
    add("--yes", action="store_true", help=YES_HELP)
    add("--dry-run", action="store_true",
        help="v0.6.0: Show the plan and stop. Nothing is sent and no file is written.")
    add("--repetitions", type=_positive_int, default=1,
        help="v0.6.0: How often each model gets each task (default: 1). More tasks teach more than more repetitions.")
    add("--temperature", type=float, default=None, help="v0.6.0: Generation temperature for every model (default: 0).")
    add("--max-tokens", type=_positive_int, default=None,
        help="v0.6.0: Longest reply of every model, in tokens (default: 2048). Longer replies are cut off.")
    add("--system-prompt-file", default=None, metavar="FILE",
        help="v0.6.0: UTF-8 file with a system prompt for every model (openai_compatible, anthropic and gemini only).")
    add("--endpoint", default=None, metavar="URL",
        help="v0.6.0: Endpoint of the models, if they all use one provider. openai=NAME goes to OpenAI itself "
             "without it, and openai_compatible=NAME to a server on this computer.")
    add("--api-key-env", default=None, metavar="NAME",
        help="v0.6.0: Environment variable with the models' API key, if they all use one provider. The key itself is "
             "never stored.")
    add("--concurrency", type=_positive_int, default=1, help="v0.6.0: Requests at the same time (default: 1).")
    add("--max-requests-per-minute", type=float, default=None, help="v0.6.0: Limit on the requests to each model.")
    add("--timeout", type=float, default=None, help="v0.6.0: Seconds to wait for a reply (default: 30). "
        "The judge gets as long, and never less than 30.")
    add("--generation-seed", type=int, default=None,
        help="v0.6.0: Seed sent to models that accept one (repetition i uses seed + i).")
    add("--fresh", "--no-cache", dest="fresh", action="store_true",
        help="v0.6.0: Ask every model again. Without it, complete stored answers to exactly the same test are used, "
             "and answers in the cache aren't asked for again. With --looks, it starts a new test.")
    add("--cache-dir", default=None, help="v0.6.0: Directory of the answer cache (default: .openbench_cache).")
    add("--experiments-dir", default=None, help="v0.6.0: Directory for the stored runs (default: experiments).")
    add("--alpha", type=float, default=0.05, help="v0.6.0: Error rate of the verdict's tests (default: 0.05).")
    add("--resamples", type=int, default=10_000,
        help="v0.6.0: Bootstrap resamples for the verdict's intervals (default: 10000).")
    add("--seed", type=int, default=0, help="v0.6.0: Seed for the resampling (default: 0).")
    add("--output", default=None, help="v0.6.0: Write the whole report to this file. Without it, the result is printed in a few lines.")
    add("--overwrite", action="store_true", help=OVERWRITE_HELP)
    add("--format", choices=["markdown", "json", "html"], default=None,
        help="v0.6.0: Format of the report. Default: chosen from the --output extension. Without --output, the whole "
             "report is printed in this format. With --dry-run, json gives the plan as data.")


def _variants(values: list[list[str]] | None) -> list[tuple[str | None, dict[str, Any]]]:
    """Read every ``--variant NAME SETTING=VALUE ...``. Without any, one without a name."""
    from openbench.adapters.base import REASONING_EFFORTS
    from openbench.exceptions import ConfigurationError
    from openbench.lineage import validate_variant

    variants: list[tuple[str | None, dict[str, Any]]] = []
    for name, *pairs in values or []:
        validate_variant(name)
        settings: dict[str, Any] = {}
        for pair in pairs:
            setting, equals, value = pair.partition("=")
            if setting not in _VARIANT_SETTINGS or not equals:
                raise ConfigurationError(
                    f"--variant {name}: {pair!r} isn't a setting. Write SETTING=VALUE, with one of "
                    f"{', '.join(_VARIANT_SETTINGS)}."
                )
            if setting in settings:
                raise ConfigurationError(f"--variant {name} sets {setting} twice")
            settings[setting] = value
        try:
            if "temperature" in settings:
                settings["temperature"] = float(settings["temperature"])
            if "max-tokens" in settings:
                settings["max-tokens"] = int(settings["max-tokens"])
        except ValueError:
            raise ConfigurationError(f"--variant {name}: temperature and max-tokens take a number.") from None
        if settings.get("max-tokens", 1) < 1:
            raise ConfigurationError(f"--variant {name}: max-tokens must be 1 or more.")
        if settings.get("reasoning-effort", "low") not in REASONING_EFFORTS:
            raise ConfigurationError(f"--variant {name}: reasoning-effort is one of {', '.join(REASONING_EFFORTS)}.")
        variants.append((name, settings))
    return variants or [(None, {})]


def _models(args: argparse.Namespace) -> list[PickModel]:
    """Make the provider of every model. Nothing is sent."""
    from openbench.adapters import PROVIDER_REGISTRY, GenerationConfig
    from openbench.adapters.base import ROOM_TO_THINK
    from openbench.cli import (
        _SYSTEM_PROMPT_PROVIDERS,
        _instantiate_provider_from_args_or_profile,
        _read_system_prompt_file,
    )
    from openbench.exceptions import ConfigurationError
    from openbench.judging import (
        endpoint_for,
        key_variable_for,
        parse_judge_model,
        takes_key_variable,
    )
    from openbench.performance import load_pricing_file
    from openbench.pick import PickModel

    variants = _variants(args.variant)
    temperatures = {"--temperature": args.temperature}
    temperatures.update({f"--variant {name}: temperature": settings.get("temperature") for name, settings in variants})
    for option, value in temperatures.items():
        if value is not None and not (math.isfinite(value) and value >= 0):
            raise ConfigurationError(f"{option} must be a finite number, 0 or more.")
    named = []
    for value in args.models:
        provider, name = parse_judge_model(value, option="--models")
        provider = provider or args.provider
        if not provider:
            raise ConfigurationError(
                f"which provider has the model {name!r}? Write PROVIDER={name}, or name one provider for all with "
                "--provider."
            )
        named.append((provider.strip().lower(), name))
    providers = {
        getattr(PROVIDER_REGISTRY.get(provider), "provider_name", provider) for provider, _ in named
    }
    if len(providers) > 1 and (args.endpoint or args.api_key_env):
        raise ConfigurationError(
            "--endpoint and --api-key-env are for models of one provider, and these use "
            f"{', '.join(sorted(providers))}. A key must never go to a provider it doesn't belong to."
        )
    prompts = {name: settings.get("system-prompt-file", args.system_prompt_file) for name, settings in variants}
    without = sorted(providers - _SYSTEM_PROMPT_PROVIDERS)
    if without and any(path is not None for path in prompts.values()):
        raise ConfigurationError(
            f"a system prompt file doesn't work with {', '.join(without)}, and every model has to get the same "
            "instructions. Put them in the tasks instead."
        )

    defaults = GenerationConfig()
    addresses = {endpoint_for(provider, args.endpoint) for provider, _ in named}
    if args.api_key_env and len(addresses) > 1:
        raise ConfigurationError(
            "--api-key-env names one key, and these models are not all in one place: openai=NAME is at OpenAI, and "
            "openai_compatible=NAME is a server on this computer. A key must only go where it belongs. Leave the "
            "option out if both take the key in OPENAI_API_KEY, or if the server needs none. If each model needs "
            "its own key, list the models in a test file for `openbench suite run`, with an api_key_env for each."
        )
    models = []
    for provider, name in named:
        endpoint = endpoint_for(provider, args.endpoint)
        account: dict[str, Any] = {}
        if takes_key_variable(provider):
            # Also when it is None: without it, the adapter would send its usual key anywhere.
            account["api_key_env"] = key_variable_for(provider, endpoint, args.api_key_env)
        elif args.api_key_env:
            account["api_key_env"] = args.api_key_env
        for variant, settings in variants:
            temperature = settings.get("temperature", args.temperature)
            generation = GenerationConfig(
                temperature=defaults.temperature if temperature is None else temperature,
                max_tokens=settings.get("max-tokens") or args.max_tokens or ROOM_TO_THINK,
                reasoning_effort=settings.get("reasoning-effort"),
            )
            own = dict(account)
            if prompts[variant] is not None:
                own["system_prompt"] = _read_system_prompt_file(prompts[variant])
            adapter = _instantiate_provider_from_args_or_profile(
                provider_name=provider, model_name=name, model_version="1.0", endpoint=endpoint,
                gen_cfg=generation, timeout_seconds=_timeout(args), extra_prov_cfg=own,
            )
            pricing = load_pricing_file(args.pricing_file, name) if args.pricing_file is not None else None
            models.append(PickModel(adapter, pricing, variant))
    return models


def _judge_key_variable(args: argparse.Namespace) -> str | None:
    """The variable named for the judge, or for the models if the judge is at the same address."""
    from openbench.judging import endpoint_for, parse_judge_model, same_address

    if args.judge_api_key_env is not None or args.api_key_env is None or args.judge_model is None:
        return args.judge_api_key_env
    judge = parse_judge_model(args.judge_model)[0] or ""
    # `_models` makes sure that this variable is for one address only.
    model = parse_judge_model(args.models[0], option="--models")[0] or args.provider or ""
    together = same_address(endpoint_for(judge, args.judge_endpoint), endpoint_for(model, args.endpoint))
    return args.api_key_env if together else None


def _timeout(args: argparse.Namespace) -> float:
    return 30.0 if args.timeout is None else args.timeout


def _plan(args: argparse.Namespace, manager: ExperimentManager, cache: ResponseCache) -> PickPlan:
    from openbench.cli import _read_system_prompt_file
    from openbench.dataset import DatasetLoader
    from openbench.evaluator import EvaluationConfig
    from openbench.exceptions import ConfigurationError
    from openbench.execution import ExecutionConfig
    from openbench.judging import (
        judge_metrics,
        judge_options,
        pace_with_the_models,
        with_judge,
        with_judge_pace,
    )
    from openbench.pick import choose_metric, plan_pick
    from openbench.pick_looks import plan_with_looks

    dataset = DatasetLoader.load(args.tasks)
    metric, names = choose_metric(dataset, args.metric)
    evaluation = EvaluationConfig(metric_names=names)
    judge_given = [args.judge_model, args.judge_endpoint, args.judge_api_key_env, args.pass_mark, args.judge_max_tokens]
    if judge_metrics(names):
        evaluation = with_judge(
            evaluation, model=args.judge_model, endpoint=args.judge_endpoint, api_key_env=_judge_key_variable(args),
            pass_mark=args.pass_mark, max_tokens=args.judge_max_tokens, pricing_file=args.pricing_file,
        )
        evaluation = with_judge_pace(evaluation, pace_with_the_models(_timeout(args)))
        if not judge_options(evaluation, names[0]).get("model"):
            raise ConfigurationError(
                "a judge model has to mark the checklists. Name it with --judge-model NAME or "
                "--judge-model PROVIDER=NAME, best a model that isn't one of those you compare."
                + (" Or use --metric accuracy, which looks for the sample answers and needs no judge."
                   if all(record.has_reference for record in dataset) else "")
            )
    elif any(value is not None for value in judge_given):
        raise ConfigurationError(
            f"the judge options need tasks with a checklist, and the metric here is {metric}, which uses no judge."
        )
    models = _models(args)
    execution = ExecutionConfig(
        timeout_seconds=_timeout(args), concurrency=args.concurrency, use_cache=not args.fresh and args.looks is None,
        max_requests_per_minute=args.max_requests_per_minute,
    )
    if args.looks is not None:
        plan = plan_with_looks(
            dataset, models, evaluation, metric=metric, looks=args.looks, manager=manager, fresh=args.fresh,
            go_on=args.go_on, gap=args.gap, repetitions=args.repetitions, execution=execution,
            generation_base_seed=args.generation_seed, max_cost=args.max_cost, alpha=args.alpha,
            resamples=args.resamples, analysis_seed=args.seed,
        )
    elif args.go_on:
        raise ConfigurationError("--go-on finishes a test with --looks. Without --looks, the same command goes on by itself.")
    else:
        plan = plan_pick(
            dataset, models, evaluation, metric=metric, gap=args.gap, repetitions=args.repetitions,
            execution=execution, generation_base_seed=args.generation_seed, max_cost=args.max_cost, alpha=args.alpha,
            resamples=args.resamples, analysis_seed=args.seed,
            reuse_from=None if args.fresh else manager, cache=cache,
        )
    files = dict.fromkeys(
        settings.get("system-prompt-file", args.system_prompt_file) for _, settings in _variants(args.variant)
    )
    return replace(plan, prompt_files=tuple(
        (str(file), len(_read_system_prompt_file(file))) for file in files if file is not None and plan.requests
    ))


def _check_can_write(path: str | None, *, folder: bool, option: str) -> None:
    """Raise now if a result couldn't be saved later, when it has been paid for."""
    from openbench.exceptions import ConfigurationError
    from openbench.security import validate_safe_output_path

    if not path:
        return
    target = validate_safe_output_path(path)
    if target.exists() and target.is_dir() != folder:
        raise ConfigurationError(f"{option} {path} is a {'file' if folder else 'folder'}.")
    existing = target.absolute()
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if existing != target.absolute() and not existing.is_dir():
        raise ConfigurationError(f"{option} {path} can't be made, because {existing} is a file.")
    if not os.access(existing, os.W_OK):
        raise ConfigurationError(f"{option} {path} can't be written.")


@contextmanager
def _only_one(folder: Path) -> Iterator[None]:
    """Hold the folder of the stored runs for this command, or raise :class:`FileLockTimeoutError` (v0.6.1).

    Two at once would each ask, and pay, for the same answers. The computer itself takes the lock away
    when a program ends, also after a crash, so the file that stays behind stops nobody.
    """
    lock = FileLock(folder / _LOCK, timeout_seconds=0)
    try:
        lock.acquire()
    except OSError as exc:  # somebody else's file, or a network drive without locks
        _tell(f"Note: nothing stops a second pick in {folder}, because it can't be locked ({exc.strerror or exc}).")
    try:
        yield
    finally:
        lock.release()


def _is_running(folder: Path) -> bool:
    if not (folder / _LOCK).exists():
        return False
    try:
        with FileLock(folder / _LOCK, timeout_seconds=0):
            return False
    except FileLockTimeoutError:
        return True
    except (OpenBenchError, OSError):
        return False


def _running(folder: Path) -> str:
    return (
        f"Error: another pick is running in {folder}. Two at once would ask and pay for the same answers twice.\n"
        "No task was sent. Wait until it is done and use the same command again: it takes the answers that are stored. "
        "To run a different test now, give it a folder of its own with --experiments-dir."
    )


def _verdict_command(args: argparse.Namespace, plan: PickPlan, result: PickResult, runs: list[str]) -> str:
    """The command that makes the same verdict again from the stored runs."""
    from openbench.shell import command_line

    repriced = result.report is not None and "repriced" in result.report
    words = ["openbench", "verdict", "--runs", *runs, "--gap", str(args.gap), "--metric", plan.metric]
    for option, value, default in (
        ("--alpha", args.alpha, 0.05), ("--resamples", args.resamples, 10_000), ("--seed", args.seed, 0),
        ("--experiments-dir", args.experiments_dir, None),
        ("--pricing-file", args.pricing_file if repriced else None, None),
    ):
        if value != default:
            words += [option, str(value)]
    return command_line(words)


def _tell(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def missing_marks_command(
    manager: ExperimentManager, identifier: str, *, marks: bool = True, api_key_env: str | None = None,
    judge_api_key_env: str | None = None, experiments_dir: str | None = None,
) -> str | None:
    """The ``runs resume`` command for a stored run, with the names that the caller knows filled in."""
    from openbench.missing_marks import resume_command
    from openbench.shell import command_line

    command = resume_command(manager, identifier, marks=marks)
    for option, value, unknown in (
        ("--api-key-env", api_key_env, "NAME"),
        ("--judge-api-key-env", judge_api_key_env, "NAME"), ("--experiments-dir", experiments_dir, "FOLDER"),
    ):
        if command is not None and value is not None:
            command = command.replace(f"{option} {unknown}", command_line([option, str(value)]))
    return command


def _summary(
    args: argparse.Namespace, plan: PickPlan, result: PickResult, manager: ExperimentManager | None = None,
    not_stored: bool = False,
) -> list[str]:
    """What is worth knowing beside the verdict itself."""
    from openbench.cache import ResponseCache
    from openbench.cli import _resume_options
    from openbench.commands._missing_marks import other_marks_lines
    from openbench.exceptions import NoRoomForAnswerError
    from openbench.missing_marks import asking_again_can_help, only_out_of_room, what_to_fill_in
    from openbench.shell import command_line

    lines = list(result.problems)
    lines += list(dict.fromkeys(
        w["message"] for w in (result.report or {}).get("warnings") or []
        if w.get("code") in ("empty_answers_asked_again", "halves_stored_as_answers")
    ))
    unfinished = [run for run in result.runs if not run.is_complete and run.error != "not asked"]
    if unfinished:
        lines.append("Not complete: " + ", ".join(
            f"{run.label} ({run.how_far})" for run in unfinished
        ))
    cut = next((run for run in result.runs if run.cut_short), None)
    if plan.looks is not None:
        report = result.report or {}
        open_gaps = (report.get("missing") or {}).get("could_change_result")
        if not (report.get("looks") or {}).get("finished") or open_gaps:
            lines.append(_GO_ON_LOOKS.format(" without --fresh" if args.fresh else "")
                         + (" Its limit also counts what was used so far." if cut else ""))
        if result.report is not None:
            lines.append("The whole report, without asking a model again:" if not args.output and not args.format else
                         "To make this verdict again without asking a model:")
            page = " --output verdict.html" if not args.output and not args.format else ""
            lines.append(f"  {_verdict_command(args, plan, result, result.compared)}{page}")
        return lines
    if not result.is_complete and not args.fresh:
        out_of_room = [
            run.label for run in unfinished
            if manager is not None and run.identifier is not None and only_out_of_room(manager, run.identifier)
        ]
        again = (
            f"{' and '.join(out_of_room)} used up the limit of output tokens before some answers began. The same command would only "
            "pay for that again. Use a higher --max-tokens: every model is then asked again, with the same limit for all."
            if out_of_room and len(out_of_room) == len(unfinished) else
            "The same command asks again for what is missing and for the answers that couldn't be kept in the cache."
            if not_stored and plan.repetitions == 1 else
            "No model gave an answer. The same command asks for all of them again."
            if not any(run.answered for run in result.runs) else
            "Answers are kept in the cache, so the same command asks only for those that are missing."
            if plan.repetitions == 1 else "The same command asks only the models that aren't complete."
        )
        if any(run.judge_failed for run in result.runs):
            again += " It asks the judge again too" + (
                ", which helps only with a higher --judge-max-tokens."
                if any(NoRoomForAnswerError.START in problem for problem in result.problems) else "."
            )
        lines.append(again + (" Its limit then counts from 0 again." if cut else ""))
    # A setting that may hold a secret isn't stored in full: no cache for that model, and no resume.
    secret = {
        m.model.label for m in plan.models if ResponseCache.uncacheable_settings(m.model.provider.inference_config)
    }
    from_scratch = [run.label for run in unfinished if run.label in secret]
    if from_scratch and plan.repetitions == 1 and not args.fresh:
        lines.append(f"That doesn't hold for {', '.join(from_scratch)}: a setting there looks like a password or key, "
                     "so no answers are kept, and all are asked for again.")
    if cut is not None and cut.label not in secret and (args.fresh or plan.repetitions > 1):
        folder = _resume_options(
            key=args.api_key_env, judge_key=_judge_key_variable(args), cache_dir=args.cache_dir, experiments_dir=args.experiments_dir
        )
        lines.append(f"To finish {cut.label} without asking for its answers again, with a limit that includes what was used:")
        resume = ["openbench", "runs", "resume", str(cut.identifier), *folder, "--max-cost", "LIMIT"]
        lines.append(f"  {command_line(resume)}")
    # The same command asks a failed judge again by itself, unless the answers aren't in the cache.
    lacking = [] if manager is None else [
        (run, command) for run in result.runs
        if run.unmarked and run.identifier is not None and run is not cut
        and (run.is_complete or args.fresh or plan.repetitions > 1 or run.label in secret)
        and (command := missing_marks_command(
            manager, run.identifier, marks=run.answered == run.expected, api_key_env=args.api_key_env,
            judge_api_key_env=_judge_key_variable(args), experiments_dir=args.experiments_dir,
        )) is not None
    ]
    repeats = [run for run, _ in lacking if not run.judge_failed and run.answered == run.expected
               and not asking_again_can_help(manager, str(run.identifier))]
    if repeats:  # the judge replied, and would only say the same again
        lacking = [(run, command) for run, command in lacking if run not in repeats]
        stored = [str(run.identifier) for run in result.runs if run.identifier is not None]
        kept = not (args.fresh or plan.repetitions > 1 or secret)  # whether the cache has all answers
        lines += other_marks_lines(stored, args.experiments_dir, another=(
            "To let another judge mark all answers, use the same command with another --judge-model." if kept else None
        ))
    if lacking:
        failed = any(run.judge_failed for run, _ in lacking)
        count = sum(run.unmarked for run, _ in lacking)
        lines.append("To go on without paying for these answers again, use this once the judge works:" if failed else
                     f"To ask the judge again, only for the missing mark{'s' if count > 1 else ''} ({count}):")
        lines += [f"  {command}" for _, command in lacking]
        lines += [f"  {text}" for text in what_to_fill_in([command for _, command in lacking])]
        if failed:
            lines.append(f"Then use the same command{' without --fresh' if args.fresh else ''}.")
    if len(result.compared) >= 2:
        lines.append("The whole report, without asking a model again:" if not args.output and not args.format else
                     "To make this verdict again without asking a model:")
        page = " --output verdict.html" if not args.output and not args.format else ""
        lines.append(f"  {_verdict_command(args, plan, result, result.compared)}{page}")
        whole = [run.identifier for run in result.runs if run.is_complete and run.identifier is not None]
        if 2 <= len(whole) < len(result.compared):
            lines.append("To compare only the models that answered everything:")
            lines.append(f"  {_verdict_command(args, plan, result, whole)}")
    return lines


def _how_to_go_on(args: argparse.Namespace, plan: PickPlan, result: PickResult) -> list[str]:
    """After Ctrl+C: what is stored, and what to type to go on."""
    from openbench.cli import _resume_options
    from openbench.shell import command_line

    lines = [f"Stopped. What is stored: {', '.join(f'{run.label} ({run.how_far})' for run in result.runs)}."]
    if plan.looks is not None:
        return [*lines, _GO_ON_LOOKS.format(" without --fresh" if args.fresh else "")]
    part = next((run for run in result.runs if run.identifier and run.answered and not run.is_complete), None)
    if part is not None and (args.fresh or plan.repetitions > 1):
        # The cache has no use for these answers, so the stopped run itself has to be finished.
        folder = _resume_options(
            key=args.api_key_env, judge_key=_judge_key_variable(args), cache_dir=args.cache_dir, experiments_dir=args.experiments_dir
        )
        resume = command_line(["openbench", "runs", "resume", str(part.identifier), *folder])
        same = "the same command without --fresh" if args.fresh else "the same command"
        lines.append(f"To go on without paying for them again: {resume}, and then {same}")
    elif args.fresh:
        lines.append("To go on without paying for them again, use the same command without --fresh.")
    else:
        lines.append("To go on without paying for them again, use the same command.")
    return lines


def handle(args: argparse.Namespace) -> int:
    from openbench.cache import ResponseCache
    from openbench.cli import _format_from_output_extension
    from openbench.confirm import go_on
    from openbench.exceptions import ConfigurationError
    from openbench.experiments import ExperimentManager
    from openbench.interrupt import EXIT_CODE, finish_on_ctrl_c
    from openbench.output_file import check_output, write_or_print
    from openbench.pick import refused_keys, run_pick
    from openbench.pick_looks import LookTestStillOpenError
    from openbench.report_verdict import FORMATS, render_verdict, result_in_short
    from openbench.security import sanitize_error_message

    if args.gap is None and not args.dry_run:
        print(f"Error: {_WHAT_A_GAP_IS}", file=sys.stderr)
        return 2
    prompts = [settings for variant in args.variant or [] for settings in variant[1:]]
    reads = [args.tasks, args.pricing_file, args.system_prompt_file,
             *(text.partition("=")[2] for text in prompts if text.startswith("system-prompt-file="))]
    try:
        check_output(args.output, _MADE_BY, overwrite=args.overwrite, protected=reads)
        _check_can_write(args.experiments_dir, folder=True, option="--experiments-dir")
        manager = ExperimentManager(experiments_root=args.experiments_dir)
        cache = ResponseCache(cache_dir=args.cache_dir, enabled=not args.fresh)
        plan = _plan(args, manager, cache)
    except LookTestStillOpenError as exc:
        if _is_running(manager.root):
            print(_running(manager.root), file=sys.stderr)
            return 2
        print(f"Error: {exc}", file=sys.stderr)
        print("Nothing was sent. If it isn't running any more, finish it with the same command and --go-on. To start "
              "a new test instead, use --fresh.", file=sys.stderr)
        return 2
    except (OpenBenchError, ValueError, OSError) as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 2

    if args.dry_run:
        if args.format == "json":
            print(json.dumps(plan.to_dict(), indent=2))
            return 0
        print("\n".join(plan.lines()))
        for blocker in plan.blockers():
            print(f"A real run would stop here: {blocker}")
        print("Nothing was sent." + (" Judge replies that are already in the cache cost nothing, so the judge may cost "
                                     "less." if plan.judge_calls else ""))
        return 0

    _tell("\n".join(plan.lines()))
    blockers = plan.blockers()
    if blockers:
        for blocker in blockers:
            print(f"Error: {blocker}", file=sys.stderr)
        print("Nothing was sent.", file=sys.stderr)
        return 2
    if _is_running(manager.root):
        print(_running(manager.root), file=sys.stderr)
        return 2
    if not go_on(plan, yes=args.yes):
        return 2
    refused = refused_keys(plan)
    if refused:
        for sentence in refused:
            print(f"Error: {sentence}", file=sys.stderr)
        print("No task was sent.", file=sys.stderr)
        return 2

    try:
        with _only_one(manager.root), finish_on_ctrl_c():
            result = run_pick(plan, manager, cache=cache, on_progress=_tell)
    except FileLockTimeoutError:  # started in another window since the look above
        print(_running(manager.root), file=sys.stderr)
        return 2
    except ConfigurationError as exc:
        if plan.looks is None:
            raise
        # Another window was faster.
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 2
    if result.interrupted:
        for line in _how_to_go_on(args, plan, result):
            _tell(line)
        return EXIT_CODE
    for line in _summary(args, plan, result, manager, cache.not_stored):
        _tell(line)
    if result.report is not None:
        if args.output or args.format:
            report_format = args.format or _format_from_output_extension(args.output, FORMATS)
            write_or_print(
                render_verdict(result.report, report_format), args.output, _MADE_BY, label=f"Verdict ({report_format})",
                overwrite=args.overwrite, protected=reads,
            )
        if args.output or not args.format:
            print(result_in_short(result.report))
            if any(run["is_mock_provider"] for run in result.report["runs"]):
                print("This is test data: the mock provider isn't a real model, so the result means nothing.")
    return 0 if result.is_complete else 1
