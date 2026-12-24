"""``openbench init``: write a first test, with example tasks or with the user's questions (v0.6.0)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections.abc import Sequence
from os.path import commonprefix
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from openbench.questions import SPLITS

if TYPE_CHECKING:
    from openbench.questions import Questions
    from openbench.suite import Suite

NAME = "init"
_MOCK = "mock"
#: With fewer tasks even a model that wins every one of them could have been lucky.
_FEW = 6


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Write a small test that runs right away: three example tasks, or a task for each of "
             "your questions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Write my_tasks/ (three example tasks as text files) and my_test.json (which models get them, and how\n"
            "answers are scored). Without options the test uses the mock provider: no key, no cost, no real model.\n"
            "With --from, the tasks are your own questions, and one checklist says what a good answer does.\n"
            "Nothing is sent, and a file that exists is never replaced."
        ),
        epilog=(
            "examples:\n"
            "  openbench init\n"
            "  openbench init --from questions.txt\n"
            "  openbench init --provider ollama --model llama3.2:3b qwen2.5:7b"
        ),
    )
    add = parser.add_argument
    add("--dir", default=".", metavar="DIR", help="v0.6.0: Folder to write into (default: the current folder).")
    add("--from", default=None, metavar="FILE", dest="questions_file",
        help="v0.6.0: Make the tasks from this file of questions: a text file, or a CSV file with a column 'question'. "
             "Shows what was read before it writes.")
    add("--split", choices=SPLITS, default=None,
        help="v0.6.0: How the questions in a text file are told apart, if the guess is wrong: every line is one, or "
             "there is an empty line between them.")
    add("--yes", action="store_true", help="v0.6.0: Write the tasks from --from without asking first.")
    add("--provider", default=None,
        help="v0.6.0: Provider of the models that name none (default: mock, which stands in for a real model).")
    add("--model", "--models", nargs="+", default=None, metavar="[PROVIDER=]NAME", dest="models",
        help="v0.6.0: The two or more models to compare. A NAME alone uses --provider.")
    add("--endpoint", default=None, metavar="URL",
        help="v0.6.0: Address of the models, if they all use one provider. openai=NAME goes to OpenAI itself without "
             "it, and openai_compatible=NAME to a server on this computer.")
    add("--api-key-env", default=None, metavar="NAME", dest="env_var_name",
        help="v0.6.0: Name of the environment variable with the models' API key, if they all use one provider. Never "
             "the key itself.")
    add("--judge-model", default=None, metavar="[PROVIDER=]NAME",
        help="v0.6.0: A model that marks the answers by checklist. Needed with --from and --model. A NAME alone uses "
             "--provider.")
    add("--judge-endpoint", default=None, metavar="URL",
        help="v0.6.0: Address of the judge (default: that of the models, if it has the same provider. "
             "openai=NAME goes to OpenAI itself).")
    add("--judge-api-key-env", default=None, metavar="NAME",
        help="v0.6.0: Name of the environment variable with the judge's API key.")


def handle(args: argparse.Namespace) -> int:
    from openbench.exceptions import ConfigurationError, OpenBenchError
    from openbench.questions import read_questions
    from openbench.security import sanitize_error_message
    from openbench.starter import check_starter, starter_suite, write_starter

    questions: Questions | None = None
    try:
        if args.questions_file is not None:
            questions = read_questions(args.questions_file, args.split)
        elif args.split is not None:
            raise ConfigurationError("--split goes with --from FILE.")
        models = _models(args)
        judge = _judge(args, models)
        data = None
        if questions is None or args.models is not None:
            data = starter_suite(models, api_key_env=args.env_var_name, judge=judge)
        texts = questions.texts if questions else None
        suite = check_starter(args.dir, data, texts)
        if questions is not None:
            _show(questions, args.questions_file)
            if not args.yes and not _agreed(len(questions.texts)):
                print("Nothing was written.")
                return 1
        write_starter(args.dir, data, texts)
    except (OpenBenchError, ValueError, OSError) as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 2
    _tell_what_is_there(args, suite, questions)
    return 0


def _same_start(texts: Sequence[str]) -> int:
    """How many characters to leave out, because every text begins with them. They would hide what differs."""
    if len(set(texts)) < 2:
        return 0
    same = commonprefix(texts)
    start = same.rfind("\n") + 1
    in_the_line = same[start:]
    return start + (in_the_line.rfind(" ") + 1 if len(in_the_line) >= 40 else 0)


def _show(questions: Questions, file: str) -> None:
    """Show what was read, so that a wrong guess is seen before anything is written."""
    from openbench.starter import question_ids

    count = len(questions.texts)
    print(f"{count} question{'' if count == 1 else 's'} read from {file}, {questions.how}:")
    texts = [text.strip() for text in questions.texts]
    start = _same_start(texts)
    if start:
        same = " ".join(texts[0][:start].split())
        print(f"They all begin with: {same if len(same) <= 80 else same[:77] + '...'}")
        print("What comes after that:")
    rows = []
    for name, text in zip(question_ids(count), texts, strict=True):
        first, *more = text[start:].strip().split("\n")
        first = first if len(first) <= 80 else first[:77] + "..."
        rows.append(f"  {name}  {first}" + (f"  (and {len(more)} more line{'' if len(more) == 1 else 's'})" if more else ""))
    if count > 30:
        rows[20:-5] = [f"  ... {count - 25} more ..."]
    print("\n".join(rows))
    for note in questions.notes:
        print(note)
    print()


def _agreed(count: int) -> bool:
    """Ask a person at a terminal. In a script there is nobody to ask, and nothing is replaced anyway."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return True
    try:
        return input(f"Write {count} task{'' if count == 1 else 's'}? (y/n) ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _tell_what_is_there(args: argparse.Namespace, suite: Suite | None, questions: Questions | None) -> None:
    from openbench.starter import SUITE_NAME, TASKS, TASKS_NAME

    folder = Path(args.dir)
    test_file, readme = _shown(folder / SUITE_NAME), folder / TASKS_NAME / "README.md"
    count = len(questions.texts) if questions else len(TASKS)
    print("Written:")
    if questions is None:
        print(f"  {folder / TASKS_NAME}  {count} example tasks as text files, and a README")
    else:
        print(f"  {folder / TASKS_NAME}  {count} task{'' if count == 1 else 's'} as text files, one checklist for all "
              "of them, and a README")
    providers: list[str] = []
    if suite is not None:
        print(f"  {folder / SUITE_NAME}  the test: {' against '.join(model.label for model in suite.models)}")
        providers = sorted({model.provider for model in suite.models})
        print()
        print("Checks on this computer (nothing is sent):")
        lines = [
            line for model in suite.models
            for line in _checks(
                f"the model {model.model}", model.provider, model.endpoint, model.api_key_env, option="--api-key-env"
            )
        ]
        if suite.judge:
            judge = suite.judge
            lines += _checks(
                f"the judge {judge['model']}", judge["provider"], judge.get("endpoint"), judge.get("api_key_env"),
                option="--judge-api-key-env",
            )
        for line in dict.fromkeys(lines):
            print(f"  {line}")
    print()
    if questions is not None:
        _next_steps_for_questions(folder / TASKS_NAME, readme, test_file if suite is not None else None, count)
    elif providers == [_MOCK] and suite is not None and not suite.judge:
        print("Run it now. It needs no key and costs nothing:")
        print(f"  openbench suite run {test_file}")
        print()
        print("No real model is asked yet: the mock provider copies the sample answers, so its result means nothing.")
        print(f"To compare real models, follow \"Use real models\" in {readme}")
    else:
        print("See what would be sent, and to whom. This sends nothing:")
        print(f"  openbench suite run {test_file} --dry-run")
        print()
        print("The same command without --dry-run asks the models. Hosted models can cost money.")
        print(f"How to go on from there: {readme}")


def _next_steps_for_questions(tasks: Path, readme: Path, test_file: str | None, count: int) -> None:
    from openbench.taskfolder import SHARED_NAME

    print(f"1. Open {tasks / (SHARED_NAME + '.checklist.md')} and say what a good answer does. The lines in it are only a "
          "start.")
    print("2. See what was read, with the marks:")
    print(f"     openbench validate-dataset {_shown(tasks)}")
    if test_file is None:
        print(f"3. Choose the models. {readme} shows how, step by step.")
    else:
        print("3. See what would be sent, and to whom. This sends nothing:")
        print(f"     openbench suite run {test_file} --dry-run")
        print("   Without --dry-run it asks the models. Hosted models can cost money.")
    if count < _FEW:
        print()
        print(f"{count} task{' is' if count == 1 else 's are'} too few to tell two models apart. It takes at least {_FEW}, "
              "and usually many more.")


def _models(args: argparse.Namespace) -> list[tuple[str, str, str | None]]:
    """Provider, name and address of every model."""
    from openbench.exceptions import ConfigurationError
    from openbench.judging import endpoint_for, parse_judge_model
    from openbench.shell import command_line
    from openbench.suite import _provider_name

    if args.provider:
        mock = _provider_name(args.provider.strip(), "--provider") == _MOCK  # an unknown name stops here
    if args.models is None:
        if args.provider and not mock:
            raise ConfigurationError(
                f"name the models to compare too, for example: --provider {args.provider} --model MODEL-A MODEL-B"
            )
        if args.endpoint or args.env_var_name:
            raise ConfigurationError("--endpoint and --api-key-env need real models. Name them with --model.")
        return [(_MOCK, "first", None), (_MOCK, "second", None)]
    models = []
    for value in args.models:
        provider, name = parse_judge_model(value, option="--model")
        provider = provider or (args.provider or "").strip()
        if not provider:
            raise ConfigurationError(f"which provider has the model {name!r}? Add --provider, or write PROVIDER={name}.")
        models.append((_provider_name(provider, "--model"), name, endpoint_for(provider, args.endpoint)))
    if len(models) < 2:
        provider, name, endpoint = models[0]
        address = ["--endpoint", endpoint] if endpoint else []
        alone = ["openbench", "run", "--dataset", "my_tasks/", "--provider", provider, "--model", name, *address,
                 "--metrics", "accuracy"]
        raise ConfigurationError(
            f"a test compares two or more models, and only {name!r} was named. Name another one after it. To "
            f"try one model alone, run `openbench init` and then: {command_line(alone)}"
        )
    if (args.endpoint or args.env_var_name) and len({(provider, endpoint) for provider, _, endpoint in models}) > 1:
        raise ConfigurationError(
            "--endpoint and --api-key-env are for models of one provider at one address, and a key must never go to a "
            "provider it doesn't belong to. Leave them out and add them to each model in the file."
        )
    return models


def _judge(args: argparse.Namespace, models: list[tuple[str, str, str | None]]) -> dict[str, str] | None:
    from openbench.exceptions import ConfigurationError
    from openbench.judging import endpoint_for, parse_judge_model, same_address
    from openbench.suite import _provider_name

    if args.judge_model is None:
        if args.judge_endpoint or args.judge_api_key_env:
            raise ConfigurationError("--judge-endpoint and --judge-api-key-env need --judge-model.")
        if args.questions_file is not None and args.models is not None:
            raise ConfigurationError(
                "your questions have no sample answers to compare with, so a judge model has to mark the answers by "
                "your checklist. Name one with --judge-model PROVIDER=NAME, best a model that isn't one of those you "
                "compare. Or leave out --model: the tasks are then written without a test file, and their README "
                "shows how to go on."
            )
        return None
    if args.models is None:
        raise ConfigurationError("--judge-model needs the models to compare too. Name them with --model.")
    provider, name = parse_judge_model(args.judge_model)
    if not (provider or args.provider):
        raise ConfigurationError(f"which provider has the judge {name!r}? Write --judge-model PROVIDER={name}.")
    word = (provider or args.provider).strip()
    judge = {"provider": _provider_name(word, "--judge-model"), "model": name}
    # openai=NAME is OpenAI itself, also when the models are somewhere else.
    endpoint, key = endpoint_for(provider or "", args.judge_endpoint), args.judge_api_key_env
    same_provider = {place for place, _, _ in models} == {judge["provider"]}
    if endpoint is None:
        endpoint = endpoint_for(word, args.endpoint if same_provider else None)
    theirs = models[0][2]  # one variable is for one address, so with a variable all models are there
    if key is None and same_provider and (endpoint == theirs or same_address(endpoint, theirs)):
        key = args.env_var_name
    if endpoint is not None:
        judge["endpoint"] = endpoint
    if key is not None:
        judge["api_key_env"] = key
    return judge


def _checks(who: str, provider: str, endpoint: str | None, given: str | None, *, option: str) -> list[str]:
    """What ``openbench doctor --provider NAME`` finds, without what doesn't matter for this test."""
    from openbench.cli import _handle_doctor
    from openbench.judging import key_variable_for, no_key_note

    variable = key_variable_for(provider, endpoint, given)
    # A server on this computer usually takes requests without a key, so a missing one is no news there.
    address = endpoint or ("http://localhost" if provider == "openai_compatible" else "")
    here = urlsplit(address).hostname in ("localhost", "127.0.0.1", "::1")
    needed = {"python", "experiments_dir"}
    if variable is not None and (given or not here):
        needed.add("api_key")
    if provider == "huggingface_transformers":
        needed.add("extra:huggingface")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _handle_doctor(argparse.Namespace(provider=provider, env_var_name=variable, format="json"))
    lines = []
    for check in json.loads(out.getvalue())["checks"]:
        if check["name"] not in needed:
            continue
        lines.append(f"[{check['status']}] {check['detail']}")
        if check["fix"]:
            lines.append(f"       fix: {check['fix']}")
    note = no_key_note(who, provider, endpoint, given, option=option)
    return [*lines, f"[note] {note}"] if note else lines


def _shown(path: Path) -> str:
    """A path as it can be pasted into a terminal, on Windows too."""
    from openbench.shell import command_line

    return command_line([path])
