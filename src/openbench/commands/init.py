"""``openbench init``: write a first test that runs, with example tasks (v0.6.0)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

NAME = "init"
_MOCK = "mock"


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Write a small test that runs right away: three example tasks and a file that compares two models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Write my_tasks/ (three example tasks as text files) and my_test.json (which models get them, and how\n"
            "answers are scored). Without options the test uses the mock provider: no key, no cost, no real model.\n"
            "Nothing is sent, and a file that exists is never replaced."
        ),
        epilog=(
            "examples:\n"
            "  openbench init\n"
            "  openbench init --dir support\n"
            "  openbench init --provider ollama --model llama3.2:3b qwen2.5:7b"
        ),
    )
    add = parser.add_argument
    add("--dir", default=".", metavar="DIR", help="v0.6.0: Folder to write into (default: the current folder).")
    add("--provider", default=None,
        help="v0.6.0: Provider of the models that name none (default: mock, which stands in for a real model).")
    add("--model", "--models", nargs="+", default=None, metavar="[PROVIDER=]NAME", dest="models",
        help="v0.6.0: The two or more models to compare. A NAME alone uses --provider.")
    add("--endpoint", default=None, metavar="URL",
        help="v0.6.0: Address of the models, if they all use one provider.")
    add("--api-key-env", default=None, metavar="NAME", dest="env_var_name",
        help="v0.6.0: Name of the environment variable with the models' API key, if they all use one provider. Never "
             "the key itself.")


def handle(args: argparse.Namespace) -> int:
    from openbench.exceptions import OpenBenchError
    from openbench.security import sanitize_error_message
    from openbench.starter import (
        SUITE_NAME,
        TASKS,
        TASKS_NAME,
        check_starter,
        starter_suite,
        write_starter,
    )

    try:
        data = starter_suite(_models(args), endpoint=args.endpoint, api_key_env=args.env_var_name)
        suite = check_starter(data, args.dir)
        write_starter(args.dir, data)
    except (OpenBenchError, ValueError, OSError) as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 2

    folder = Path(args.dir)
    test_file, readme = _shown(folder / SUITE_NAME), folder / TASKS_NAME / "README.md"
    providers = sorted({model.provider for model in suite.models})
    print("Written:")
    print(f"  {folder / TASKS_NAME}  {len(TASKS)} example tasks as text files, and a README")
    print(f"  {folder / SUITE_NAME}  the test: {' against '.join(model.label for model in suite.models)}")
    print()
    print("Checks on this computer (nothing is sent):")
    for line in dict.fromkeys(line for name in providers for line in _checks(name, args)):
        print(f"  {line}")
    print()
    if providers == [_MOCK]:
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
    return 0


def _models(args: argparse.Namespace) -> list[tuple[str, str]]:
    from openbench.exceptions import ConfigurationError
    from openbench.judging import parse_judge_model
    from openbench.suite import _provider_name

    default = args.provider and _provider_name(args.provider.strip(), "--provider")
    if args.models is None:
        if default not in (None, _MOCK):
            raise ConfigurationError(
                f"name the models to compare too, for example: --provider {default} --model MODEL-A MODEL-B"
            )
        if args.endpoint or args.env_var_name:
            raise ConfigurationError("--endpoint and --api-key-env need real models. Name them with --model.")
        return [(_MOCK, "first"), (_MOCK, "second")]
    models = []
    for value in args.models:
        provider, name = parse_judge_model(value, option="--model")
        if not (provider or default):
            raise ConfigurationError(f"which provider has the model {name!r}? Add --provider, or write PROVIDER={name}.")
        models.append((_provider_name(provider, "--model") if provider else str(default), name))
    if len(models) < 2:
        raise ConfigurationError(
            f"a test compares two or more models, and only {models[0][1]!r} was named. Name another one after it. To "
            f"try one model alone, run `openbench init` and then: openbench run --dataset my_tasks/ --provider "
            f"{models[0][0]} --model {models[0][1]} --metrics accuracy"
        )
    if (args.endpoint or args.env_var_name) and len({provider for provider, _ in models}) > 1:
        raise ConfigurationError(
            "--endpoint and --api-key-env are for models of one provider, and a key must never go to a provider it "
            "doesn't belong to. Leave them out and add them to each model in the file."
        )
    return models


def _checks(provider: str, args: argparse.Namespace) -> list[str]:
    """What ``openbench doctor --provider NAME`` finds, without what doesn't matter for this test."""
    from openbench.cli import _handle_doctor

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _handle_doctor(argparse.Namespace(provider=provider, env_var_name=args.env_var_name, format="json"))
    needed = {"python", "experiments_dir"}
    # A server on this computer usually takes requests without a key. Without an address that is what is asked.
    here = urlsplit(args.endpoint or "http://localhost").hostname in ("localhost", "127.0.0.1", "::1")
    if args.env_var_name or provider != "openai_compatible" or not here:
        needed.add("api_key")
    if provider == "huggingface_transformers":
        needed.add("extra:huggingface")
    lines = []
    for check in json.loads(out.getvalue())["checks"]:
        if check["name"] not in needed or (check["name"] == "api_key" and check["status"] == "info"):
            continue
        lines.append(f"[{check['status']}] {check['detail']}")
        if check["fix"]:
            lines.append(f"       fix: {check['fix']}")
    return lines


def _shown(path: Path) -> str:
    """A path as it can be pasted into a terminal, on Windows too."""
    text = str(path)
    return f'"{text}"' if " " in text else text
