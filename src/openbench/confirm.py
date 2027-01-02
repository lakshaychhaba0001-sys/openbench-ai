"""Ask before a comparison that could surprise someone (v0.6.0). For `pick`, `suite run` and `run`."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openbench.pick import PickPlan

YES_HELP = "v0.6.0: Don't ask \"Go on?\" when the cost isn't known."


RESUME_YES_HELP = (
    "v0.6.1: don't ask \"Go on?\" when the run may be from somebody else. A script needs this only if the tasks aren't "
    "the ones that the run began with, or can't be checked."
)
RUN_YES_HELP = (
    "v0.6.0: don't ask \"Go on?\" when the profile sends a key to an address that isn't the provider's own. Only a "
    "person at a terminal is asked."
)


def go_on(plan: PickPlan, *, yes: bool) -> bool:
    """Whether to start ``plan``. Asks only if someone could be surprised by the bill, or by where a key goes.

    The bill: a model or judge that isn't on this computer has no price, there is no cost limit and a
    person sits at the terminal. A script is never asked about that, so it never waits.

    The key: see :func:`keys_may_go`. Both are one question. Only ``y`` or ``yes`` goes on. After a no,
    this has said that nothing was sent.
    """
    unknown = plan.unknown_costs if plan.max_cost is None else []
    if not yes and unknown and _someone_is_there():
        print(
            f"There is no price for {', '.join(unknown)}, so nobody can say what this will cost. A price list "
            "(--pricing-file) would tell you.",
            file=sys.stderr,
        )
        _tell_keys(plan.keys_to_confirm, "test file")
        return _ask()
    return keys_may_go(plan.keys_to_confirm, "test file", yes=yes)


def keys_may_go(keys: Sequence[str], file: str, *, yes: bool, scripts_too: bool = True) -> bool:
    """Whether the keys may go where a file sends them, when that isn't the provider's own address.

    Each entry of ``keys`` says who gets which key. The person who wrote ``file`` chose both the
    address and the key, and that may not be the person who runs it. So this asks at a terminal,
    whatever the prices say. A script can't answer: it needs ``--yes``, unless ``scripts_too`` is off.
    """
    if yes or not keys:
        return True
    if _someone_is_there():
        _tell_keys(keys, file)
        return _ask()
    if not scripts_too:
        return True
    _tell_keys(keys, file)
    print("Error: a script has to say that this is right, with --yes. Nothing was sent.", file=sys.stderr)
    return False


def run_may_go_on(unsure: str | None, *, yes: bool) -> bool:
    """Whether to resume a run that may be from somebody else, after :class:`RunNotice` said where it sends the tasks.

    ``unsure`` is a sentence about tasks that can't be checked, or ``None`` when they are the ones the run
    began with. Then whoever made the run had them too, so a script goes on. Otherwise it needs ``--yes``,
    because a changed run folder could name any file of this computer (v0.6.1).
    """
    if yes:
        return True
    print(
        "This run may be from somebody else: it wasn't started on this computer, or with a version before 0.6.1. It names "
        "the task file and the addresses above, so check both.", file=sys.stderr,
    )
    if unsure:
        print(unsure, file=sys.stderr)
    if _someone_is_there():
        return _ask()
    if unsure:
        print("Error: a script has to say that this is right, with --yes. Nothing was sent.", file=sys.stderr)
    return not unsure


def _tell_keys(keys: Sequence[str], file: str) -> None:
    if keys:
        print(
            f"The {file} sends a key of yours to an address that isn't the provider's own: {'; '.join(keys)}. "
            "Go on only if you know that address and this is the key for it.",
            file=sys.stderr,
        )


def _someone_is_there() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


def _ask() -> bool:
    print("Go on? (y/n) ", end="", file=sys.stderr, flush=True)
    try:
        answer = sys.stdin.readline()
    except KeyboardInterrupt:
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        return True
    print("" if answer else "\n", end="", file=sys.stderr)
    print("Nothing was sent.", file=sys.stderr)
    return False
