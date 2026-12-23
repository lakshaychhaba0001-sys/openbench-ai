"""Ask before a comparison whose cost nobody knows (v0.6.0). For `pick` and `suite run`."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openbench.pick import PickPlan

YES_HELP = "v0.6.0: Don't ask \"Go on?\" when the cost isn't known."


def go_on(plan: PickPlan, *, yes: bool) -> bool:
    """Whether to start ``plan``. Asks only if someone could be surprised by the bill.

    That is when a model or judge that isn't on this computer has no price, there is no cost limit
    and a person sits at the terminal. A script is never asked, so it never waits. Only ``y`` or
    ``yes`` goes on. After a no, this has said that nothing was sent.
    """
    unknown = plan.unknown_costs
    if yes or plan.max_cost is not None or not unknown or not (sys.stdin.isatty() and sys.stderr.isatty()):
        return True
    print(
        f"There is no price for {', '.join(unknown)}, so nobody can say what this will cost. A price list "
        "(--pricing-file) would tell you.",
        file=sys.stderr,
    )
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
