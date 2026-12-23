"""Commands that live in their own file (v0.6.0).

Add a command by adding one module to this package; ``cli.py`` doesn't change. A module defines:

.. code-block:: python

    NAME = "hello"                       # the word after ``openbench``

    def register(subparsers) -> None:    # add exactly one parser, called NAME, without aliases
        subparsers.add_parser(NAME, help="v0.6.0: Say hello.")

    def handle(args) -> int:             # do the work and return the exit code
        print("hello")
        return 0

Errors raised in ``handle`` are printed by ``openbench.cli.main``, as for every other command.
Every module here is imported each time ``openbench`` starts, so import anything heavy inside
``handle``. Modules whose name starts with ``_`` are helpers, not commands. Only this package is
searched: third-party code is found through ``openbench.plugins`` instead.

``openbench --help`` lists the commands in groups. Give a new one its line in ``_overview.py``;
without it, the command is listed under "other commands".
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Any


def discover() -> list[ModuleType]:
    """Import this package's command modules and return them, sorted by module name."""
    names = sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))
    return [importlib.import_module(f"{__name__}.{name}") for name in names]


def register_all(subparsers: Any) -> None:
    """Add every command module's parser to the ``openbench`` parser.

    A name that is already taken is skipped, so the existing command keeps working.
    ``tests/test_command_modules.py`` fails on such a clash, so that none is released.
    """
    for module in discover():
        if module.NAME not in subparsers.choices:
            module.register(subparsers)


def find(name: str) -> ModuleType | None:
    """Return the command module called ``name``, or None."""
    return next((module for module in discover() if module.NAME == name), None)
