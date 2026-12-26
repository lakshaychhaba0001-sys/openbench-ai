"""Press Ctrl+C in a test, from any thread, and see to it that the program notices.

Python handles Ctrl+C in the main thread. If it is pressed just before the main thread starts to
wait for other threads, Python handles it only when that wait is over or another signal comes. A
person gets the answer a moment later. But a test whose requests all wait for the Ctrl+C would
wait until it gives up. So the thread that waits also sends another signal, which does nothing
except wake the main thread.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import monotonic, sleep  # the real ones, also where a test replaces ``time.sleep``

#: Nothing here uses this signal, and a program without a handler for it ignores it. Windows has none.
_WAKE = getattr(signal, "SIGURG", None) if hasattr(signal, "pthread_kill") else None


def press_ctrl_c() -> None:
    if hasattr(signal, "pthread_kill"):  # as from the keyboard: it wakes the main thread
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        signal.raise_signal(signal.SIGINT)


@contextmanager
def main_thread_can_be_woken() -> Iterator[None]:
    """For a fixture: without a handler, the signal of :func:`wait_until` would wake nobody.

    At the end it waits for the requests that a second Ctrl+C left behind. They would write their
    answer into whatever folder is the current one by then, such as the repository.
    """
    earlier = set(threading.enumerate())
    before = signal.signal(_WAKE, lambda number, frame: None) if _WAKE is not None else None
    try:
        yield
    finally:
        for thread in set(threading.enumerate()) - earlier:
            thread.join(30)
        if _WAKE is not None:
            signal.signal(_WAKE, before)


def wait_until(done: Callable[[], bool], *, look_every: float = 0.005, at_most: float = 30) -> None:
    """Wait in a request until ``done()``, and keep the main thread from missing a Ctrl+C meanwhile."""
    until = monotonic() + at_most
    while not done() and monotonic() < until:
        sleep(look_every)
        if _WAKE is not None:
            signal.pthread_kill(threading.main_thread().ident, _WAKE)
