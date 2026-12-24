"""A cost limit that holds while requests are being sent (v0.6.0).

``--max-cost`` is checked twice. Before a run, :mod:`openbench.judging` works out the most that it
can cost. During the run, a :class:`SpendGuard` adds up what was really used. That is needed
because some things aren't in the first number: requests that are tried again, and providers that
write more than they were asked for.

The rule is simple. **Before each request, the most it can cost is set aside. If that doesn't fit
under the limit any more, the request isn't sent.** After the answer, the real cost takes the
place of what was set aside. An attempt that failed is counted at the most it can cost, because a
provider may bill an answer that came too late, and nobody knows its size.

One guard can be shared by several models, their judges and any number of threads::

    guard = SpendGuard(limit=5.0, currency="USD")
    outcome = ExecutionEngine(provider, config, cache, spend_guard=guard).execute_dataset(dataset)
    if guard.stopped:
        print(guard.message())

With ``limit=None`` it only counts, and never stops anything. That is how a command can say what a
run without a limit really cost.

What it can't promise: a provider can bill something that it doesn't report, and the prices are
the ones the user gave.
"""

from __future__ import annotations

import math
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from openbench.exceptions import ConfigurationError, OpenBenchError, ProviderRateLimitError
from openbench.performance import PricingConfig, ceiling_tokens, format_cost_amount

if TYPE_CHECKING:
    from openbench.adapters.base import BaseModelAdapter

#: Amounts are printed with six decimals, so a limit copied from a printed ceiling still holds it.
_TOLERANCE = 1e-6
#: Some servers count an end mark or two on top of the answer. That isn't ignoring the limit.
_EXTRA_OUTPUT_TOKENS = 8
#: Part of the reason when a higher limit wouldn't help: every new request may be too long again.
PAST_MAX_TOKENS = "This provider doesn't keep to max_tokens"


class SpendLimitError(OpenBenchError):
    """A request was not sent, because the cost limit has no room for it."""


def _count(value: Any) -> int | None:
    """A reported token count, or ``None``. Some servers write 0 when they don't count."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1:
        return None
    return int(value)


def _cost(pricing: PricingConfig, prompt_tokens: float, completion_tokens: float) -> float:
    # Not estimate_cost: it rounds each amount, and a thousand rounded amounts can hide money.
    return (
        prompt_tokens / 1000.0 * pricing.prompt_cost_per_1k_tokens
        + completion_tokens / 1000.0 * pricing.completion_cost_per_1k_tokens
    )


def _and(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class Reservation:
    """Money set aside for one request. Close it once: answered, failed or not sent."""

    def __init__(self, guard: SpendGuard, pricing: PricingConfig, prompt_tokens: int, max_tokens: int, label: str) -> None:
        self._guard = guard
        self.pricing = pricing
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.label = label
        self.amount = 0.0
        self.open = False

    def answered(self, token_usage: dict[str, Any] | None) -> None:
        """Count what the answer cost. Without token counts, or with 0, it is the most it can have cost."""
        self._guard._answered(self, token_usage or {})

    def failed(self, error: BaseException | None = None) -> None:
        """Count a failed attempt at the most it can cost, or at 0 if the provider refused it."""
        refused = isinstance(error, ProviderRateLimitError) or getattr(error, "request_refused", False) is True
        self._guard._close(self, 0.0 if refused else self.amount, assumed=not refused, failed=True)

    def not_sent(self) -> None:
        """Give the money back: the request was never made."""
        self._guard._close(self, 0.0)


class SpendGuard:
    """Keeps the running total of one cost limit. Safe to share between threads.

    ``already_spent`` is what earlier work under the same limit used, for example before a run was
    resumed, and ``already_assumed`` the part of it that no provider reported. ``budget_id`` stays
    the same for all runs that share the limit. Without a ``limit`` it only counts.
    """

    def __init__(
        self,
        limit: float | None,
        currency: str = "USD",
        *,
        already_spent: float = 0.0,
        already_assumed: float = 0.0,
        budget_id: str | None = None,
    ) -> None:
        given = 0.0 if limit is None else limit
        for name, value in (("limit", given), ("already_spent", already_spent), ("already_assumed", already_assumed)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ConfigurationError(f"SpendGuard: {name} must be a finite number of 0 or more")
        self.limit = None if limit is None else float(limit)
        self.currency = currency
        self.budget_id = budget_id or f"budget_{uuid.uuid4().hex[:12]}"
        #: Why no more requests are sent, or ``None``.
        self.reason: str | None = None
        self._spent = float(already_spent)
        self._assumed = float(already_assumed)
        self._failed_attempts = 0
        self._reserved = 0.0
        self._in_flight = 0
        #: Tokens that a model's requests took beyond what was set aside: (prompt, output).
        self._beyond: dict[str, tuple[int, int]] = {}
        self._changed = threading.Condition()

    # -- reading ---------------------------------------------------------------------------

    @property
    def spent(self) -> float:
        """Used so far, with failed attempts at the most they can have cost."""
        with self._changed:
            return self._spent

    @property
    def assumed(self) -> float:
        """The part of :attr:`spent` that no provider reported, counted at the most it can be."""
        with self._changed:
            return self._assumed

    @property
    def failed_attempts(self) -> int:
        with self._changed:
            return self._failed_attempts

    @property
    def stopped(self) -> bool:
        return self.reason is not None

    def covers(self, pricing: PricingConfig | None) -> bool:
        """Whether requests at these prices can be counted: they exist, in the guard's currency."""
        return pricing is not None and pricing.currency.strip().upper() == self.currency.strip().upper()

    def used(self) -> str:
        """The amount used and the limit, in words."""
        with self._changed:
            of_limit = "" if self.limit is None else f"of {format_cost_amount(self.limit)} "
            text = f"{format_cost_amount(round(self._spent, 6))} {of_limit}{self.currency} used"
            if self._assumed:
                text += self._assumed_in_words()
            return text

    def _assumed_in_words(self) -> str:
        return (
            f" (of that, {format_cost_amount(round(self._assumed, 6))} is counted at the most it can be, "
            "for failed attempts and answers without token counts)"
        )

    def cost_line(self, *, before: float = 0.0, without: Sequence[str] = ()) -> str:
        """One line for the end of a run: what it cost, and how much of the limit that is.

        Answers and marks from the cache aren't in it, because nothing was paid for them. ``before``
        is what an earlier part of the same run cost, and ``without`` names models without a price.
        """
        with self._changed:
            text = f"This run cost about {format_cost_amount(round(self._spent, 6))} {self.currency}"
            if self.limit is not None:
                text += f" of your limit of {format_cost_amount(self.limit)} {self.currency}"
            text += self._assumed_in_words() if self._assumed else ""
            if before:
                text += f", {format_cost_amount(round(before, 6))} of it before the stop"
        return f"{text}{f', without {_and(without)} (no price given)' if without else ''}."

    def message(self) -> str:
        """One line for people: why it stopped, if it did, and how much was used."""
        return f"Stopped by the cost limit: {self.reason}. {self.used()}." if self.reason else f"{self.used()}."

    def count_open_requests(self) -> None:
        """Count requests that nobody waits for any more, at the most that they can cost (v0.6.0).

        For after a second Ctrl+C, when the answers on their way may still be billed.
        """
        with self._changed:
            self._spent += self._reserved
            self._assumed += self._reserved
            self._reserved, self._in_flight = 0.0, 0

    def to_dict(self, *, used_by_run: float) -> dict[str, Any]:
        """The ``cost_limit`` that a run stores."""
        return {
            "budget_id": self.budget_id,
            "limit": self.limit,
            "currency": self.currency,
            "used_by_run": round(used_by_run, 9),
            "used_in_all": round(self.spent, 9),
            "counted_at_most": round(self.assumed, 9),
            "stopped": self.reason,
            # Finer than completed_at, to tell which limit of a repeat group was given last.
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        }

    # -- before and after a request --------------------------------------------------------

    def reserve_for(self, provider: BaseModelAdapter, pricing: PricingConfig | None, prompt: str) -> Reservation:
        """Set aside the most that sending ``prompt`` to ``provider`` can cost.

        Its system prompt and its ``max_tokens`` are included. See :meth:`reserve`.
        """
        prompt_tokens = ceiling_tokens(prompt)
        system_prompt = getattr(provider, "system_prompt", None)
        if system_prompt:
            prompt_tokens += ceiling_tokens(str(system_prompt))
        return self.reserve(
            pricing,
            prompt_tokens=prompt_tokens,
            max_tokens=int(provider.generation_config.max_tokens),
            label=f"{provider.provider_name}/{provider.model_name}",
        )

    def reserve(
        self, pricing: PricingConfig | None, *, prompt_tokens: int, max_tokens: int, label: str = "the model"
    ) -> Reservation:
        """Set aside the most one request can cost, or raise :class:`SpendLimitError`.

        If it would fit once requests that are on their way have come back for less than was set
        aside, this waits for them. So a run stops at the same point with 1 or 20 at a time.
        """
        if pricing is None or not self.covers(pricing):
            raise ConfigurationError(f"A cost limit in {self.currency} needs prices in {self.currency} for {label}")
        ticket = Reservation(self, pricing, prompt_tokens, max_tokens, label)
        with self._changed:
            while True:
                if self.reason is not None:
                    raise SpendLimitError(self.reason)
                # A model that took more than was set aside may do so again.
                more_prompt, more_output = self._beyond.get(label, (0, 0))
                amount = _cost(pricing, prompt_tokens + more_prompt, max_tokens + more_output)
                if self.limit is None:
                    break
                if not self._spent + amount <= self.limit + _TOLERANCE:
                    self._stop(
                        f"the next request to {label} can cost up to {format_cost_amount(round(amount, 6))} "
                        f"{self.currency}, which no longer fits"
                    )
                elif self._spent + self._reserved + amount <= self.limit + _TOLERANCE:
                    break
                else:
                    self._changed.wait()
            ticket.amount = amount
            ticket.open = True
            self._reserved += amount
            self._in_flight += 1
        return ticket

    @staticmethod
    def is_counted(usage: Mapping[str, Any] | None) -> bool:
        """Whether an answer has token counts of its prompt and of itself. A 0 is none."""
        return all(_count((usage or {}).get(key)) is not None for key in ("prompt_tokens", "completion_tokens"))

    @classmethod
    def for_stored_answers(
        cls,
        answers: Sequence[tuple[Mapping[str, Any] | None, int | None]],
        pricing: PricingConfig,
        max_tokens: int | None,
    ) -> SpendGuard:
        """Count answers that came without a guard as one would have counted them.

        Each answer is its reported token counts, or ``None``, and the most tokens that its prompt can
        have. That may be ``None`` for an answer with counts. Raises :class:`SpendLimitError` if the
        most that an answer without counts can have cost isn't known.
        """
        guard = cls(None, pricing.currency)
        # Those with counts come first: they show how far this model goes past what is expected of it.
        for usage, prompt_tokens in sorted(answers, key=lambda answer: not cls.is_counted(answer[0])):
            if not cls.is_counted(usage):
                if prompt_tokens is None or not max_tokens:
                    raise SpendLimitError("the longest prompt or answer isn't known")
                if any(output > _EXTRA_OUTPUT_TOKENS for _, output in guard._beyond.values()):
                    raise SpendLimitError(PAST_MAX_TOKENS)
            most = prompt_tokens if prompt_tokens is not None else _count((usage or {}).get("prompt_tokens")) or 0
            guard.reserve(pricing, prompt_tokens=most, max_tokens=max_tokens or 0).answered(dict(usage or {}))
        return guard

    def _stop(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason
        self._changed.notify_all()

    def _answered(self, ticket: Reservation, usage: dict[str, Any]) -> None:
        prompt, output, total = (_count(usage.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
        known = prompt is not None and output is not None
        prompt = ticket.prompt_tokens if prompt is None else prompt
        # Some providers leave the thinking out of the answer's tokens, and only name it elsewhere.
        output = max(output or 0, _count(usage.get("reasoning_tokens")) or 0, (total or 0) - prompt)
        with self._changed:
            if not ticket.open:
                return
            old_prompt, old_output = self._beyond.get(ticket.label, (0, 0))
            self._beyond[ticket.label] = (
                max(old_prompt, prompt - ticket.prompt_tokens), max(old_output, output - ticket.max_tokens)
            )
            if self.limit is not None and output > ticket.max_tokens + _EXTRA_OUTPUT_TOKENS:
                self._stop(
                    f"{ticket.label} wrote {output} tokens for one answer, although max_tokens is "
                    f"{ticket.max_tokens}. {PAST_MAX_TOKENS}, so the most that a request can cost isn't known"
                )
            cost = _cost(ticket.pricing, prompt, output)
            self._close(ticket, cost if known else max(cost, ticket.amount), assumed=not known)

    def _close(self, ticket: Reservation, cost: float, *, assumed: bool = False, failed: bool = False) -> None:
        with self._changed:
            if not ticket.open:
                return
            ticket.open = False
            self._in_flight -= 1
            # No sum of floats is exact, so nothing on its way means exactly nothing set aside.
            self._reserved = self._reserved - ticket.amount if self._in_flight else 0.0
            self._spent += cost
            self._assumed += cost if assumed else 0.0
            self._failed_attempts += failed
            self._changed.notify_all()
