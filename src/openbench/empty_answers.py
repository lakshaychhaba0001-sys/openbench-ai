"""Why an answer has no text, or only half of one, in the words that runs store, and sorted into a few cases (v0.6.1).

Only what the provider itself reported is used. What it doesn't say is never guessed.
"""

from __future__ import annotations

import re

#: How the reasons for an answer without text begin, where the beginning says whose decision it was.
MODEL_REFUSED = "the model refused"
PROMPT_BLOCKED = "the provider blocked the prompt"
ANSWER_BLOCKED = "the provider's safety check stopped the answer"
OPENAI_BLOCKED = "OpenAI's safety check blocked the prompt"

#: Why an answer has no text, as far as the provider says it (v0.6.1).
BLOCKED, DECLINED, STOPPED, NO_REASON = "blocked", "declined", "stopped", "no_reason"
#: Codes with which a provider says that a safety check of its own held the prompt or the answer back.
_SAFETY_CODES = frozenset({
    "content_filter", "refusal", "safety", "blocklist", "prohibited_content", "spii", "image_safety",
    "image_prohibited_content", "invalid_prompt",
})
#: Codes of an ordinary end, and those that say that the reason isn't known.
_SAYS_NOTHING = frozenset({
    "stop", "end_turn", "stop_sequence", "other", "finish_reason_unspecified", "block_reason_unspecified",
})


def empty_reason(words: str, code: object = None) -> str:
    """Why an answer has no text, in our words, with the provider's own code if it is a plain one (v0.6.1)."""
    return f"{words} ({code})" if isinstance(code, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,39}", code) else words


def blocked_halfway(code: object) -> str | None:
    """Why an answer with text counts as blocked: its provider says that a safety check cut it off (v0.6.1)."""
    return empty_reason(ANSWER_BLOCKED, code) if isinstance(code, str) and code.lower() in _SAFETY_CODES else None


def reason_code(reason: str) -> str:
    """The provider's own code at the end of a stored reason, if it has one."""
    found = re.search(r" \(([A-Za-z][A-Za-z0-9_-]{0,39})\)$", reason)
    return found.group(1) if found else ""


def empty_case(reason: str | None) -> str:
    """Sort the stored reason of an answer without text. Only what the provider reported counts, never a guess."""
    reason = reason or ""
    if reason.startswith(MODEL_REFUSED):
        return DECLINED
    code = reason_code(reason).lower()
    if code in _SAFETY_CODES:
        return BLOCKED
    if reason.startswith(PROMPT_BLOCKED):
        return STOPPED
    return NO_REASON if not code or code in _SAYS_NOTHING else STOPPED
