"""Custom exceptions for OpenBench AI."""

from __future__ import annotations

from pathlib import Path


class OpenBenchError(Exception):
    """Base exception for all OpenBench AI errors."""

    #: True when a provider turned a request down, or it never arrived, so that no answer was
    #: written and nothing can be billed for it (v0.6.0). Read by the cost limit.
    request_refused: bool = False
    #: v0.6.0: the settings, such as ``temperature``, that the provider says the model doesn't take.
    refused_settings: tuple[str, ...] = ()
    #: True when a provider didn't accept the API key (HTTP 401), so no other request with this
    #: key can work either (v0.6.0).
    key_refused: bool = False
    #: v0.6.1: why a safety check in front of the model kept the prompt from it. Asking again changes nothing.
    prompt_blocked: str | None = None


class DatasetValidationError(OpenBenchError):
    """Raised when a dataset file or record fails validation."""

    def __init__(
        self,
        message: str,
        file_path: str | Path | None = None,
        line_number: int | None = None,
        record_id: str | None = None,
    ) -> None:
        self.raw_message = message
        self.file_path = str(file_path) if file_path is not None else None
        self.line_number = line_number
        self.record_id = record_id

        context_parts: list[str] = []
        if self.file_path:
            context_parts.append(f"file={self.file_path}")
        if self.line_number is not None:
            context_parts.append(f"line={self.line_number}")
        if self.record_id:
            context_parts.append(f"id={self.record_id}")

        if context_parts:
            formatted = f"{message} ({', '.join(context_parts)})"
        else:
            formatted = message
        super().__init__(formatted)


class EmptyDatasetError(DatasetValidationError):
    """Raised when a dataset file or directory contains no valid evaluation records."""


class ResponseValidationError(OpenBenchError):
    """Raised when a model response file or entry fails schema validation."""

    def __init__(
        self,
        message: str,
        file_path: str | Path | None = None,
        record_id: str | None = None,
    ) -> None:
        self.raw_message = message
        self.file_path = str(file_path) if file_path is not None else None
        self.record_id = record_id

        context_parts: list[str] = []
        if self.file_path:
            context_parts.append(f"file={self.file_path}")
        if self.record_id:
            context_parts.append(f"id={self.record_id}")

        if context_parts:
            formatted = f"{message} ({', '.join(context_parts)})"
        else:
            formatted = message
        super().__init__(formatted)


class MetricError(OpenBenchError):
    """Raised when a metric configuration or computation fails."""


class ConfigurationError(OpenBenchError):
    """Raised when evaluation or comparison configuration is invalid."""


class IncompatibleComparisonError(ConfigurationError):
    """Raised when a paired comparison has hard incompatibilities (v0.4.0).

    ``report`` holds the :class:`openbench.paired.CompatibilityReport` listing every
    incompatibility. Use the exploratory mode (with a stated reason) for a descriptive-only
    comparison of incompatible inputs.
    """

    def __init__(self, message: str, report: object | None = None) -> None:
        super().__init__(message)
        self.report = report


class BaselineSelectionError(ConfigurationError):
    """Raised when ``--baseline`` does not match exactly one compared arm (v0.6.0)."""


class RunNotWholeError(OpenBenchError, KeyError):
    """A stored run lacks its scores, or they can't be read, for example after a full disk (v0.6.1).

    Also a ``KeyError``, which a missing file raised before.
    """

    def __init__(self, run_id: str, problem: str = "it has no evaluation.json", *, resume: str | None = None) -> None:
        """``resume`` is the command that scores the answers it has, if it has any."""
        helps = f". Its answers are there: {resume} scores them and asks only for what is missing" if resume else ""
        super().__init__(f"The run '{run_id}' wasn't stored whole ({problem}), for example because the disk was full{helps}")

    def __str__(self) -> str:  # a KeyError puts its text in quotes
        return str(self.args[0])


class NoRoomForAnswerError(ConfigurationError):
    """A model used up its output tokens, usually by thinking, before it wrote any answer (v0.6.0)."""

    #: How the message begins, to know such a request again in a stored run.
    START = "The model used all "

    def __init__(self, max_tokens: int) -> None:
        super().__init__(
            f"{self.START}{max_tokens} output tokens before it wrote an answer, probably for thinking. Give it more "
            "with --max-tokens, or a judge with --judge-max-tokens"
        )


class ProviderRateLimitError(OpenBenchError):
    """Raised when a provider rejects a request because of rate limiting (HTTP 429) (v0.5.0).

    ``retry_after_seconds`` holds the provider's ``Retry-After`` value when it sent one; the
    execution engine waits that long (capped) before retrying instead of its normal backoff.
    """

    def __init__(self, message: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class PluginError(ConfigurationError):
    """Raised when an installed OpenBench plugin cannot be loaded or is invalid (v0.5.0)."""
