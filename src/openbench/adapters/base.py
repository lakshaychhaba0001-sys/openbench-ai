"""Base model inference adapter interface, generation config, and provider registry for OpenBench AI."""

from __future__ import annotations

import inspect
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import ModelResponseSet, ResponseItem
from openbench.exceptions import ConfigurationError, OpenBenchError
from openbench.security import redact_request_options, redact_sensitive_data
from openbench.terminal import is_one_line

#: Levels that ``run --reasoning-effort`` accepts (v0.6.0). A server may take more of them.
REASONING_EFFORTS = ("low", "medium", "high")

#: The longest reply in ``pick`` and in a test file, if nothing else is said (v0.6.0). Most newer models think before
#: they answer, and that counts. ``run`` keeps the 256 of :class:`GenerationConfig`, so older runs stay comparable.
ROOM_TO_THINK = 2048


@dataclass(frozen=True)
class GenerationConfig:
    """Standardized generation parameters passed to model providers."""

    temperature: float = 0.0
    max_tokens: int = 256
    top_p: float = 1.0
    seed: int | None = None
    stop_sequences: list[str] = field(default_factory=list)
    stream: bool = False
    extra_options: dict[str, Any] = field(default_factory=dict)
    #: v0.6.0: how much a reasoning model should think, in the provider's own word for it.
    reasoning_effort: str | None = None
    #: v0.6.0: settings that the model doesn't take, so they aren't sent and it uses its own. Only
    #: "temperature" and "top_p" can be left out.
    left_out: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stream": self.stream,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.stop_sequences:
            payload["stop_sequences"] = list(self.stop_sequences)
        # Written only when set, so other runs keep their stored settings and cached answers.
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.extra_options:
            payload["extra_options"] = redact_request_options(self.extra_options)
        if self.left_out:
            # What was wanted stays beside it, so the same question finds its answer in the cache again.
            payload["left_out"] = {name: payload[name] for name in self.left_out}
            payload.update(dict.fromkeys(self.left_out))
        return payload


@dataclass(frozen=True)
class ProviderHealthStatus:
    """Result of checking a model provider's availability and configuration."""

    provider_name: str
    available: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "available": self.available,
            "message": self.message,
            "details": redact_sensitive_data(dict(self.details)),
        }


def check_names(**names: str) -> None:
    """Refuse a name that doesn't stay on its line wherever it is shown (v0.6.0)."""
    for what, name in names.items():
        if not is_one_line(name.strip()):
            raise ConfigurationError(f"{what} must be one line, without control characters")


def check_timeout(seconds: float, name: str) -> None:
    """Raise :class:`ConfigurationError` for a time that a request can't wait: 0, NaN or longer than Python can."""
    if not seconds > 0:
        raise ConfigurationError(f"{name} must be positive")
    if seconds > threading.TIMEOUT_MAX:
        raise ConfigurationError(f"{name} is too long: {seconds:g} seconds")


class BaseModelAdapter(ABC):
    """Abstract interface for connecting local or external language models to OpenBench AI.

    Design Principles:
    - Adapters are strictly optional; core OpenBench evaluation works directly on JSON files.
    - Never hardcode tokens or automatically call paid APIs.
    - Record reproducibility metadata (`model_name`, `model_version`, `model_provider`,
      `inference_config`) alongside generated responses.
    """

    provider_name: str = "base_adapter"
    description: str = "Abstract base model provider adapter."
    is_experimental: bool = False
    is_mock: bool = False
    optional_dependencies: tuple[str, ...] = ()
    #: True only for adapters that place ``GenerationConfig.seed`` in the provider request
    #: (v0.4.0). A provider may still ignore the seed or be non-deterministic.
    supports_generation_seed: bool = False
    #: True only for adapters that send ``GenerationConfig.reasoning_effort`` (v0.6.0). Any other
    #: adapter refuses it, so a setting is never dropped without a word.
    supports_reasoning_effort: bool = False
    #: The option that gives this server's address, for messages (v0.6.0). A judge has one of its own.
    endpoint_option: str = "--endpoint"
    #: Settings that :meth:`ask` may leave out when the model refuses OpenBench's own value for them (v0.6.0).
    can_leave_out: tuple[str, ...] = ()

    def __init__(
        self,
        model_name: str,
        model_version: str = "1.0",
        inference_config: dict[str, Any] | None = None,
        generation_config: GenerationConfig | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        check_names(model_name=model_name, model_version=model_version)
        check_timeout(timeout_seconds, "timeout_seconds")
        self.model_name = model_name.strip()
        self.model_version = model_version.strip() or "1.0"
        self.generation_config = generation_config or GenerationConfig()
        if self.generation_config.reasoning_effort is not None and not self.supports_reasoning_effort:
            raise ConfigurationError(no_reasoning_effort_message(self.provider_name))
        self.timeout_seconds = float(timeout_seconds)
        base_inf = self.generation_config.to_dict()
        if inference_config:
            base_inf.update(redact_sensitive_data(dict(inference_config)))
        self.inference_config = base_inf
        #: Number of provider requests into which this adapter placed a generation seed.
        self.seed_forward_count = 0
        #: Settings that this model has answered with, so they can't be left out any more.
        self._settled: set[str] = set()
        self._settings_lock = threading.Lock()

    def leave_out(self, names: Iterable[str]) -> None:
        """Don't send these settings any more, so that the model uses its own (v0.6.0)."""
        new = [name for name in names if name not in self.generation_config.left_out]
        if not new:
            return
        self.generation_config = replace(self.generation_config, left_out=(*self.generation_config.left_out, *new))
        settings = self.generation_config.to_dict()
        self.inference_config = {
            **self.inference_config, **{name: settings[name] for name in (*self.generation_config.left_out, "left_out")},
        }
        if "temperature" in new:
            print(
                f"Note: {self.provider_name}/{self.model_name} takes no temperature of 0, so none is sent and it uses its "
                "own. Its answers can differ more from one time to the next.",
                file=sys.stderr,
            )

    def ask(self, record: DatasetRecord, before_asking_again: Callable[[], object] | None = None) -> ResponseItem:
        """:meth:`generate_one`, once more without a setting that the model refuses (v0.6.0).

        Newer models answer a temperature of 0 with an error. Only OpenBench's own defaults are left out, a
        temperature of 0 and a top-p of 1. For another value, which somebody chose, the error stands. It also
        stands if this model has answered with the setting before, because one run would mix both.
        """
        if not self.can_leave_out:
            return self.generate_one(record)
        tried: set[str] = set()
        while True:
            sent = set(self.can_leave_out) - set(self.generation_config.left_out)
            try:
                item = self.generate_one(record)
            except OpenBenchError as exc:
                if not self._goes_without(exc, sent, tried):
                    if self._settled & sent & set(exc.refused_settings):
                        exc.args = (
                            f"{exc}. The model answered with this setting before, and one run never mixes both. Ask everything "
                            "again with --fresh in pick, or --no-cache in run",
                        )
                    raise
            else:
                self.keep_settings(sent)
                return item
            if before_asking_again is not None:
                before_asking_again()

    def keep_settings(self, names: Iterable[str] | None = None) -> None:
        """Say that there are answers with these settings already, so they can't be left out any more (v0.6.0)."""
        self._settled |= set(self.can_leave_out if names is None else names)

    def _goes_without(self, exc: OpenBenchError, sent: set[str], tried: set[str]) -> bool:
        config = self.generation_config
        own = {"top_p": 1.0, "temperature": 0.0}
        for name, value in own.items():  # a top-p of 1 changes nothing, so it goes first
            if name not in exc.refused_settings or name not in sent or name in tried or name in config.extra_options:
                continue
            if getattr(config, name) != value:
                continue
            with self._settings_lock:
                if name in self._settled:
                    return False
                tried.add(name)
                self.leave_out([name])
            return True
        return False

    def with_generation_seed(self, seed: int | None) -> BaseModelAdapter:
        """Return a shallow copy of this adapter whose generation seed is ``seed`` (v0.4.0).

        Used for per-repetition seeds. The copy shares any client or transport objects with
        the original; only ``generation_config``, ``inference_config`` and the seed counter
        are replaced.
        """
        import copy

        clone = copy.copy(self)
        clone.generation_config = replace(self.generation_config, seed=seed)
        inference = dict(self.inference_config)
        if seed is None:
            inference.pop("seed", None)
        else:
            inference["seed"] = seed
        clone.inference_config = inference
        clone.seed_forward_count = 0
        clone._settled = set(self._settled)
        return clone

    @abstractmethod
    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        """Generate a single ResponseItem for a given DatasetRecord."""

    def generate_responses(self, dataset: Dataset) -> ModelResponseSet:
        """Run inference across all records in a Dataset and return a ModelResponseSet."""
        items = [self.ask(record) for record in dataset.records]
        return ModelResponseSet(
            model_name=self.model_name,
            model_version=self.model_version,
            responses=items,
            model_provider=self.provider_name,
            inference_config=self.reproducibility_metadata(),
        )

    def check_connection(self) -> ProviderHealthStatus:
        """Verify whether the provider is reachable and properly configured."""
        return ProviderHealthStatus(
            provider_name=self.provider_name,
            available=True,
            message=f"Provider '{self.provider_name}' is ready.",
            details={"model_name": self.model_name, "is_mock": self.is_mock},
        )

    def reproducibility_metadata(self) -> dict[str, Any]:
        """Return safe reproducibility metadata for reports and cards (with secrets redacted)."""
        payload: dict[str, Any] = {
            "provider": self.provider_name,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "experimental": self.is_experimental,
            "is_mock": self.is_mock,
            "timeout_seconds": self.timeout_seconds,
            **self.inference_config,
        }
        # v0.5.0: plugin-provided adapters record their package and version.
        source = getattr(type(self), "_openbench_plugin_source", None)
        if isinstance(source, dict):
            payload["plugin"] = dict(source)
        return redact_sensitive_data(payload)


PROVIDER_REGISTRY: dict[str, type[BaseModelAdapter]] = {}


def register_provider(adapter_cls: type[BaseModelAdapter], aliases: list[str] | None = None) -> None:
    """Register a BaseModelAdapter subclass in `PROVIDER_REGISTRY`."""
    if not isinstance(adapter_cls, type) or not issubclass(adapter_cls, BaseModelAdapter):
        raise ConfigurationError("Provider class must inherit from BaseModelAdapter")
    p_name = getattr(adapter_cls, "provider_name", "").strip().lower()
    if not p_name:
        raise ConfigurationError("Provider class must define a non-empty 'provider_name'")
    PROVIDER_REGISTRY[p_name] = adapter_cls
    for alias in aliases or []:
        PROVIDER_REGISTRY[alias.strip().lower()] = adapter_cls


def _provider_aliases(cls: type[BaseModelAdapter]) -> list[str]:
    return sorted(
        key for key, target in PROVIDER_REGISTRY.items()
        if target is cls and key != cls.provider_name
    )


def format_registered_providers() -> str:
    """Describe the current registry without triggering plugin discovery."""
    providers = {cls.provider_name: cls for cls in PROVIDER_REGISTRY.values()}
    labels = []
    for name, cls in sorted(providers.items()):
        aliases = _provider_aliases(cls)
        labels.append(f"{name} (aliases: {', '.join(aliases)})" if aliases else name)
    return ", ".join(labels)


def takes_reasoning_effort(provider_name: str) -> bool:
    """Whether a provider sends ``GenerationConfig.reasoning_effort`` (v0.6.0). False if unknown."""
    key = provider_name.strip().lower()
    if key not in PROVIDER_REGISTRY:
        from openbench.plugins import load_plugins

        load_plugins("providers")
    return bool(getattr(PROVIDER_REGISTRY.get(key), "supports_reasoning_effort", False))


def no_reasoning_effort_message(provider_name: str) -> str:
    takers = sorted({cls.provider_name for cls in PROVIDER_REGISTRY.values() if cls.supports_reasoning_effort})
    return f"provider '{provider_name}' does not take a reasoning effort. Providers that take it: {', '.join(takers)}"


def reasoning_effort_of(provider_name: str, generation: dict[str, Any]) -> str | None:
    """The reasoning effort in a generation configuration (v0.6.0), or ``None`` if none is sent.

    Before the setting had its own place, a profile could only set it through ``extra_options``.
    """
    effort = generation.get("reasoning_effort")
    extra = generation.get("extra_options")
    if effort is None and isinstance(extra, dict) and takes_reasoning_effort(provider_name):
        effort = extra.get("reasoning_effort")
    return None if effort is None else str(effort)


class _OnlyFromPythonError(ConfigurationError, TypeError):
    """An adapter needs something that only a program can give. Before v0.6.0 this was a ``TypeError``."""


def find_provider(provider_name: str) -> type[BaseModelAdapter]:
    """The adapter class of a registered name. :class:`ConfigurationError` if there is none (v0.6.1)."""
    key = provider_name.strip().lower()
    if key not in PROVIDER_REGISTRY:
        # v0.5.0: an unknown name may come from an installed plugin.
        from openbench.plugins import load_plugins

        load_plugins("providers")
    if key not in PROVIDER_REGISTRY:
        raise ConfigurationError(
            f"Unknown model provider '{provider_name}'. "
            f"Registered providers: {format_registered_providers()}"
        )
    return PROVIDER_REGISTRY[key]


def create_provider(provider_name: str, **kwargs: Any) -> BaseModelAdapter:
    """Instantiate a registered provider adapter by name."""
    adapter_cls = find_provider(provider_name)
    sig = inspect.signature(adapter_cls.__init__)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    filtered_kwargs: dict[str, Any] = {}
    for k, v in kwargs.items():
        if accepts_var_kw or k in sig.parameters:
            filtered_kwargs[k] = v
        else:
            raise ConfigurationError(
                f"Provider '{provider_name}' does not accept configuration argument '{k}'"
            )
    needed = [
        name for name, p in list(sig.parameters.items())[1:]
        if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and name not in filtered_kwargs
    ]
    if needed and not {"model_name", "model_id"} & set(needed):
        raise _OnlyFromPythonError(
            f"Provider '{provider_name}' can only be used from Python, because it needs {' and '.join(needed)}"
        )
    return adapter_cls(**filtered_kwargs)


def list_registered_providers() -> list[dict[str, Any]]:
    """Return metadata dictionaries for all unique registered model providers (including plugins)."""
    from openbench.plugins import load_plugins, plugin_source

    load_plugins("providers")
    unique: dict[str, type[BaseModelAdapter]] = {}
    for cls in PROVIDER_REGISTRY.values():
        unique[cls.provider_name] = cls
    result: list[dict[str, Any]] = []
    for name in sorted(unique):
        cls = unique[name]
        result.append(
            {
                "provider_name": cls.provider_name,
                "aliases": _provider_aliases(cls),
                "description": cls.description,
                "is_experimental": cls.is_experimental,
                "is_mock": cls.is_mock,
                "optional_dependencies": list(cls.optional_dependencies),
                "source": plugin_source(cls) or "built-in",
            }
        )
    return result
