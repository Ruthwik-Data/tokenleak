"""The model runner abstraction.

Every local inference runtime (Ollama today; llama.cpp-compatible HTTP or
another minimal local runtime could follow the same shape later) implements
``BaseModelRunner``. The rest of TokenLeak — ``model classify``, ``model
benchmark``, the dataset/quality/training code — only ever talks to this
interface, never to a runtime's HTTP shape directly, so adding a runtime
never touches the benchmark or CLI logic.

Runtimes only need to implement two things: ``check()`` (report
availability without raising) and ``_generate()`` (return the model's raw
text response, or raise). Everything else — prompt building, timing, and
turning raw text into a typed, never-raising ``ModelPrediction`` — is
handled once, here, so every runtime gets identical, reliable behavior.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from tokenleak.models.parsing import parse_model_response
from tokenleak.models.prompts import DEFAULT_PROMPT_VERSION, build_prompt
from tokenleak.models.schemas import ModelInput, ModelPrediction, RuntimeStatus

DEFAULT_SYSTEM_NAME = "base_local_model"


class RuntimeUnavailableError(RuntimeError):
    """The configured local runtime could not be reached. Never triggers a
    fallback to a hosted service — TokenLeak has none."""


class ModelTimeoutError(TimeoutError):
    """The local runtime was reachable but did not respond in time."""


class BaseModelRunner(ABC):
    runtime: str = "unknown"

    def __init__(self, model: str, *, system_name: str = DEFAULT_SYSTEM_NAME):
        self.model = model
        self.system_name = system_name

    @abstractmethod
    def check(self) -> RuntimeStatus:
        """Report whether the runtime (and, if the runtime supports it, the
        model) is available. Must never raise — availability itself is the
        thing being reported."""

    @abstractmethod
    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's raw text response. May raise
        ``RuntimeUnavailableError`` or ``ModelTimeoutError``; any other
        exception is treated by :meth:`classify` as a generic runtime
        error and still turned into an invalid ``ModelPrediction``."""

    def classify(self, model_input: ModelInput, *, prompt_version: str = DEFAULT_PROMPT_VERSION) -> ModelPrediction:
        """Classify one trace window. Never raises — every failure mode
        (runtime unavailable, timeout, malformed response) becomes a
        ``ModelPrediction`` with ``valid=False`` and a specific ``error``
        code, so a full benchmark run over many records never aborts on
        one bad one."""
        system_prompt, user_prompt = build_prompt(model_input, version=prompt_version)
        start = time.monotonic()
        try:
            raw = self._generate(system_prompt, user_prompt)
        except ModelTimeoutError as e:
            return self._error_prediction(prompt_version, start, "timeout", str(e))
        except RuntimeUnavailableError as e:
            return self._error_prediction(prompt_version, start, "runtime_unavailable", str(e))
        except Exception as e:  # any other runtime failure must not crash a benchmark run
            return self._error_prediction(prompt_version, start, "runtime_error", str(e))

        latency_ms = (time.monotonic() - start) * 1000
        return parse_model_response(
            raw,
            system_name=self.system_name,
            runtime=self.runtime,
            model=self.model,
            prompt_version=prompt_version,
            latency_ms=latency_ms,
        )

    def _error_prediction(self, prompt_version: str, start: float, error: str, detail: str) -> ModelPrediction:
        latency_ms = (time.monotonic() - start) * 1000
        return ModelPrediction(
            system_name=self.system_name,
            runtime=self.runtime,
            model=self.model,
            prompt_version=prompt_version,
            label=None,
            confidence=None,
            reason=None,
            valid=False,
            latency_ms=latency_ms,
            error=error,
            error_detail=detail,
        )
