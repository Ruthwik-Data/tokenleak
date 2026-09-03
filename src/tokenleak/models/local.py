"""Ollama runtime, over localhost HTTP only.

Uses only the standard library (``urllib``) — no ``requests``, no
``ollama`` client package — so adding local inference doesn't add a
dependency.

Localhost enforcement: the endpoint's hostname is checked against a small
allowlist (``localhost``, ``127.0.0.1``, ``::1``) in the constructor, before
any request is made, and there is no code path that constructs a request
without going through this check first. There is no configuration that
bypasses it — no "trust me" flag, no environment variable override. This is
deliberate: the model layer must never talk to a non-local endpoint, with
or without a hosted fallback, per docs/MODELS.md.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

from tokenleak.models.base import BaseModelRunner, ModelTimeoutError, RuntimeUnavailableError
from tokenleak.models.schemas import RuntimeStatus

DEFAULT_ENDPOINT = "http://localhost:11434"
_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"}
_CHECK_TIMEOUT = 5.0
_DEFAULT_GENERATE_TIMEOUT = 60.0


def assert_localhost(endpoint: str) -> None:
    """Raise ValueError for any endpoint that isn't localhost. Called from
    the constructor so this can't be bypassed by any code path that builds
    a runner."""
    parsed = urlparse(endpoint)
    if parsed.hostname not in _ALLOWED_HOSTS:
        raise ValueError(
            f"Refusing non-local endpoint {endpoint!r}: TokenLeak's local model runtime "
            "only supports localhost endpoints (localhost/127.0.0.1/::1). There is no "
            "hosted-inference fallback."
        )


class OllamaRunner(BaseModelRunner):
    runtime = "ollama"

    def __init__(
        self,
        model: str,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        generate_timeout: float = _DEFAULT_GENERATE_TIMEOUT,
        system_name: str = "base_local_model",
    ):
        super().__init__(model, system_name=system_name)
        assert_localhost(endpoint)
        self.endpoint = endpoint.rstrip("/")
        self.generate_timeout = generate_timeout

    def check(self) -> RuntimeStatus:
        try:
            data = self._request("GET", "/api/tags", timeout=_CHECK_TIMEOUT)
        except (RuntimeUnavailableError, ModelTimeoutError) as e:
            return RuntimeStatus(
                runtime=self.runtime,
                endpoint=self.endpoint,
                model=self.model,
                available=False,
                model_available=None,
                detail=(
                    f"Local Ollama runtime not available at {self.endpoint}: {e}\n"
                    "Start Ollama locally and try again."
                ),
            )

        model_entries = data.get("models") if isinstance(data.get("models"), list) else []
        names = [
            entry.get("name") or entry.get("model")
            for entry in model_entries
            if isinstance(entry, dict) and (entry.get("name") or entry.get("model"))
        ]
        model_available = any(self._matches(name) for name in names)
        detail = (
            ""
            if model_available
            else f"Model {self.model!r} not found locally."
            + (f" Available: {', '.join(sorted(names))}." if names else " No models are pulled locally.")
        )
        return RuntimeStatus(
            runtime=self.runtime,
            endpoint=self.endpoint,
            model=self.model,
            available=True,
            model_available=model_available,
            detail=detail,
        )

    def _matches(self, name: str) -> bool:
        # Ollama tags commonly carry an implicit ":latest".
        return name == self.model or name == f"{self.model}:latest" or name.split(":")[0] == self.model

    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
        }
        data = self._request("POST", "/api/chat", body=payload, timeout=self.generate_timeout)
        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response did not include message.content")
        return content

    def _request(self, method: str, path: str, *, timeout: float, body: dict | None = None) -> dict:
        url = f"{self.endpoint}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except TimeoutError as e:
            raise ModelTimeoutError(f"Ollama did not respond within {timeout:.0f}s at {self.endpoint}") from e
        except urllib.error.URLError as e:
            raise RuntimeUnavailableError(f"Local Ollama runtime not reachable at {self.endpoint}: {e.reason}") from e
        except json.JSONDecodeError as e:
            raise RuntimeUnavailableError(f"Ollama returned a non-JSON response from {self.endpoint}: {e}") from e
        except OSError as e:
            raise RuntimeUnavailableError(f"Local Ollama runtime not reachable at {self.endpoint}: {e}") from e
