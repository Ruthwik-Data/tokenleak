"""Runtime abstraction tests. Never touches a real Ollama instance — a
FakeModelRunner covers BaseModelRunner's shared classify() logic, and
OllamaRunner-specific tests monkeypatch urllib so CI never depends on a
running local runtime.
"""

import json
import urllib.error

import pytest

from tokenleak.models.base import BaseModelRunner, ModelTimeoutError, RuntimeUnavailableError
from tokenleak.models.local import DEFAULT_ENDPOINT, OllamaRunner, assert_localhost
from tokenleak.models.prompts import build_model_input
from tokenleak.models.schemas import RuntimeStatus


class FakeModelRunner(BaseModelRunner):
    runtime = "fake"

    def __init__(self, model="fake-model", *, response=None, raise_exc=None):
        super().__init__(model)
        self._response = response
        self._raise_exc = raise_exc

    def check(self) -> RuntimeStatus:
        return RuntimeStatus(runtime=self.runtime, endpoint="fake://local", model=self.model, available=True, model_available=True)

    def _generate(self, system_prompt, user_prompt):
        if self._raise_exc:
            raise self._raise_exc
        return self._response


def _input():
    return build_model_input({"source": "claude_code", "events": [], "features": {}})


def test_mocked_successful_inference():
    runner = FakeModelRunner(response=json.dumps({"label": "retry_storm", "confidence": 0.9, "reason": "repeated failure"}))
    prediction = runner.classify(_input())
    assert prediction.valid is True
    assert prediction.label == "retry_storm"
    assert prediction.runtime == "fake"
    assert prediction.model == "fake-model"
    assert prediction.latency_ms >= 0


def test_runtime_unavailable_becomes_invalid_prediction_not_exception():
    runner = FakeModelRunner(raise_exc=RuntimeUnavailableError("no server here"))
    prediction = runner.classify(_input())
    assert prediction.valid is False
    assert prediction.error == "runtime_unavailable"
    assert "no server here" in prediction.error_detail


def test_timeout_becomes_invalid_prediction():
    runner = FakeModelRunner(raise_exc=ModelTimeoutError("took too long"))
    prediction = runner.classify(_input())
    assert prediction.valid is False
    assert prediction.error == "timeout"


def test_unexpected_runtime_error_does_not_crash_classify():
    runner = FakeModelRunner(raise_exc=RuntimeError("something else broke"))
    prediction = runner.classify(_input())
    assert prediction.valid is False
    assert prediction.error == "runtime_error"


def test_malformed_response_from_runtime_marked_invalid():
    runner = FakeModelRunner(response="not json at all")
    prediction = runner.classify(_input())
    assert prediction.valid is False
    assert prediction.error == "unparseable_response"


# --- localhost enforcement ---------------------------------------------


def test_assert_localhost_accepts_localhost_variants():
    for endpoint in ("http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"):
        assert_localhost(endpoint)  # must not raise


def test_assert_localhost_rejects_remote_host():
    with pytest.raises(ValueError):
        assert_localhost("http://example.com:11434")


def test_assert_localhost_rejects_remote_ip():
    with pytest.raises(ValueError):
        assert_localhost("http://8.8.8.8:11434")


def test_ollama_runner_constructor_enforces_localhost():
    with pytest.raises(ValueError):
        OllamaRunner("gemma3:4b", endpoint="http://not-localhost.example:11434")


def test_ollama_runner_default_endpoint_is_localhost():
    runner = OllamaRunner("gemma3:4b")
    assert runner.endpoint == DEFAULT_ENDPOINT


# --- OllamaRunner, with urllib mocked ------------------------------------


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def test_ollama_check_reports_available_and_model_found(monkeypatch):
    def fake_urlopen(request, timeout=None):
        return _FakeHTTPResponse({"models": [{"name": "gemma3:4b"}, {"name": "llama3:8b"}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    status = runner.check()
    assert status.available is True
    assert status.model_available is True
    assert status.runtime == "ollama"
    assert status.endpoint == DEFAULT_ENDPOINT


def test_ollama_check_reports_model_not_found(monkeypatch):
    def fake_urlopen(request, timeout=None):
        return _FakeHTTPResponse({"models": [{"name": "llama3:8b"}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    status = runner.check()
    assert status.available is True
    assert status.model_available is False
    assert "gemma3:4b" in status.detail


def test_ollama_check_reports_unavailable_on_connection_error(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    status = runner.check()
    assert status.available is False
    assert status.model_available is None
    assert "not available" in status.detail


def test_ollama_check_never_raises_on_timeout(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise TimeoutError("too slow")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    status = runner.check()  # must not raise
    assert status.available is False


def test_ollama_classify_success(monkeypatch):
    def fake_urlopen(request, timeout=None):
        return _FakeHTTPResponse(
            {"message": {"content": json.dumps({"label": "normal", "confidence": 0.6, "reason": "looks fine"})}}
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    prediction = runner.classify(_input())
    assert prediction.valid is True
    assert prediction.label == "normal"
    assert prediction.runtime == "ollama"
    assert prediction.model == "gemma3:4b"


def test_ollama_classify_runtime_unavailable(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    prediction = runner.classify(_input())
    assert prediction.valid is False
    assert prediction.error == "runtime_unavailable"


def test_ollama_classify_timeout(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise TimeoutError("slow model")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    runner = OllamaRunner("gemma3:4b")
    prediction = runner.classify(_input())
    assert prediction.valid is False
    assert prediction.error == "timeout"


def test_ollama_never_sends_request_to_non_local_host(monkeypatch):
    """Even if something tried to slip a remote endpoint through, the
    request must never be constructed — the ValueError fires in __init__,
    before any urlopen call exists to intercept."""
    calls = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: calls.append(a) or _FakeHTTPResponse({}))
    with pytest.raises(ValueError):
        OllamaRunner("gemma3:4b", endpoint="http://evil.example.com")
    assert calls == []
