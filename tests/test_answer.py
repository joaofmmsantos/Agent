"""Answer synthesis, exercised against a stub Anthropic client.

The real call needs an API key, so these tests pin the parts we control: the
request we build, how a refusal is surfaced, and how the answer comes back.
"""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import answer as answer_mod


class _Block:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Message:
    def __init__(self, text="", stop_reason="end_turn"):
        self.content = [_Block(text)] if text else []
        self.stop_reason = stop_reason
        self.model = "claude-opus-5"
        self.usage = types.SimpleNamespace(input_tokens=100, output_tokens=20)


class _Stream:
    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def get_final_message(self):
        return self._message


@pytest.fixture()
def stub_anthropic(monkeypatch):
    """Install a fake `anthropic` module and capture the request we send."""
    captured: dict = {}

    class _Messages:
        def __init__(self, message):
            self._message = message

        def stream(self, **kwargs):
            captured.update(kwargs)
            return _Stream(self._message)

    class _Client:
        message = _Message("stub")

        def __init__(self, *_, **__):
            self.messages = _Messages(type(self).message)
            self.beta = types.SimpleNamespace(messages=_Messages(type(self).message))

    module = types.ModuleType("anthropic")
    module.Anthropic = _Client
    module.BadRequestError = type("BadRequestError", (Exception,), {})
    module.NotFoundError = type("NotFoundError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return types.SimpleNamespace(captured=captured, client=_Client)


RESULTS = [
    {
        "document_title": "Runbook",
        "section": "Rollback",
        "page": 3,
        "text": "Roll back with deploy rollback --to previous.",
    },
    {
        "document_title": "Spec",
        "section": None,
        "page": None,
        "text": "Tokens expire after fifteen minutes.",
    },
]


def test_unavailable_without_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert answer_mod.is_available() is False
    with pytest.raises(answer_mod.AnswerUnavailable):
        answer_mod.answer("anything", RESULTS)


def test_request_carries_numbered_sources_and_current_model(stub_anthropic):
    result = answer_mod.answer("how do I roll back?", RESULTS)

    assert result["answer"] == "stub"
    assert result["refusal"] is False
    assert result["usage"]["output_tokens"] == 20

    sent = stub_anthropic.captured
    assert sent["model"] == "claude-opus-5"
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"]["effort"] == "medium"
    # The system prompt is stable across requests, so it carries the breakpoint.
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}

    prompt = sent["messages"][0]["content"]
    assert "[1] Runbook (Rollback, page 3)" in prompt
    assert "[2] Spec" in prompt
    assert "how do I roll back?" in prompt


def test_refusal_is_reported_not_raised(stub_anthropic):
    stub_anthropic.client.message = _Message("", stop_reason="refusal")
    result = answer_mod.answer("something disallowed", RESULTS)

    assert result["refusal"] is True
    assert "declined" in result["answer"]


def test_no_results_short_circuits_before_calling_the_model(stub_anthropic):
    result = answer_mod.answer("anything", [])
    assert result["model"] is None
    assert not stub_anthropic.captured, "should not have called the API"
