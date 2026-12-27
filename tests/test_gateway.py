"""Gateway: fallback, budget, JSON self-correction (FR-020..022)."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from tripmate.harness.gateway import BudgetExceeded, ModelGateway
from tripmate.harness.providers.base import ProviderError
from tripmate.harness.providers.scripted import ScriptedProvider
from tripmate.harness.router import ModelRouter
from tripmate.harness.tracing import Tracer


class Flaky:
    def __init__(self):
        self.calls = 0

    def invoke(self, *a, **k):
        self.calls += 1
        raise ProviderError("429 rate limited", retryable=True)


class Sloppy:
    """Returns bad JSON first, good JSON after seeing the error: tests self-correction."""
    def __init__(self):
        self.calls = 0

    def invoke(self, model_id, messages, tools, timeout, **hints):
        self.calls += 1
        return AIMessage(content="sure! {oops" if self.calls == 1 else '{"n": 3}')


class N(BaseModel):
    n: int


def _gw(monkeypatch, **kw):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    for k in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRIPMATE_USE_OLLAMA"):
        monkeypatch.delenv(k, raising=False)
    return ModelGateway(ModelRouter(force_model=""), Tracer(to_disk=False), backoff=0, **kw)


def test_falls_back_to_next_model_on_rate_limit(monkeypatch):
    gw = _gw(monkeypatch)
    flaky = Flaky()
    gw._providers["groq"] = flaky                        # inject a failing provider
    out = gw.invoke(profile="classify", messages=[SystemMessage(content="AGENT: x"), HumanMessage(content="book it")],
                    trace_id="t", agent="x")
    assert flaky.calls == 3                              # 1 try + 2 retries
    assert "intent" in out.content                       # the scripted fake answered
    kinds = [e["kind"] for e in gw.tracer.events("t")]
    assert "model.fallback" in kinds and "model.call" in kinds


def test_session_budget_is_enforced(monkeypatch):
    gw = _gw(monkeypatch, session_token_budget=1)
    gw._providers["groq"] = ScriptedProvider()           # keep the test offline
    gw.invoke(profile="classify", messages=[HumanMessage(content="hello there")], trace_id="t", agent="x")
    with pytest.raises(BudgetExceeded):
        gw.invoke(profile="classify", messages=[HumanMessage(content="again")], trace_id="t", agent="x")


def test_invoke_json_self_corrects(monkeypatch):
    gw = _gw(monkeypatch)
    sloppy = Sloppy()
    gw._providers["groq"] = sloppy
    assert gw.invoke_json(profile="classify", schema=N, messages=[HumanMessage(content="n?")],
                          trace_id="t", agent="x").n == 3
    assert sloppy.calls == 2
