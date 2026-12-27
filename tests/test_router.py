"""Model router: pure decisions, so tests need no network (FR-010..014)."""
import pytest

from tripmate.harness.router import ModelRouter


@pytest.fixture
def keys(monkeypatch):
    """monkeypatch: pytest's tool to change env vars/attributes and undo it after the test."""
    for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRIPMATE_USE_OLLAMA"):
        monkeypatch.delenv(k, raising=False)

    def set_keys(*names):
        for n in names:
            monkeypatch.setenv(n, "test-not-a-real-key")
    return set_keys


def test_no_keys_falls_back_to_fake(keys):
    d = ModelRouter(force_model="").route("tool_use", needs_tools=True)
    assert d.primary.alias == "fake"
    assert d.skipped["tool-capable"] == "no GROQ_API_KEY"


def test_profile_picks_different_models(keys):
    keys("GROQ_API_KEY", "GEMINI_API_KEY")
    r = ModelRouter(force_model="")
    assert r.route("classify").primary.alias == "fast-small"
    assert r.route("tool_use", needs_tools=True).primary.alias == "tool-capable"
    assert r.route("judge").primary.alias == "long-context"


def test_circuit_breaker_skips_failing_provider(keys):
    keys("GROQ_API_KEY", "OPENROUTER_API_KEY")
    r = ModelRouter(force_model="")
    for _ in range(3):
        r.breaker.record("groq", ok=False)
    d = r.route("tool_use", needs_tools=True)
    assert d.primary.alias == "free-router" and d.skipped["tool-capable"] == "circuit open"


def test_force_model_and_unknown_profile(keys):
    assert ModelRouter(force_model="fake").route("plan").reason == "forced=fake"
    with pytest.raises(ValueError):
        ModelRouter(force_model="").route("dance")
