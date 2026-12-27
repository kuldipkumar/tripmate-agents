"""Model router (FR-010..014): decides WHICH MODEL serves each LLM call.

Don't confuse this with agent routing (which AGENT handles a step; that lives in graph.py).

Inputs  : task profile ("tool_use", "classify", ...) + required capabilities.
Config  : config/models.yaml (routes = ordered fallback chains of model aliases).
Output  : RouteDecision(primary model, fallbacks, human-readable reason).

The router is a PURE decision function plus a little state (the circuit breaker). It never
calls a model itself, which makes it trivial to unit-test (tests/test_router.py).

Run `python -m tripmate.harness.router` to print which models your .env enables.

Python concepts used here
-------------------------
* `@dataclass`: auto-generates __init__/__repr__ for simple data holders.
* `enum`-like constants via `Literal` in type hints.
* `time.monotonic()`: a clock that never jumps backwards; good for cooldown timers.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from tripmate.settings import env_has, get_settings

PROFILES = ("classify", "extract", "plan", "tool_use", "summarise", "reason", "judge")


@dataclass
class ModelChoice:
    alias: str
    provider: str
    kind: str          # openai_compat | anthropic | scripted
    model_id: str
    cfg: dict          # full model config (prices, capabilities)
    provider_cfg: dict


@dataclass
class RouteDecision:
    profile: str
    chain: list[ModelChoice]          # primary first, then fallbacks
    reason: str
    skipped: dict[str, str] = field(default_factory=dict)  # alias -> why it was skipped

    @property
    def primary(self) -> ModelChoice:
        return self.chain[0]


class CircuitBreaker:
    """Skip a provider for `cooldown` seconds after N consecutive failures."""

    def __init__(self, failures_to_open: int = 3, cooldown: float = 60.0) -> None:
        self.failures_to_open, self.cooldown = failures_to_open, cooldown
        self._fails: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        opened = self._opened_at.get(provider)
        if opened is None:
            return False
        if time.monotonic() - opened > self.cooldown:   # cooldown over: "half-open", try again
            self._opened_at.pop(provider)
            self._fails[provider] = 0
            return False
        return True

    def record(self, provider: str, ok: bool) -> None:
        if ok:
            self._fails[provider] = 0
            return
        self._fails[provider] = self._fails.get(provider, 0) + 1
        if self._fails[provider] >= self.failures_to_open:
            self._opened_at[provider] = time.monotonic()


class ModelRouter:
    def __init__(self, config: dict | None = None, force_model: str | None = None) -> None:
        settings = get_settings()
        self.config = config or settings.models
        self.force_model = force_model if force_model is not None else settings.force_model
        cb = self.config.get("circuit_breaker", {})
        self.breaker = CircuitBreaker(cb.get("failures_to_open", 3), cb.get("cooldown_seconds", 60))

    # -- helpers ---------------------------------------------------------------------------
    def _choice(self, alias: str) -> ModelChoice:
        m = self.config["models"][alias]
        p = self.config["providers"][m["provider"]]
        return ModelChoice(alias, m["provider"], p["kind"], m["id"], m, p)

    def _available(self, alias: str, needs_tools: bool, min_context: int) -> str | None:
        """Return None if usable, else a short reason why not."""
        c = self._choice(alias)
        if not env_has(c.provider_cfg.get("api_key_env")):
            return f"no {c.provider_cfg.get('api_key_env')}"
        opt_in = c.provider_cfg.get("opt_in_env")
        if opt_in and not os.environ.get(opt_in):
            return f"{opt_in} not set"
        if needs_tools and not c.cfg.get("tools"):
            return "no tool calling"
        if c.cfg.get("context", 0) < min_context:
            return "context too small"
        if self.breaker.is_open(c.provider):
            return "circuit open"
        return None

    # -- the decision ----------------------------------------------------------------------
    def route(self, profile: str, needs_tools: bool = False, min_context: int = 0,
              difficulty: str | None = None) -> RouteDecision:
        if profile not in PROFILES:
            raise ValueError(f"unknown task profile {profile!r}; expected one of {PROFILES}")

        if self.force_model:  # tests/evals pin everything to one model (e.g. the scripted fake)
            return RouteDecision(profile, [self._choice(self.force_model)], f"forced={self.force_model}")

        aliases = list(self.config["routes"][profile])
        adaptive = self.config.get("adaptive", {})
        if adaptive.get("enabled") and difficulty == "hard" and profile in adaptive.get("upgrade_to", {}):
            aliases = adaptive["upgrade_to"][profile] + [a for a in aliases if a not in adaptive["upgrade_to"][profile]]

        chain, skipped = [], {}
        for alias in aliases:
            why = self._available(alias, needs_tools, min_context)
            if why:
                skipped[alias] = why
            else:
                chain.append(self._choice(alias))
        if not chain:
            raise RuntimeError(f"no model available for profile {profile!r}: {skipped}")
        reason = f"profile={profile} -> {chain[0].alias} ({chain[0].provider}/{chain[0].model_id})"
        if difficulty:
            reason += f" difficulty={difficulty}"
        return RouteDecision(profile, chain, reason, skipped)


if __name__ == "__main__":  # `python -m tripmate.harness.router`: a quick self-check
    r = ModelRouter(force_model="")
    for prof in PROFILES:
        d = r.route(prof, needs_tools=prof == "tool_use")
        print(f"{prof:10s} -> {[c.alias for c in d.chain]}   skipped={d.skipped}")
