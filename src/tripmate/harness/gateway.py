"""Model gateway (FR-020..022): the ONLY door to any LLM.

Agents never import a provider. They call:

    gateway.invoke(profile="tool_use", messages=..., tools=..., agent="flights", trace_id=...)

and the gateway does everything around the call:

    route (router.py) -> budget check -> cache lookup -> provider call with timeout
      -> retry with exponential backoff -> fall back to the next model -> record tokens,
         cost and latency -> trace span

That centralisation is the point. Rate limits, cost caps, provider swaps and observability
are handled once, here, instead of being scattered through agent code.

Python concepts used here
-------------------------
* Exceptions as control flow: `try / except ProviderError` decides whether to retry or fall back.
* `time.sleep(backoff * 2 ** attempt)`: exponential backoff (0.5s, 1s, 2s...).
* `hashlib.sha256` to build a cache key from the request.
* `json.loads` inside `invoke_json`, with a self-correction loop when the model returns bad JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from tripmate.harness.providers.anthropic import AnthropicProvider
from tripmate.harness.providers.base import ProviderError
from tripmate.harness.providers.openai_compat import OpenAICompatProvider
from tripmate.harness.providers.replay import RecordingProvider, ReplayProvider
from tripmate.harness.providers.scripted import ScriptedProvider
from tripmate.harness.router import ModelChoice, ModelRouter
from tripmate.harness.tracing import Tracer

T = TypeVar("T", bound=BaseModel)  # a "type variable": invoke_json returns whatever model class you pass


class BudgetExceeded(Exception):
    pass


def estimate_tokens(messages: list[BaseMessage] | str) -> int:
    """~4 characters per token: a common rule of thumb when the provider reports no usage."""
    text = messages if isinstance(messages, str) else " ".join(str(m.content) for m in messages)
    return max(1, len(text) // 4)


class ModelGateway:
    def __init__(self, router: ModelRouter, tracer: Tracer, session_token_budget: int = 200_000,
                 max_retries: int = 2, backoff: float = 0.5, timeout: float = 45.0,
                 record_to: str | None = None, replay_from: str | None = None) -> None:
        self.router, self.tracer = router, tracer
        self.session_token_budget = session_token_budget
        self.max_retries, self.backoff, self.timeout = max_retries, backoff, timeout
        self.record_to = record_to or os.environ.get("TRIPMATE_RECORD")
        self.replay = ReplayProvider(replay_from) if replay_from else None
        self._providers: dict[str, Any] = {}
        self._cache: dict[str, AIMessage] = {}
        self._used: dict[str, int] = {}          # trace_id -> tokens used
        self._lock = threading.Lock()

    # -- provider factory --------------------------------------------------------------------
    def _provider(self, choice: ModelChoice):
        if self.replay is not None:
            return self.replay
        if choice.provider not in self._providers:
            cfg = choice.provider_cfg
            if choice.kind == "openai_compat":
                p: Any = OpenAICompatProvider(cfg["base_url"], cfg.get("api_key_env"))
            elif choice.kind == "anthropic":
                p = AnthropicProvider(cfg["api_key_env"])
            elif choice.kind == "scripted":
                p = ScriptedProvider()
            else:
                raise ValueError(f"unknown provider kind {choice.kind}")
            if self.record_to and choice.kind != "scripted":
                p = RecordingProvider(p, self.record_to)
            self._providers[choice.provider] = p
        return self._providers[choice.provider]

    def tokens_used(self, trace_id: str) -> int:
        return self._used.get(trace_id, 0)

    # -- the main entry point -----------------------------------------------------------------
    def invoke(self, *, profile: str, messages: list[BaseMessage], trace_id: str, agent: str,
               tools: list[dict] | None = None, difficulty: str | None = None) -> AIMessage:
        # `*` in the signature forces keyword arguments: invoke(profile=..., ...) reads clearly.
        if self.tokens_used(trace_id) >= self.session_token_budget:
            self.tracer.span(trace_id, "guard.budget", agent=agent, used=self.tokens_used(trace_id))
            raise BudgetExceeded(f"session used {self.tokens_used(trace_id)} tokens")

        decision = self.router.route(profile, needs_tools=bool(tools), min_context=estimate_tokens(messages),
                                     difficulty=difficulty)
        self.tracer.span(trace_id, "route", agent=agent, profile=profile, reason=decision.reason,
                         chain=[c.alias for c in decision.chain], skipped=decision.skipped)

        cache_key = hashlib.sha256(json.dumps(
            [profile, [(m.type, str(m.content), getattr(m, "tool_calls", None)) for m in messages],
             [t["function"]["name"] for t in tools or []]], default=str).encode()).hexdigest()

        last_error: Exception | None = None
        for choice in decision.chain:                     # walk the fallback chain
            if cache_key + choice.alias in self._cache:
                self.tracer.span(trace_id, "model.cache_hit", agent=agent, model=choice.alias)
                return self._cache[cache_key + choice.alias]
            provider = self._provider(choice)
            for attempt in range(self.max_retries + 1):
                start = time.perf_counter()
                try:
                    out = provider.invoke(choice.model_id, messages, tools, self.timeout, profile=profile)
                except ProviderError as exc:
                    last_error = exc
                    self.router.breaker.record(choice.provider, ok=False)
                    self.tracer.span(trace_id, "model.error", agent=agent, model=choice.alias,
                                     attempt=attempt, error=str(exc)[:300], retryable=exc.retryable)
                    if not exc.retryable:
                        break                              # don't retry a 400; go to the next model
                    time.sleep(self.backoff * (2 ** attempt))
                    continue
                self.router.breaker.record(choice.provider, ok=True)
                self._account(trace_id, agent, profile, choice, messages, out, time.perf_counter() - start)
                self._cache[cache_key + choice.alias] = out
                return out
            self.tracer.span(trace_id, "model.fallback", agent=agent, from_model=choice.alias)
        raise RuntimeError(f"all models failed for profile {profile}: {last_error}")

    def _account(self, trace_id: str, agent: str, profile: str, choice: ModelChoice,
                 messages: list[BaseMessage], out: AIMessage, seconds: float) -> None:
        usage = getattr(out, "usage_metadata", None) or {}
        tin = usage.get("input_tokens") or estimate_tokens(messages)
        tout = usage.get("output_tokens") or estimate_tokens(str(out.content) + json.dumps(out.tool_calls))
        cost = (tin * choice.cfg.get("price_in", 0) + tout * choice.cfg.get("price_out", 0)) / 1_000_000
        with self._lock:
            self._used[trace_id] = self._used.get(trace_id, 0) + tin + tout
        self.tracer.span(trace_id, "model.call", agent=agent, profile=profile, model=choice.alias,
                         model_id=choice.model_id, tokens=tin + tout, tokens_in=tin, tokens_out=tout,
                         cost_usd=round(cost, 6), latency_ms=round(seconds * 1000, 1),
                         tool_calls=[c["name"] for c in out.tool_calls])

    # -- structured output with self-correction ----------------------------------------------
    def invoke_json(self, *, profile: str, messages: list[BaseMessage], schema: type[T], trace_id: str,
                    agent: str, retries: int = 1) -> T:
        """Ask for JSON, validate it with pydantic, and on failure show the model its error once.

        This 'validate, then feed the error back' loop is one of the most useful harness patterns:
        weaker models often fix their output when they see the exact validation message.
        """
        msgs = list(messages)
        for attempt in range(retries + 1):
            out = self.invoke(profile=profile, messages=msgs, trace_id=trace_id, agent=agent)
            raw = _extract_json(str(out.content))
            try:
                return schema.model_validate(raw)
            except (ValidationError, TypeError) as exc:
                self.tracer.span(trace_id, "model.invalid_json", agent=agent, attempt=attempt, error=str(exc)[:300])
                msgs += [out, HumanMessage(content=f"Your reply was not valid. Error: {exc}. "
                                                   f"Reply again with ONLY a JSON object.")]
        raise ValueError(f"{agent}: model never produced valid {schema.__name__}")


def _extract_json(text: str) -> Any:
    """Models often wrap JSON in ```json fences or chatter; pull out the first {...} block."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None
