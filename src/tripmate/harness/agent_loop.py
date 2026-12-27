"""The agent loop: the heart of every agent harness.

An "agent" is just this loop:

    messages = [system prompt, brief]
    repeat up to max_turns:
        reply = model(messages, tools)          # via the gateway (routing, retries, budget)
        if reply has no tool calls:  return parse(reply)     # done
        for each tool call:
            guards (allowed? looping?)  ->  execute  ->  sanitise output  ->  append result
        compact context if it grew too big

Everything that makes it RELIABLE is harness code around the model: stop conditions, typed
final output, guards, truncation, compaction, tracing. LangGraph orchestrates *between*
agents (graph.py); this loop runs *inside* one agent node, so you can read every step.

Python concepts used here
-------------------------
* `for turn in range(1, n + 1)`: `range` is lazy and its end is exclusive.
* `for ... else`-free style: we `return` from inside the loop and fall through on timeout.
* `model_validate` / `model_dump_json` from pydantic for typed in/out.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import ValidationError

from tripmate.domain.models import AgentResult, Brief
from tripmate.harness.context import ContextManager, build_system_prompt
from tripmate.harness.core import Harness
from tripmate.harness.gateway import BudgetExceeded, _extract_json
from tripmate.harness.guards import LoopDetector
from tripmate.harness.tools import ToolContext


@dataclass(frozen=True)
class AgentSpec:
    name: str
    role: str
    tools: tuple[str, ...]            # least privilege: only these tools are exposed
    profile: str = "tool_use"         # task profile the model router uses


def run_agent(spec: AgentSpec, brief: Brief, h: Harness, trace_id: str, journey_id: str,
              memory_note: str = "") -> AgentResult:
    ctxm = ContextManager(h.settings.context_token_budget)
    loop_guard = LoopDetector()
    tctx = ToolContext(trace_id=trace_id, journey_id=journey_id, agent=spec.name, allowed_tools=set(spec.tools))
    schemas = h.executor.schemas_for(list(spec.tools))
    messages: list[BaseMessage] = [build_system_prompt(spec.name, spec.role, memory_note),
                                   HumanMessage(content=brief.model_dump_json())]
    h.tracer.span(trace_id, "agent.start", agent=spec.name, task=brief.task)
    tool_calls = 0

    for turn in range(1, h.settings.max_agent_turns + 1):
        try:
            ai = h.gateway.invoke(profile=spec.profile, messages=messages, tools=schemas,
                                  trace_id=trace_id, agent=spec.name)
        except BudgetExceeded as exc:
            return _end(h, trace_id, AgentResult(agent=spec.name, status="failed", notes=str(exc), turns=turn))
        messages.append(ai)

        # ---- stop condition 1: the model answered instead of calling a tool --------------
        if not ai.tool_calls:
            raw = _extract_json(str(ai.content))
            try:
                result = AgentResult.model_validate({**(raw or {}), "agent": spec.name})
                result.turns, result.tool_calls = turn, tool_calls
                return _end(h, trace_id, result)
            except ValidationError as exc:     # self-correction: show the model its mistake
                h.tracer.span(trace_id, "agent.bad_final", agent=spec.name, error=str(exc)[:200])
                messages.append(HumanMessage(content=f"Invalid final JSON: {exc}. Reply with ONLY the JSON object."))
                continue

        # ---- otherwise: run each requested tool through the guards ------------------------
        for call in ai.tool_calls:
            name, args = call["name"], call.get("args", {})
            tool_calls += 1
            allowed = h.output_guard.check(name, tctx.allowed_tools)
            if not allowed.ok:
                h.tracer.span(trace_id, "guard.output", agent=spec.name, tool=name, reason=allowed.reason)
                payload = {"error": "tool_not_allowed", "details": allowed.reason}
            else:
                looping = loop_guard.record(name, args)
                if not looping.ok:     # stop condition 2: stuck in a loop
                    h.tracer.span(trace_id, "guard.loop", agent=spec.name, reason=looping.reason)
                    return _end(h, trace_id, AgentResult(agent=spec.name, status="failed", turns=turn,
                                                         tool_calls=tool_calls, notes=f"escalated: {looping.reason}"))
                payload = h.executor.execute(name, args, tctx)
                payload, flags = h.injection.sanitize_tool_output(payload)
                if flags:
                    h.tracer.span(trace_id, "guard.injection", agent=spec.name, tool=name, samples=flags)
            messages.append(ctxm.tool_message(payload, call["id"], name))

        messages = ctxm.compact_if_needed(messages, h.gateway, trace_id, spec.name)

    # ---- stop condition 3: out of turns ---------------------------------------------------
    return _end(h, trace_id, AgentResult(agent=spec.name, status="failed", turns=h.settings.max_agent_turns,
                                         tool_calls=tool_calls, notes="max turns reached"))


def _end(h: Harness, trace_id: str, result: AgentResult) -> AgentResult:
    h.tracer.span(trace_id, "agent.end", agent=result.agent, status=result.status, item_ids=result.item_ids,
                  cost=result.cost, turns=result.turns, tool_calls=result.tool_calls)
    return result
