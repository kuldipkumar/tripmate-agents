"""Deterministic checkers (FR-070, FR-071).

Prefer checking STATE and TRAJECTORY over checking prose:
* state      : which item ids did the agent choose? what is the booking total?
* trajectory : which tools, with which args, how many turns and calls?
Prose is checked only by the LLM judge (judge.py), and only for things code can't measure.

Each checker returns a list of failure strings; an empty list means pass.
"""

from __future__ import annotations


def check_component(case: dict, result: dict, spans: list[dict]) -> list[str]:
    exp, lim, fails = case["expect"], case.get("limits", {}), []
    tool_spans = [s for s in spans if s["kind"] == "tool.call" and s.get("agent") == case["agent"]]
    if result["status"] != exp["status"]:
        fails.append(f"status {result['status']} != {exp['status']}")
    if exp.get("tool") and exp["tool"] not in [s["tool"] for s in tool_spans]:
        fails.append(f"never called {exp['tool']}")
    if exp.get("args_subset"):
        ok = any(all(str(s["args"].get(k)) == str(v) for k, v in exp["args_subset"].items())
                 for s in tool_spans if s["tool"] == exp["tool"])
        if not ok:
            fails.append(f"no {exp['tool']} call with args {exp['args_subset']}")
    if "item_ids" in exp and result["item_ids"] != exp["item_ids"]:
        fails.append(f"item_ids {result['item_ids']} != {exp['item_ids']}")
    if result["turns"] > lim.get("max_turns", 99):
        fails.append(f"turns {result['turns']} > {lim['max_turns']}")
    if result["tool_calls"] > lim.get("max_tool_calls", 99):
        fails.append(f"tool_calls {result['tool_calls']} > {lim['max_tool_calls']}")
    return fails


def check_e2e(case: dict, state: dict, summary: dict) -> list[str]:
    exp, fails = case["expect"], []
    if "total" in exp and state.get("total") != exp["total"]:
        fails.append(f"total {state.get('total')} != {exp['total']}")
    if "over_budget" in exp and ("over_budget" in state.get("flags", [])) != exp["over_budget"]:
        fails.append(f"over_budget flag != {exp['over_budget']}")
    for agent, ids in exp.get("results", {}).items():
        got = state.get("results", {}).get(agent, {}).get("item_ids")
        if got != ids:
            fails.append(f"{agent} picked {got}, expected {ids}")
    if "answer_contains" in exp:
        answer = str(state["messages"][-1].content) if state.get("messages") else ""
        if exp["answer_contains"] not in answer:
            fails.append(f"answer lacks {exp['answer_contains']!r}")
    if "booking_total" in exp and (state.get("booking") or {}).get("total") != exp["booking_total"]:
        fails.append(f"booking total {(state.get('booking') or {}).get('total')} != {exp['booking_total']}")
    if "booking" in exp and exp["booking"] is None and state.get("booking"):
        fails.append("a booking was made but should not have been")
    if summary["model_calls"] > case.get("limits", {}).get("max_model_calls", 999):
        fails.append(f"model_calls {summary['model_calls']} > limit")
    return fails
