"""Terminal demo: `python -m tripmate.cli "3 days in Goa from Pune, 9-11 Jan, under Rs 40000"`.

Runs plan -> "book it" -> approval in the terminal and prints a trace summary. With no API
keys in .env, every route falls back to the scripted model, so this works offline.
"""

from __future__ import annotations

import sys
import uuid

from langgraph.checkpoint.memory import InMemorySaver

from tripmate.graph import build_graph, pending_interrupt, resume, user_turn
from tripmate.harness.core import build_harness


def main() -> None:
    text = " ".join(sys.argv[1:]) or "3 days in Goa from Pune, 9-11 Jan, under Rs 40000, beach hotel"
    h = build_harness()
    graph = build_graph(h, InMemorySaver())
    tid = f"cli-{uuid.uuid4().hex[:6]}"

    print(f"\n> {text}\n")
    state = user_turn(graph, tid, text)
    print(state["messages"][-1].content, "\n")

    print("> book it\n")
    user_turn(graph, tid, "book it")
    ask = pending_interrupt(graph, tid)
    if ask:
        p = ask["proposal"]
        yes = input(f"Approve booking of {len(p['hold_ids'])} holds for ₹{p['total']:,}? [y/N] ").strip().lower() == "y"
        state = resume(graph, tid, approved=yes, by="cli-user")
        print("\n" + state["messages"][-1].content)

    s = h.tracer.summary(tid)
    print(f"\ntrace {tid}: {s['model_calls']} model calls, {s['tool_calls']} tool calls, {s['tokens']} tokens, "
          f"${s['cost_usd']}, guard flags: {len(s['guard_flags'])}  ->  runtime/traces/{tid}.jsonl")


if __name__ == "__main__":
    main()
