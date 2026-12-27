"""LangGraph wiring: AGENT ROUTING (which agent runs next) and human-in-the-loop.

                    ┌──────────► planner ──Send×N──► specialist ──► merge ──► END
 START ─► intake ───┤   (plan)            (parallel fan-out)
                    ├──────────► prepare_booking ─► approval_gate ─┬─► confirm ─► END
                    │   (book)       (holds)        (interrupt!)   └─► rejected ─► END
                    └──────────► respond ─► END   (chat / missing info)

Key LangGraph ideas you'll see here
-----------------------------------
* `StateGraph(TripState)`: nodes are functions that take state and return a PARTIAL update.
* Reducers (`Annotated[dict, merge]`): parallel specialists each write `results`; the
  reducer merges their dicts instead of the last writer winning.
* `Send(node, payload)`: dynamic fan-out. The planner decides at runtime how many
  specialists to run, and they run in parallel.
* `interrupt(value)`: pauses the graph, saves a checkpoint, and returns control to the
  caller (the web UI). `Command(resume=...)` continues from exactly that point, even after
  a server restart, because the checkpoint lives in SQLite.
* `config["configurable"]["thread_id"]`: one conversation = one thread = one trace id.

Python concepts used here
-------------------------
* `TypedDict` with `total=False`: a dict type whose keys are all optional.
* `Annotated[T, fn]`: attaches extra metadata (here the reducer function) to a type hint.
* Closures: `build_graph(h)` defines node functions that capture the Harness `h`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, Send, interrupt

from tripmate.agents import concierge
from tripmate.agents.specs import BOOKING, SPECIALISTS
from tripmate.domain.models import AgentResult, BookingProposal, Brief, TripRequest
from tripmate.harness.agent_loop import run_agent
from tripmate.harness.core import Harness
from tripmate.harness.memory import PreferenceStore
from tripmate.harness.tools import ToolContext


def merge_dicts(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}     # dict unpacking: later keys win


class TripState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # chat transcript (user + assistant)
    traveller: str
    intent: str
    request: dict | None                                  # TripRequest as JSON-able dict
    plan: list[str]
    results: Annotated[dict[str, dict], merge_dicts]      # agent name -> AgentResult dict
    proposal: dict | None
    approval: dict | None
    booking: dict | None
    total: int
    flags: Annotated[list[str], operator.add]             # list concatenation reducer


def _tid(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def build_graph(h: Harness, checkpointer: Any = None):
    # ---------------------------------------------------------------------------- nodes
    def intake(state: TripState, config: RunnableConfig) -> dict:
        tid = _tid(config)
        text = str(state["messages"][-1].content)
        flags = []
        scan = h.injection.scan(text)
        if not scan.ok:                                   # FR-050 on user input
            h.tracer.span(tid, "guard.injection", agent="intake", source="user", reason=scan.reason)
            flags.append("user_injection")
        intent = concierge.classify(h, text, tid)
        update: dict = {"intent": intent, "flags": flags}
        if intent == "plan":
            draft = concierge.extract(h, text, tid)
            if draft.dest and draft.start and draft.end:
                update["request"] = TripRequest(**{k: v for k, v in draft.model_dump().items() if v is not None}
                                                ).model_dump(mode="json")
                update["results"] = {}                    # new trip: forget old results
            else:
                update["request"] = None
        return update

    def route_intake(state: TripState) -> str:
        if state.get("intent") == "plan" and state.get("request"):
            return "planner"
        if state.get("intent") == "book" and state.get("results"):
            return "prepare_booking"
        return "respond"

    def respond(state: TripState) -> dict:
        if state.get("intent") == "book":
            msg = "There's nothing to book yet. Tell me about a trip first, e.g. *3 days in Goa from Pune, 9-11 Jan, under Rs 40000*."
        elif state.get("intent") == "plan":
            msg = "I need a destination and dates, e.g. *Goa from Pune, 9-11 Jan*."
        else:
            msg = "Hi! I'm TripMate. Describe a trip (where, from where, dates, budget) and I'll plan it."
        return {"messages": [AIMessage(content=msg)]}

    def planner(state: TripState, config: RunnableConfig) -> dict:
        req = TripRequest(**state["request"])
        return {"plan": concierge.plan(h, req, _tid(config))}

    def fan_out(state: TripState) -> list[Send]:
        # One Send per specialist: LangGraph runs them in PARALLEL (a "map" step).
        return [Send("specialist", {"agent_name": a, "request": state["request"],
                                    "traveller": state.get("traveller", "demo")}) for a in state["plan"]]

    def specialist(payload: dict, config: RunnableConfig) -> dict:
        tid, name = _tid(config), payload["agent_name"]
        req = TripRequest(**payload["request"])
        prefs = h.prefs.get(payload["traveller"])
        if not req.hotel_type and prefs.hotel_type:       # long-term memory fills gaps (FR-043)
            req = req.model_copy(update={"hotel_type": prefs.hotel_type})
        result = run_agent(SPECIALISTS[name], concierge.brief_for(name, req, prefs), h, tid,
                           journey_id=f"{tid}:{name}", memory_note=PreferenceStore.as_note(prefs))
        return {"results": {name: result.model_dump()}}

    def merge(state: TripState, config: RunnableConfig) -> dict:
        req = TripRequest(**state["request"])
        results = {k: AgentResult(**v) for k, v in state["results"].items()}
        text, total, over = concierge.compose_answer(h, req, results)
        h.tracer.span(_tid(config), "merge", agent="concierge", total=total, over_budget=over)
        return {"messages": [AIMessage(content=text)], "total": total, "flags": ["over_budget"] if over else []}

    def prepare_booking(state: TripState, config: RunnableConfig) -> dict:
        tid = _tid(config)
        req = TripRequest(**state["request"])
        ids = [i for k in ("flights", "hotels") for i in state["results"].get(k, {}).get("item_ids", [])]
        brief = Brief(task="Hold these items", request=req, item_ids=ids)
        res = run_agent(BOOKING, brief, h, tid, journey_id=f"{tid}:booking")
        holds = [h.store.get_hold(x) for x in res.item_ids if x.startswith("HOLD-")]
        total = sum(x.amount for x in holds)              # deterministic total from the core
        proposal = BookingProposal(hold_ids=[x.hold_id for x in holds], total=total,
                                   summary=f"{len(holds)} holds for {req.dest}, {req.start} to {req.end}")
        return {"proposal": proposal.model_dump()}

    def approval_gate(state: TripState) -> dict:
        # interrupt() pauses HERE. On resume, this node re-runs from the top, and
        # interrupt() returns the human's answer instead of pausing. Keep it side-effect free.
        decision = interrupt({"type": "approval", "proposal": state["proposal"]})
        return {"approval": decision}

    def route_approval(state: TripState) -> str:
        return "confirm" if (state.get("approval") or {}).get("approved") else "rejected"

    def confirm(state: TripState, config: RunnableConfig) -> dict:
        tid = _tid(config)
        p = BookingProposal(**state["proposal"])
        # The deterministic core moves the money: no model in this step.
        ctx = ToolContext(trace_id=tid, journey_id=f"{tid}:confirm", agent="booking-core",
                          allowed_tools={"confirm_booking"}, approved=True)
        out = h.executor.execute("confirm_booking", {"hold_ids": p.hold_ids, "total": p.total}, ctx)
        if "error" in out:
            return {"messages": [AIMessage(content=f"Booking failed: {out}")], "booking": None}
        approver = (state.get("approval") or {}).get("by", "approver")
        return {"booking": out, "messages": [AIMessage(
            content=f"✅ Booked! Reference **{out['ref']}**, total ₹{out['total']:,}. Approved by {approver}.")]}

    def rejected(state: TripState) -> dict:
        return {"messages": [AIMessage(content="Booking not approved. The holds will expire. Want changes?")]}

    # ---------------------------------------------------------------------------- edges
    g = StateGraph(TripState)
    for name, fn in [("intake", intake), ("respond", respond), ("planner", planner), ("specialist", specialist),
                     ("merge", merge), ("prepare_booking", prepare_booking), ("approval_gate", approval_gate),
                     ("confirm", confirm), ("rejected", rejected)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_intake, ["planner", "prepare_booking", "respond"])
    g.add_conditional_edges("planner", fan_out, ["specialist"])
    g.add_edge("specialist", "merge")                  # merge waits for ALL parallel branches
    g.add_edge("merge", END)
    g.add_edge("respond", END)
    g.add_edge("prepare_booking", "approval_gate")
    g.add_conditional_edges("approval_gate", route_approval, ["confirm", "rejected"])
    g.add_edge("confirm", END)
    g.add_edge("rejected", END)
    return g.compile(checkpointer=checkpointer)


# ------------------------------------------------------------------------- convenience API
def user_turn(graph, thread_id: str, text: str, traveller: str = "demo") -> dict:
    """Send one user message; returns the final state (may contain an `__interrupt__`)."""
    cfg = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"messages": [HumanMessage(content=text)], "traveller": traveller}, cfg)


def resume(graph, thread_id: str, approved: bool, by: str = "approver") -> dict:
    cfg = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume={"approved": approved, "by": by}), cfg)


def pending_interrupt(graph, thread_id: str) -> dict | None:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in snap.tasks:
        for intr in getattr(task, "interrupts", ()):
            return intr.value
    return None
