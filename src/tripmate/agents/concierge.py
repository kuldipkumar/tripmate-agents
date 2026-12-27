"""Concierge (FR-001, FR-003, FR-004): the supervisor. It understands, plans and merges,
but holds NO business tools.

It uses three task profiles, so the model router can send each step to a different model:
    classify -> what does the user want?          (cheap, fast model)
    extract  -> turn the sentence into a TripRequest (cheap model, strict JSON)
    plan     -> which specialists are needed?      (strong model)
The final answer is composed DETERMINISTICALLY from typed results: prices are added up by
code, not by a model, because models are bad at arithmetic and we must not misquote money.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from tripmate.agents.specs import SPECIALISTS
from tripmate.domain import inventory
from tripmate.domain.models import AgentResult, Brief, Preferences, TripRequest
from tripmate.harness.core import Harness


class IntentOut(BaseModel):
    intent: Literal["plan", "book", "chat"]


class TripDraft(BaseModel):
    """Like TripRequest but every field optional: the model may not find them all."""
    origin: str | None = None
    dest: str | None = None
    start: date | None = None
    end: date | None = None
    budget: int | None = None
    hotel_type: str | None = None


class PlanOut(BaseModel):
    agents: list[str] = Field(description="subset of: flights, hotels, itinerary")
    reason: str = ""


CODES = ", ".join(f"{name}={code}" for code, name in inventory.city_codes().items())


def classify(h: Harness, text: str, trace_id: str) -> str:
    out = h.gateway.invoke_json(profile="classify", schema=IntentOut, trace_id=trace_id, agent="concierge", messages=[
        SystemMessage(content='AGENT: concierge\nClassify the user message. Reply JSON {"intent": "plan|book|chat"}. '
                              '"book" = user wants to confirm/book the proposed trip.'),
        HumanMessage(content=text)])
    return out.intent


def extract(h: Harness, text: str, trace_id: str) -> TripDraft:
    return h.gateway.invoke_json(profile="extract", schema=TripDraft, trace_id=trace_id, agent="concierge", messages=[
        SystemMessage(content=f"AGENT: concierge\nExtract trip details as JSON with keys origin, dest, start, end "
                              f"(YYYY-MM-DD), budget (int rupees or null), hotel_type (or null). "
                              f"Use these IATA codes: {CODES}. Today is {date.today().isoformat()}."),
        HumanMessage(content=text)])


def plan(h: Harness, request: TripRequest, trace_id: str) -> list[str]:
    out = h.gateway.invoke_json(profile="plan", schema=PlanOut, trace_id=trace_id, agent="concierge", messages=[
        SystemMessage(content='AGENT: concierge\nDecide which specialists are needed. Available: flights, hotels, '
                              'itinerary. Reply JSON {"agents": [...], "reason": "..."}'),
        HumanMessage(content=request.model_dump_json())])
    agents = [a for a in out.agents if a in SPECIALISTS] or list(SPECIALISTS)   # never trust names blindly
    h.tracer.span(trace_id, "plan", agent="concierge", agents=agents, reason=out.reason)
    return agents


def brief_for(agent: str, request: TripRequest, prefs: Preferences) -> Brief:
    """Typed hand-off (FR-003). Budget is split by simple rules so each agent has a cap."""
    shares = {"flights": 0.45, "hotels": 0.45, "itinerary": 0.10}
    share = int(request.budget * shares[agent]) if request.budget else None
    tasks = {"flights": "Find round-trip flights", "hotels": "Find a hotel for all nights",
             "itinerary": "Plan the days"}
    return Brief(task=tasks[agent], request=request, preferences=prefs, budget_share=share)


def compose_answer(h: Harness, request: TripRequest, results: dict[str, AgentResult]) -> tuple[str, int, bool]:
    """Deterministic merge (FR-004). Returns (text, total, over_budget)."""
    lines, total = [], 0
    city = inventory.city_codes()
    lines.append(f"**Trip: {city.get(request.origin, request.origin)} → {city.get(request.dest, request.dest)}, "
                 f"{request.start:%d %b} – {request.end:%d %b} ({request.nights} nights)**")
    f = results.get("flights")
    if f and f.status == "ok":
        legs = [inventory.price_of(i) for i in f.item_ids]       # re-price from the core, not the model
        total += sum(legs)
        lines.append(f"✈️ Flights: {', '.join(f.item_ids)}: ₹{sum(legs):,}")
    hotel = results.get("hotels")
    if hotel and hotel.status == "ok" and hotel.item_ids:
        cost = inventory.price_of(hotel.item_ids[0]) * request.nights
        total += cost
        lines.append(f"🏨 Hotel: {hotel.notes or hotel.item_ids[0]}: ₹{cost:,}")
    it = results.get("itinerary")
    if it and it.status == "ok":
        lines.append("🗺️ Itinerary: " + it.notes)
    for r in results.values():
        if r.status != "ok":
            lines.append(f"⚠️ {r.agent}: {r.status}, {r.notes}")
    verdict = h.budget.check(total, request.budget)
    lines.append(f"**Total: ₹{total:,}**" + (f" (budget ₹{request.budget:,})" if request.budget else ""))
    if not verdict.ok:
        lines.append(f"This is over your budget: {verdict.reason}. Shall I look for cheaper options, "
                     f"or do you want to book anyway?")
    else:
        lines.append('Say **"book it"** to place holds and request approval.')
    return "\n\n".join(lines), total, not verdict.ok
