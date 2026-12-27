"""Scripted provider: a deterministic, offline stand-in for an LLM.

Why have a fake model at all?
* Tests and evals must be free, fast and repeatable (NFR-03). A real model is none of those.
* It proves the HARNESS works independently of model quality. If an eval fails with the
  scripted brain, the bug is in our code, not in the model.
* It lets you run the whole app (web UI included) with zero API keys.

It "thinks" with plain rules: it reads the agent name from the system prompt and the task
profile from `hints`, then returns exactly what a well-behaved model would: either a tool
call or a final JSON answer.

Python concepts used here
-------------------------
* `re` regular expressions for parsing ("9-11 Jan", "Rs 40,000").
* `match` statements (Python 3.10+): a readable multi-way branch on a value.
* `isinstance(m, ToolMessage)`: check an object's type at runtime.
* `uuid4()`: random ids for tool calls.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
CITY_TO_CODE = {"pune": "PNQ", "goa": "GOI", "mumbai": "BOM", "bombay": "BOM", "delhi": "DEL",
                "jaipur": "JAI", "bengaluru": "BLR", "bangalore": "BLR"}
HOTEL_TYPES = ("beach", "heritage", "budget", "business", "boutique")


def _agent_of(messages: list[BaseMessage]) -> str:
    for m in messages:
        if isinstance(m, SystemMessage):
            found = re.search(r"AGENT:\s*(\w+)", str(m.content))
            if found:
                return found.group(1)
    return "unknown"


def _last_human(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):     # reversed() iterates from the end without copying
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _tool_results(messages: list[BaseMessage]) -> list[tuple[str, Any]]:
    """[(tool_name, parsed_json_content), ...] for every tool result seen so far."""
    out = []
    for m in messages:
        if isinstance(m, ToolMessage):
            try:
                out.append((m.name or "", json.loads(str(m.content))))
            except json.JSONDecodeError:
                out.append((m.name or "", str(m.content)))
    return out


def _brief(messages: list[BaseMessage]) -> dict:
    for m in messages:
        if isinstance(m, HumanMessage):
            try:
                return json.loads(str(m.content))
            except json.JSONDecodeError:
                continue
    return {}


def _call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}])


def _final(payload: dict) -> AIMessage:
    return AIMessage(content=json.dumps(payload))


# --- Concierge behaviours -------------------------------------------------------------------
def extract_request(text: str, today: date | None = None) -> dict:
    """Turn 'Goa from Pune, 9-11 Jan, under Rs 40000, beach hotel' into TripRequest fields."""
    today = today or date.today()
    t = text.lower()
    cities = [(t.find(name), code) for name, code in CITY_TO_CODE.items() if name in t]
    origin = dest = None
    m_from = re.search(r"from\s+(\w+)", t)
    if m_from and m_from.group(1) in CITY_TO_CODE:
        origin = CITY_TO_CODE[m_from.group(1)]
    others = [code for _, code in sorted(cities) if code != origin]
    dest = others[0] if others else None
    origin = origin or "PNQ"  # sensible default for the demo

    start = end = None
    m = re.search(r"(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\s*([a-z]{3})", t)
    if m:
        d1, d2, mon = int(m.group(1)), int(m.group(2)), MONTHS.get(m.group(3)[:3])
        if mon:
            year = today.year + (1 if mon < today.month else 0)
            start, end = date(year, mon, d1), date(year, mon, d2)
    m_budget = re.search(r"(?:rs\.?|₹|inr)\s*([\d,]+)\s*(k)?|([\d,]+)\s*(k)\b", t)
    budget = None
    if m_budget:
        num = (m_budget.group(1) or m_budget.group(3)).replace(",", "")
        budget = int(num) * (1000 if (m_budget.group(2) or m_budget.group(4)) else 1)
    hotel_type = next((h for h in HOTEL_TYPES if h in t), None)
    return {"origin": origin, "dest": dest, "start": start.isoformat() if start else None,
            "end": end.isoformat() if end else None, "budget": budget, "hotel_type": hotel_type}


def classify_intent(text: str) -> str:
    t = text.lower()
    if re.search(r"\b(book|confirm|go ahead|reserve)\b", t):
        return "book"
    if re.search(r"\b(trip|days?|flight|hotel|from|to|visit)\b", t):
        return "plan"
    return "chat"


class ScriptedProvider:
    """Deterministic 'brain' keyed by (task profile, agent)."""

    def __init__(self, today: date | None = None) -> None:
        self.today = today

    def invoke(self, model_id: str, messages: list[BaseMessage], tools: list[dict] | None,
               timeout: float, **hints: Any) -> AIMessage:
        profile = hints.get("profile", "tool_use")
        agent = _agent_of(messages)
        text = _last_human(messages)

        match profile:  # Python 3.10 structural pattern matching
            case "classify":
                if "difficulty" in str(messages[0].content).lower():
                    return _final({"difficulty": "hard" if text.count(",") >= 4 else "easy"})
                return _final({"intent": classify_intent(text)})
            case "extract":
                return _final(extract_request(text, self.today))
            case "plan":
                return _final({"agents": ["flights", "hotels", "itinerary"],
                               "reason": "a trip needs transport, a stay and a plan"})
            case "summarise":
                return AIMessage(content="Summary of earlier conversation: " + text[:300])
            case "judge":
                return _final(self._judge(text))
            case _:
                return self._agent_step(agent, messages)

    # -- specialists (ReAct-style: call tools until enough info, then answer) ---------------
    def _agent_step(self, agent: str, messages: list[BaseMessage]) -> AIMessage:
        brief = _brief(messages)
        req = brief.get("request", {})
        share = brief.get("budget_share")
        seen = _tool_results(messages)
        names = [n for n, _ in seen]

        if agent == "flights":
            if "search_flights" not in names:
                return _call("search_flights", {"origin": req["origin"], "dest": req["dest"], "date": req["start"]})
            if names.count("search_flights") == 1:
                return _call("search_flights", {"origin": req["dest"], "dest": req["origin"], "date": req["end"]})
            outs = [r for n, r in seen if n == "search_flights"]
            picks = [o["items"][0] for o in outs if isinstance(o, dict) and o.get("items")]  # cheapest first
            if len(picks) < 2:
                return _final({"status": "failed", "notes": "no flights found for one leg"})
            cost = sum(p["price"] for p in picks)
            return _final({"status": "ok", "item_ids": [p["id"] for p in picks], "cost": cost,
                           "notes": f"cheapest round trip; seat pref={brief.get('preferences', {}).get('seat')}"})

        if agent == "hotels":
            if "search_hotels" not in names:
                nights = max((date.fromisoformat(req["end"]) - date.fromisoformat(req["start"])).days, 1)
                cap = int(share / nights) if share else None
                return _call("search_hotels", {"city": req["dest"], "max_price_per_night": cap,
                                               "type": req.get("hotel_type")})
            res = seen[-1][1]
            items = res.get("items", []) if isinstance(res, dict) else []
            if not items:
                return _final({"status": "needs_input", "notes": "no hotel within budget/type"})
            h = items[0]
            nights = max((date.fromisoformat(req["end"]) - date.fromisoformat(req["start"])).days, 1)
            return _final({"status": "ok", "item_ids": [h["id"]], "cost": h["price_per_night"] * nights,
                           "notes": f"{h['name']} ({h['type']}), {nights} nights"})

        if agent == "itinerary":
            if "list_attractions" not in names:
                return _call("list_attractions", {"city": req["dest"],
                                                  "interests": brief.get("preferences", {}).get("interests", [])})
            if "get_weather" not in names:
                return _call("get_weather", {"city": req["dest"], "date": req["start"]})
            attractions = next(r for n, r in seen if n == "list_attractions").get("items", [])
            days = (date.fromisoformat(req["end"]) - date.fromisoformat(req["start"])).days + 1
            plan = [f"Day {i + 1}: {attractions[i % len(attractions)]['name']}" for i in range(days)] if attractions else []
            return _final({"status": "ok", "item_ids": [a["id"] for a in attractions[:days]], "cost": 0,
                           "notes": "; ".join(plan)})

        if agent == "booking":
            to_hold = brief.get("item_ids", [])
            held = [r for n, r in seen if n in ("hold_flight", "hold_room") and isinstance(r, dict) and "hold_id" in r]
            if len(held) < len(to_hold):
                item = to_hold[len(held)]
                if item.startswith("FL-"):
                    return _call("hold_flight", {"item_id": item})
                nights = max((date.fromisoformat(req["end"]) - date.fromisoformat(req["start"])).days, 1)
                return _call("hold_room", {"item_id": item, "nights": nights})
            return _final({"status": "ok", "item_ids": [h["hold_id"] for h in held if isinstance(h, dict)],
                           "cost": sum(h.get("amount", 0) for h in held if isinstance(h, dict)),
                           "notes": "holds placed; awaiting human approval"})

        return _final({"status": "failed", "notes": f"scripted brain has no rules for agent {agent!r}"})

    @staticmethod
    def _judge(text: str) -> dict:
        """Crude rubric scoring: counts covered days and checks budget words."""
        days = len(re.findall(r"day \d+", text.lower()))
        score = 5 if days >= 3 else 3 if days >= 1 else 1
        return {"score": score, "reasons": f"{days} day(s) planned"}
