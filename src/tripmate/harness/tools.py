"""Tool layer (FR-030..033): typed tools, side-effect tiers, idempotency, structured errors.

A "tool" is a normal Python function plus metadata the harness enforces:

    ToolSpec(name="hold_flight", tier=1, args=HoldFlightArgs, fn=..., description=...)

The ToolExecutor is the single place tools run. For every call it:
  1. checks the calling agent is allowed this tool (least privilege),
  2. validates arguments against the pydantic schema; on failure it returns a structured
     error the MODEL can read and fix (it does not crash),
  3. blocks tier-2 (irreversible) tools unless a human approved them (FR-032),
  4. injects an idempotency key, so retries never double-book (FR-033),
  5. traces the call with latency and outcome.

Python concepts used here
-------------------------
* Pydantic models as argument schemas; `model_json_schema()` turns them into the JSON
  Schema that LLM tool-calling APIs expect.
* `Callable[..., Any]`: the type of "any function".
* Closures: `build_tools(store)` defines inner functions that "remember" `store`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from tripmate.domain import inventory
from tripmate.domain.inventory import BookingStore
from tripmate.harness.tracing import Tracer

TIER_READ, TIER_HOLD, TIER_IRREVERSIBLE = 0, 1, 2


@dataclass
class ToolSpec:
    name: str
    description: str
    tier: int
    args: type[BaseModel]
    fn: Callable[..., Any]

    def schema(self) -> dict:
        """OpenAI function-calling format, understood by every provider we support."""
        params = self.args.model_json_schema()
        params.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": params}}


@dataclass
class ToolContext:
    """Who is calling, for which journey, and with what permissions."""
    trace_id: str
    journey_id: str
    agent: str
    allowed_tools: set[str]
    approved: bool = False               # set True only after a human approves (graph.py)
    calls: list[str] = field(default_factory=list)


# --- argument schemas --------------------------------------------------------------------------
class SearchFlightsArgs(BaseModel):
    origin: str = Field(description="IATA code, e.g. PNQ")
    dest: str = Field(description="IATA code, e.g. GOI")
    date: date
    max_price: int | None = None


class SearchHotelsArgs(BaseModel):
    city: str = Field(description="IATA city code, e.g. GOI")
    max_price_per_night: int | None = None
    type: str | None = Field(default=None, description="beach | heritage | budget | business | boutique")


class ListAttractionsArgs(BaseModel):
    city: str
    interests: list[str] = Field(default_factory=list)


class WeatherArgs(BaseModel):
    city: str
    date: date


class HoldFlightArgs(BaseModel):
    item_id: str = Field(description="Flight id such as FL-PNQ-GOI-01")


class HoldRoomArgs(BaseModel):
    item_id: str = Field(description="Hotel id such as H-GOI-02")
    nights: int = Field(ge=1, le=30)


class ConfirmBookingArgs(BaseModel):
    hold_ids: list[str]
    total: int


def build_tools(store: BookingStore) -> dict[str, ToolSpec]:
    """Create the tool catalogue. Inner functions close over `store` (a closure)."""

    def search_flights(origin: str, dest: str, date: date, max_price: int | None = None) -> dict:
        return {"items": [f.model_dump() for f in inventory.search_flights(origin, dest, max_price)]}

    def search_hotels(city: str, max_price_per_night: int | None = None, type: str | None = None) -> dict:
        return {"items": [h.model_dump() for h in inventory.search_hotels(city, max_price_per_night, type)]}

    def list_attractions(city: str, interests: list[str]) -> dict:
        return {"items": [a.model_dump() for a in inventory.list_attractions(city, interests)]}

    def get_weather(city: str, date: date) -> dict:
        # Fake but deterministic: same city+date always gives the same answer.
        n = int(hashlib.md5(f"{city}{date}".encode()).hexdigest(), 16)
        return {"city": city, "date": str(date), "forecast": ["sunny", "partly cloudy", "light rain"][n % 3],
                "max_c": 28 + n % 6}

    def hold_flight(item_id: str, _idem: str) -> dict:
        return store.hold(item_id, inventory.price_of(item_id), _idem).model_dump()

    def hold_room(item_id: str, nights: int, _idem: str) -> dict:
        return store.hold(item_id, inventory.price_of(item_id) * nights, _idem).model_dump()

    def confirm_booking(hold_ids: list[str], total: int, _idem: str) -> dict:
        return store.confirm(hold_ids, total, _idem).model_dump()

    specs = [
        ToolSpec("search_flights", "Search one-way flights, cheapest first.", TIER_READ, SearchFlightsArgs, search_flights),
        ToolSpec("search_hotels", "Search hotels in a city, cheapest first.", TIER_READ, SearchHotelsArgs, search_hotels),
        ToolSpec("list_attractions", "List attractions in a city.", TIER_READ, ListAttractionsArgs, list_attractions),
        ToolSpec("get_weather", "Weather forecast for a city and date.", TIER_READ, WeatherArgs, get_weather),
        ToolSpec("hold_flight", "Place a reversible hold on a flight.", TIER_HOLD, HoldFlightArgs, hold_flight),
        ToolSpec("hold_room", "Place a reversible hold on a hotel room.", TIER_HOLD, HoldRoomArgs, hold_room),
        ToolSpec("confirm_booking", "Confirm and pay for held items. IRREVERSIBLE.", TIER_IRREVERSIBLE,
                 ConfirmBookingArgs, confirm_booking),
    ]
    return {s.name: s for s in specs}  # dict comprehension: name -> spec


class ToolExecutor:
    def __init__(self, tools: dict[str, ToolSpec], tracer: Tracer) -> None:
        self.tools, self.tracer = tools, tracer

    def schemas_for(self, names: list[str]) -> list[dict]:
        return [self.tools[n].schema() for n in names]

    def execute(self, name: str, args: dict, ctx: ToolContext) -> dict:
        """Run one tool call. Always returns a dict; errors are data, not exceptions."""
        with self.tracer.timed(ctx.trace_id, "tool.call", agent=ctx.agent, tool=name, args=args) as span:
            result = self._execute(name, args, ctx)
            span["ok"] = "error" not in result
            span["error_type"] = result.get("error")
            return result

    def _execute(self, name: str, args: dict, ctx: ToolContext) -> dict:
        # 1. least privilege: the agent only gets its own tools
        if name not in ctx.allowed_tools or name not in self.tools:
            return {"error": "tool_not_allowed", "tool": name, "retryable": False,
                    "details": f"agent {ctx.agent!r} may only use {sorted(ctx.allowed_tools)}"}
        spec = self.tools[name]
        # 2. schema validation, returned to the model so it can self-correct
        try:
            parsed = spec.args.model_validate(args)
        except ValidationError as exc:
            return {"error": "validation_error", "tool": name, "retryable": True,
                    "details": [{"field": ".".join(map(str, e["loc"])), "msg": e["msg"]} for e in exc.errors()]}
        # 3. tier-2 tools need a human approval recorded by the graph
        if spec.tier >= TIER_IRREVERSIBLE and not ctx.approved:
            return {"error": "approval_required", "tool": name, "retryable": False,
                    "details": "irreversible action; a human must approve first"}
        kwargs = parsed.model_dump()
        # 4. idempotency key derived by the HARNESS, never invented by the model
        if spec.tier >= TIER_HOLD:
            kwargs["_idem"] = hashlib.sha256(
                f"{ctx.journey_id}|{name}|{json.dumps(kwargs, sort_keys=True, default=str)}".encode()).hexdigest()[:20]
        ctx.calls.append(name)
        try:
            return spec.fn(**kwargs)
        except (KeyError, ValueError) as exc:   # business errors from the core, e.g. unknown id
            return {"error": "tool_failed", "tool": name, "retryable": False, "details": str(exc)}
