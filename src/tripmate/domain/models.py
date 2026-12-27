"""Domain models: the (deliberately thin) business vocabulary.

Why this file exists
--------------------
Every value that crosses a boundary (tool input/output, agent brief, agent result) is a
*typed* object. Typed boundaries are a core harness idea: the model produces text, but the
harness only accepts data that validates against a schema.

Python concepts used here
-------------------------
* `pydantic.BaseModel`: a class whose attributes are validated at runtime. Passing
  `price="abc"` raises `ValidationError` instead of silently storing a string.
* Type hints such as `str | None` (Python 3.10+ "union" syntax meaning "str or None").
* `Field(default_factory=list)`: never use a mutable default like `[]` directly, because
  Python would share that single list between every instance.
* `Literal["ok", "needs_input"]`: the value must be one of the listed strings.
"""

from __future__ import annotations  # lets us use `X | None` hints on older Pythons too

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


# --- Inventory records -------------------------------------------------------------------
class Flight(BaseModel):
    id: str
    origin: str           # IATA code, e.g. "PNQ"
    dest: str
    depart_time: str      # "HH:MM", kept as text for simplicity
    airline: str
    price: int            # whole rupees
    seats_left: int


class Hotel(BaseModel):
    id: str
    city: str
    name: str
    type: str             # beach | heritage | budget | business | boutique
    price_per_night: int
    rating: float
    description: str      # free text from the "supplier": UNTRUSTED (see guards.py)


class Attraction(BaseModel):
    id: str
    city: str
    name: str
    tags: list[str]


# --- What the traveller asked for ---------------------------------------------------------
class TripRequest(BaseModel):
    """Structured version of the user's sentence, produced by the Concierge (FR-001)."""

    origin: str = Field(description="IATA code of the departure city")
    dest: str = Field(description="IATA code of the destination city")
    start: date
    end: date
    budget: int | None = Field(default=None, description="Total budget in rupees, if stated")
    hotel_type: str | None = None
    travellers: int = 1

    @property  # a @property is a method you read like an attribute: `req.nights`
    def nights(self) -> int:
        return max((self.end - self.start).days, 1)


class Preferences(BaseModel):
    """Long-term memory about a traveller (FR-043)."""

    seat: str | None = None
    meal: str | None = None
    hotel_type: str | None = None
    interests: list[str] = Field(default_factory=list)


# --- Agent-to-agent contracts (FR-003) ----------------------------------------------------
class Brief(BaseModel):
    """What the Concierge hands a specialist. NOT the chat history, just the task."""

    task: str
    request: TripRequest
    preferences: Preferences = Field(default_factory=Preferences)
    budget_share: int | None = Field(default=None, description="Max rupees this agent may spend")
    item_ids: list[str] = Field(default_factory=list, description="Items to act on (used by Booking)")


class AgentResult(BaseModel):
    """What a specialist hands back. Typed, so the Concierge never parses prose."""

    agent: str
    status: Literal["ok", "needs_input", "failed"] = "ok"
    item_ids: list[str] = Field(default_factory=list)   # chosen inventory ids
    cost: int = 0                                       # rupees this choice costs
    notes: str = ""
    turns: int = 0                                      # filled in by the harness
    tool_calls: int = 0


# --- Booking ------------------------------------------------------------------------------
class Hold(BaseModel):
    hold_id: str
    item_id: str
    amount: int


class BookingProposal(BaseModel):
    """Shown to the human approver before anything irreversible happens (FR-032)."""

    hold_ids: list[str]
    total: int
    summary: str


class Booking(BaseModel):
    ref: str
    status: Literal["confirmed", "rejected"]
    total: int
