"""Agent definitions: the specialists (FR-002). Each is just DATA: a name, a role and the
smallest set of tools it needs. The behaviour comes from the shared agent loop.

Notice that `confirm_booking` appears in NO agent's tool list. Money is moved by a
deterministic graph node after human approval (graph.py), never by a model.
"""

from tripmate.harness.agent_loop import AgentSpec

FLIGHTS = AgentSpec(
    name="flights",
    role="Find the cheapest suitable round-trip flights (outbound on start date, return on end date).",
    tools=("search_flights",),
)

HOTELS = AgentSpec(
    name="hotels",
    role="Find one hotel in the destination matching the requested type, within budget_share for all nights.",
    tools=("search_hotels",),
)

ITINERARY = AgentSpec(
    name="itinerary",
    role="Plan one main attraction per day using the traveller's interests and the weather.",
    tools=("list_attractions", "get_weather"),
)

BOOKING = AgentSpec(
    name="booking",
    role="Place reversible holds on every item in item_ids. You cannot confirm or pay.",
    tools=("hold_flight", "hold_room"),
)

SPECIALISTS = {a.name: a for a in (FLIGHTS, HOTELS, ITINERARY)}
