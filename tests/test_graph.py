"""End-to-end through LangGraph: plan, interrupt for approval, resume (FR-001..004, FR-032)."""
from langgraph.checkpoint.memory import InMemorySaver

from tripmate.graph import build_graph, pending_interrupt, resume, user_turn

GOA = "3 days in Goa from Pune, 9-11 Jan, under Rs 40000, beach hotel"


def test_plan_book_approve(h):
    g = build_graph(h, InMemorySaver())
    state = user_turn(g, "t1", GOA)
    assert state["total"] == 15500 and set(state["results"]) == {"flights", "hotels", "itinerary"}
    user_turn(g, "t1", "book it")
    ask = pending_interrupt(g, "t1")
    assert ask["type"] == "approval" and ask["proposal"]["total"] == 15500
    assert h.store.bookings == []                       # nothing booked while paused
    final = resume(g, "t1", approved=True)
    assert final["booking"]["total"] == 15500 and len(h.store.bookings) == 1


def test_reject_books_nothing(h):
    g = build_graph(h, InMemorySaver())
    user_turn(g, "t2", GOA)
    user_turn(g, "t2", "book it")
    resume(g, "t2", approved=False)
    assert h.store.bookings == []


def test_parallel_specialists_traced(h):
    g = build_graph(h, InMemorySaver())
    user_turn(g, "t3", GOA)
    agents = {e["agent"] for e in h.tracer.events("t3") if e["kind"] == "agent.end"}
    assert agents == {"flights", "hotels", "itinerary"}
