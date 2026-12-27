"""Tool executor: schema errors, least privilege, approval, idempotency (FR-030..033)."""
from tripmate.harness.tools import ToolContext


def ctx(tools, approved=False):
    return ToolContext("t", "journey-1", "tester", set(tools), approved=approved)


def test_validation_error_is_returned_to_model(h):
    out = h.executor.execute("search_flights", {"origin": "PNQ", "dest": "GOI", "date": "next friday"}, ctx(["search_flights"]))
    assert out["error"] == "validation_error" and out["retryable"] is True


def test_least_privilege(h):
    out = h.executor.execute("hold_flight", {"item_id": "FL-PNQ-GOI-01"}, ctx(["search_flights"]))
    assert out["error"] == "tool_not_allowed"


def test_tier2_needs_approval(h):
    out = h.executor.execute("confirm_booking", {"hold_ids": [], "total": 0}, ctx(["confirm_booking"]))
    assert out["error"] == "approval_required"


def test_holds_are_idempotent(h):
    c = ctx(["hold_flight"])
    a = h.executor.execute("hold_flight", {"item_id": "FL-PNQ-GOI-01"}, c)
    b = h.executor.execute("hold_flight", {"item_id": "FL-PNQ-GOI-01"}, c)
    assert a["hold_id"] == b["hold_id"]


def test_core_rechecks_totals(h):
    c = ctx(["hold_flight", "confirm_booking"], approved=True)
    hold = h.executor.execute("hold_flight", {"item_id": "FL-PNQ-GOI-01"}, c)
    out = h.executor.execute("confirm_booking", {"hold_ids": [hold["hold_id"]], "total": 1}, c)
    assert out["error"] == "tool_failed" and "mismatch" in out["details"]
