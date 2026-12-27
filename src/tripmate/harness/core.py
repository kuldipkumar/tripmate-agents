"""The Harness object: every harness component wired together in one place.

This is the "composition root". Agents and graph nodes receive a Harness and never build
their own router or gateway, so swapping a component (say, a different tracer or a replay
provider for evals) happens here and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tripmate.domain.inventory import BookingStore
from tripmate.harness.gateway import ModelGateway
from tripmate.harness.guards import BudgetPolicy, InjectionGuard, OutputGuard
from tripmate.harness.memory import PreferenceStore
from tripmate.harness.router import ModelRouter
from tripmate.harness.tools import ToolExecutor, build_tools
from tripmate.harness.tracing import Tracer
from tripmate.settings import RUNTIME_DIR, Settings, get_settings


@dataclass
class Harness:
    settings: Settings
    tracer: Tracer
    router: ModelRouter
    gateway: ModelGateway
    store: BookingStore
    executor: ToolExecutor
    prefs: PreferenceStore
    injection: InjectionGuard = field(default_factory=InjectionGuard)
    output_guard: OutputGuard = field(default_factory=OutputGuard)
    budget: BudgetPolicy = field(default_factory=BudgetPolicy)


def build_harness(force_model: str | None = None, tracer: Tracer | None = None,
                  replay_from: str | None = None, record_to: str | None = None,
                  prefs: PreferenceStore | None = None, persist: bool = False) -> Harness:
    """persist=True keeps holds/bookings in runtime/bookings.json (used by the web app)."""
    settings = get_settings()
    tracer = tracer or Tracer()
    router = ModelRouter(force_model=force_model)
    gateway = ModelGateway(router, tracer, settings.session_token_budget,
                           replay_from=replay_from, record_to=record_to)
    store = BookingStore(RUNTIME_DIR / "bookings.json" if persist else None)
    return Harness(settings, tracer, router, gateway, store, ToolExecutor(build_tools(store), tracer),
                   prefs or PreferenceStore())
