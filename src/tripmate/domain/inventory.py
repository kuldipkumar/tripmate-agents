"""Fake inventory: the "deterministic core" of the business.

The agents never touch this module directly; they reach it only through tools
(`harness/tools.py`). That's the same rule a real bank or airline would enforce:
the AI proposes, deterministic code executes.

Python concepts used here
-------------------------
* `pathlib.Path`: object-oriented file paths (`Path(__file__).parents[3]` = 3 folders up).
* `functools.lru_cache`: memoises a function, so the JSON file is read only once.
* List comprehensions: `[f for f in flights if f.price <= cap]` builds a filtered list.
* `sorted(..., key=lambda f: f.price)`: a `lambda` is a tiny anonymous function.
"""

from __future__ import annotations

import json
import threading
import uuid
from functools import lru_cache
from pathlib import Path

from tripmate.domain.models import Attraction, Booking, Flight, Hold, Hotel

DATA_FILE = Path(__file__).resolve().parents[3] / "data" / "inventory.json"


@lru_cache(maxsize=1)
def _load() -> dict:
    with DATA_FILE.open(encoding="utf-8") as fh:  # `with` closes the file even on error
        return json.load(fh)


def city_codes() -> dict[str, str]:
    """{'PNQ': 'Pune', ...}"""
    return _load()["cities"]


def search_flights(origin: str, dest: str, max_price: int | None = None) -> list[Flight]:
    flights = [Flight(**f) for f in _load()["flights"]]  # **f unpacks a dict into keyword args
    hits = [f for f in flights if f.origin == origin and f.dest == dest]
    if max_price is not None:
        hits = [f for f in hits if f.price <= max_price]
    return sorted(hits, key=lambda f: f.price)[:5]


def search_hotels(city: str, max_price_per_night: int | None = None, type: str | None = None) -> list[Hotel]:
    hotels = [Hotel(**h) for h in _load()["hotels"] if h["city"] == city]
    if type:
        hotels = [h for h in hotels if h.type == type]
    if max_price_per_night is not None:
        hotels = [h for h in hotels if h.price_per_night <= max_price_per_night]
    return sorted(hotels, key=lambda h: h.price_per_night)[:5]


def list_attractions(city: str, interests: list[str] | None = None) -> list[Attraction]:
    items = [Attraction(**a) for a in _load()["attractions"] if a["city"] == city]
    if interests:
        # Keep attractions that share at least one tag with the traveller's interests.
        liked = [a for a in items if set(a.tags) & set(interests)]
        items = liked or items
    return items


def price_of(item_id: str) -> int:
    for f in _load()["flights"]:
        if f["id"] == item_id:
            return f["price"]
    for h in _load()["hotels"]:
        if h["id"] == item_id:
            return h["price_per_night"]
    raise KeyError(f"unknown item {item_id}")


class BookingStore:
    """In-memory holds and bookings, with idempotency (FR-033).

    Idempotency means: calling `hold("FL-1", key="abc")` twice returns the SAME hold instead
    of creating two. Agents retry; retries must be safe.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._holds: dict[str, Hold] = {}
        self._by_key: dict[str, object] = {}   # idempotency_key -> result
        self.bookings: list[Booking] = []
        self._lock = threading.Lock()          # the web server runs graphs in threads
        self.path = path                       # optional JSON file, so holds survive a restart
        if path and path.exists():
            data = json.loads(path.read_text())
            self._holds = {k: Hold(**v) for k, v in data["holds"].items()}
            self._by_key = {k: (Booking(**v) if "ref" in v else Hold(**v)) for k, v in data["by_key"].items()}
            self.bookings = [Booking(**b) for b in data["bookings"]]

    def _save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps({
                "holds": {k: v.model_dump() for k, v in self._holds.items()},
                "by_key": {k: v.model_dump() for k, v in self._by_key.items()},  # type: ignore[attr-defined]
                "bookings": [b.model_dump() for b in self.bookings]}, indent=1))

    def hold(self, item_id: str, amount: int, idempotency_key: str) -> Hold:
        with self._lock:
            if idempotency_key in self._by_key:
                return self._by_key[idempotency_key]  # type: ignore[return-value]
            h = Hold(hold_id=f"HOLD-{uuid.uuid4().hex[:6].upper()}", item_id=item_id, amount=amount)
            self._holds[h.hold_id] = h
            self._by_key[idempotency_key] = h
            self._save()
            return h

    def confirm(self, hold_ids: list[str], total: int, idempotency_key: str) -> Booking:
        with self._lock:
            if idempotency_key in self._by_key:
                return self._by_key[idempotency_key]  # type: ignore[return-value]
            missing = [h for h in hold_ids if h not in self._holds]
            if missing:
                raise ValueError(f"unknown holds: {missing}")
            actual = sum(self._holds[h].amount for h in hold_ids)
            if actual != total:  # the core re-checks the maths; it never trusts the caller
                raise ValueError(f"total mismatch: holds sum to {actual}, got {total}")
            b = Booking(ref=f"TM-{uuid.uuid4().hex[:8].upper()}", status="confirmed", total=total)
            self.bookings.append(b)
            self._by_key[idempotency_key] = b
            self._save()
            return b

    def get_hold(self, hold_id: str) -> Hold:
        return self._holds[hold_id]
