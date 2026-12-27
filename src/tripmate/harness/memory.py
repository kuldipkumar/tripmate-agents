"""Long-term memory (FR-043): traveller preferences that survive across sessions.

Short-term memory is the LangGraph state (checkpointed per thread). Long-term memory is
this small JSON store, read at planning time and turned into a one-line note for prompts.
Keeping the two separate is a common, useful pattern: state is per journey, preferences are
per person.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from tripmate.domain.models import Preferences
from tripmate.settings import RUNTIME_DIR

DEFAULTS = {"demo": Preferences(seat="window", meal="veg", hotel_type="beach", interests=["beach", "food", "history"])}


class PreferenceStore:
    def __init__(self, path: Path = RUNTIME_DIR / "preferences.json") -> None:
        self.path = path
        self._lock = threading.Lock()

    def get(self, traveller: str) -> Preferences:
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        if traveller in data:
            return Preferences(**data[traveller])
        return DEFAULTS.get(traveller, Preferences())

    def put(self, traveller: str, prefs: Preferences) -> None:
        with self._lock:
            data = json.loads(self.path.read_text()) if self.path.exists() else {}
            data[traveller] = prefs.model_dump()
            self.path.write_text(json.dumps(data, indent=2))

    @staticmethod
    def as_note(p: Preferences) -> str:
        bits = [f"{k}={v}" for k, v in p.model_dump().items() if v]  # skip empty values
        return ", ".join(bits)
