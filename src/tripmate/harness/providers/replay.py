"""Record and replay (FR-062): capture real model responses once, replay them for free later.

Recording: wrap any provider with `RecordingProvider`. Every response is appended to a JSONL
fixture file, keyed by a hash of (task profile + the exact messages sent).
Replaying: `ReplayProvider` looks up the same key and returns the stored message. No network,
no cost, fully deterministic, so evals of a *real* model's behaviour can run in CI.

If the prompt changes, the key changes and replay misses. That's deliberate: a changed
prompt means the old recording no longer proves anything.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, messages_from_dict, messages_to_dict

from tripmate.harness.providers.base import ProviderError


def request_key(messages: list[BaseMessage], profile: str) -> str:
    payload = json.dumps([profile, [(m.type, str(m.content)) for m in messages]], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class RecordingProvider:
    def __init__(self, inner: Any, path: Path) -> None:
        self.inner, self.path = inner, Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def invoke(self, model_id: str, messages: list[BaseMessage], tools: list[dict] | None,
               timeout: float, **hints: Any) -> AIMessage:
        out = self.inner.invoke(model_id, messages, tools, timeout, **hints)
        record = {"key": request_key(messages, hints.get("profile", "")), "model": model_id,
                  "message": messages_to_dict([out])[0]}
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return out


class ReplayProvider:
    def __init__(self, path: Path) -> None:
        self.table: dict[str, dict] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            self.table[rec["key"]] = rec["message"]

    def invoke(self, model_id: str, messages: list[BaseMessage], tools: list[dict] | None,
               timeout: float, **hints: Any) -> AIMessage:
        key = request_key(messages, hints.get("profile", ""))
        if key not in self.table:
            raise ProviderError(f"replay miss for key {key}: prompt changed since recording", retryable=False)
        return messages_from_dict([self.table[key]])[0]  # type: ignore[return-value]
