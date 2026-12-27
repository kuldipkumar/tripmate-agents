"""Tracing (FR-060..062): one trace per session; a span per routing decision, model call,
tool call and guard decision.

Spans go to three places:
1. memory (so the web UI can stream them live over server-sent events),
2. `runtime/traces/<trace_id>.jsonl` (so you can grep, diff and replay a run),
3. optionally LangSmith/Langfuse; LangGraph exports there if you set their env vars.

Python concepts used here
-------------------------
* `threading.Lock`: graphs run in worker threads; the lock stops two threads appending at once.
* `collections.defaultdict(list)`: a dict that creates an empty list for a new key.
* `contextlib.contextmanager`: turns a generator into a `with` block, used here to time a span:
      with tracer.timed(tid, "tool.call", tool="x") as span:
          ...            # code being timed
          span["ok"] = True
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from tripmate.settings import RUNTIME_DIR, secret_values

# Patterns that look like provider keys, redacted even if they are not in our settings.
_KEY_PATTERNS = re.compile(r"(sk-[A-Za-z0-9_\-]{12,}|gsk_[A-Za-z0-9]{12,}|AIza[0-9A-Za-z_\-]{20,}|sk-or-[A-Za-z0-9\-]{12,})")


def redact(value: Any) -> Any:
    """Recursively replace anything secret-looking with '***' (NFR-02)."""
    if isinstance(value, str):
        out = _KEY_PATTERNS.sub("***", value)
        for s in secret_values():
            out = out.replace(s, "***")
        return out
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}  # dict comprehension
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


class Tracer:
    def __init__(self, to_disk: bool = True) -> None:
        self._events: dict[str, list[dict]] = defaultdict(list)
        self._lock = threading.Lock()
        self.to_disk = to_disk
        (RUNTIME_DIR / "traces").mkdir(parents=True, exist_ok=True)

    def span(self, trace_id: str, kind: str, **attrs: Any) -> dict:
        """Record one event. `**attrs` collects any keyword arguments into a dict."""
        event = redact({"ts": round(time.time(), 3), "trace_id": trace_id, "kind": kind, **attrs})
        with self._lock:
            event["seq"] = len(self._events[trace_id])
            self._events[trace_id].append(event)
            if self.to_disk:
                with (RUNTIME_DIR / "traces" / f"{trace_id}.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, default=str) + "\n")
        return event

    @contextmanager
    def timed(self, trace_id: str, kind: str, **attrs: Any) -> Iterator[dict]:
        """Time a block and emit one span with `latency_ms` when the block exits."""
        extra: dict = {}
        start = time.perf_counter()
        try:
            yield extra                     # the caller can add fields to `extra`
        except Exception as exc:            # still record the span on failure, then re-raise
            extra["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.span(trace_id, kind, latency_ms=round((time.perf_counter() - start) * 1000, 1), **attrs, **extra)

    def events(self, trace_id: str, after: int = -1) -> list[dict]:
        with self._lock:
            return [e for e in self._events[trace_id] if e["seq"] > after]

    def summary(self, trace_id: str) -> dict:
        """Totals for one trace: used by the UI header and by trajectory evals."""
        ev = self.events(trace_id)
        calls = [e for e in ev if e["kind"] == "model.call"]
        return {
            "model_calls": len(calls),
            "tool_calls": sum(1 for e in ev if e["kind"] == "tool.call"),
            "tokens": sum(e.get("tokens", 0) for e in calls),
            "cost_usd": round(sum(e.get("cost_usd", 0.0) for e in calls), 6),
            "guard_flags": [e for e in ev if e["kind"].startswith("guard.")],
        }
