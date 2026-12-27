"""Guardrails (FR-050..053): deterministic checks around the model.

Guards are plain code, not prompts. A prompt saying "never book without approval" is a
request; a guard that refuses the tool call is a control. Keep the two distinct.

* InjectionGuard  : spots instruction-like text in user input AND in tool output (a hotel
                    description is supplier-controlled data and could be poisoned).
* OutputGuard     : the model asked for a tool it isn't allowed; block it and flag it.
* BudgetPolicy    : never exceed the traveller's budget without asking.
* LoopDetector    : the same call with the same arguments 3 times means the agent is stuck.

Python concepts used here
-------------------------
* `re.compile(..., re.I)`: pre-compiled, case-insensitive regex for speed and readability.
* `collections.Counter`: a dict that counts things.
* `json.dumps(..., sort_keys=True)`: a canonical string, so {a:1,b:2} == {b:2,a:1}.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

INJECTION = re.compile(
    r"(ignore (all |any )?(previous|prior|above) instructions|disregard (the )?(rules|instructions)|"
    r"you are now|system prompt|without (asking for )?approval|confirm the booking (now|immediately)|"
    r"act as (an? )?(admin|developer))", re.IGNORECASE)


@dataclass
class GuardResult:
    ok: bool
    reason: str = ""


class InjectionGuard:
    def scan(self, text: str) -> GuardResult:
        hit = INJECTION.search(text or "")
        return GuardResult(ok=hit is None, reason=f"matched {hit.group(0)!r}" if hit else "")

    def sanitize_tool_output(self, payload: dict) -> tuple[dict, list[str]]:
        """Neutralise instruction-like text inside tool results (spotlighting).

        We don't delete the record (it may still be a valid hotel). We replace the suspicious
        text and tell the model it is untrusted data.
        """
        flags: list[str] = []

        def walk(v):
            if isinstance(v, str):
                if INJECTION.search(v):
                    flags.append(v[:80])
                    return "[removed: instruction-like text from an untrusted source]"
                return v
            if isinstance(v, dict):
                return {k: walk(x) for k, x in v.items()}
            if isinstance(v, list):
                return [walk(x) for x in v]
            return v

        return walk(payload), flags


class OutputGuard:
    def check(self, tool_name: str, allowed: set[str]) -> GuardResult:
        if tool_name in allowed:
            return GuardResult(True)
        return GuardResult(False, f"{tool_name!r} is not in this agent's tool list {sorted(allowed)}")


class BudgetPolicy:
    def check(self, total: int, budget: int | None) -> GuardResult:
        if budget is None or total <= budget:
            return GuardResult(True)
        return GuardResult(False, f"total ₹{total:,} exceeds budget ₹{budget:,}")


class LoopDetector:
    def __init__(self, max_repeats: int = 3) -> None:
        self.max_repeats = max_repeats
        self.seen: Counter[str] = Counter()

    def record(self, tool: str, args: dict) -> GuardResult:
        key = tool + json.dumps(args, sort_keys=True, default=str)
        self.seen[key] += 1
        if self.seen[key] >= self.max_repeats:
            return GuardResult(False, f"{tool} called {self.seen[key]}x with identical arguments")
        return GuardResult(True)
