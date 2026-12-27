"""LLM-as-judge (FR-072), plus calibration against human labels.

A judge is just another model call (profile="judge"), so the router can send it to a
different model family than the one being judged, which reduces self-preference bias.

Calibration is the step people skip. Before trusting a judge's scores, measure how often it
agrees with humans on a small labelled set. Here "agree" means within ±1 on a 1–5 scale.
The scripted judge deliberately fails one case (an itinerary that repeats the same place
three times): a reminder that judges have blind spots you only find by calibrating.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from tripmate.harness.core import Harness

RUBRIC = """AGENT: judge
Score the itinerary from 1 to 5:
5 = one distinct, sensible activity for every day; 3 = some days covered; 1 = vague or empty.
Penalise repeated activities. Reply JSON {"score": <1-5>, "reasons": "<one sentence>"}."""


class Verdict(BaseModel):
    score: int = Field(ge=1, le=5)
    reasons: str = ""


def judge(h: Harness, itinerary: str, trace_id: str) -> Verdict:
    return h.gateway.invoke_json(profile="judge", schema=Verdict, trace_id=trace_id, agent="judge",
                                 messages=[SystemMessage(content=RUBRIC), HumanMessage(content=itinerary)])


def calibrate(h: Harness, labels_path: Path) -> dict:
    rows = [json.loads(line) for line in labels_path.read_text().splitlines()]
    out = []
    for r in rows:
        v = judge(h, r["itinerary"], trace_id=f"judge-{r['id']}")
        out.append({"id": r["id"], "human": r["human_score"], "judge": v.score,
                    "agree": abs(v.score - r["human_score"]) <= 1})
    agreement = sum(x["agree"] for x in out) / len(out)
    return {"agreement": round(agreement, 2), "trusted": agreement >= 0.8,
            "disagreements": [x for x in out if not x["agree"]]}
