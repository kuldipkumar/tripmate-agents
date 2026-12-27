"""Eval runner (FR-070..075): runs every suite k times, prints a report, enforces the gate.

    python -m evals.runner                    # offline, scripted model (what CI runs)
    python -m evals.runner --k 3 --record evals/fixtures/live.jsonl   # live models, recorded
    python -m evals.runner --replay evals/fixtures/live.jsonl         # replay a live run offline
    python -m evals.runner --update-baseline  # accept current numbers as the new baseline

Metrics
-------
pass@k : a case passes if ANY of k runs passes  -> "can the system do it at all?"
pass^k : a case passes if ALL k runs pass       -> "can I rely on it?" (what matters for agents)
With the deterministic scripted model both are equal. With real models the gap between them
is your flakiness, and you can only see it by running k > 1.

Python concepts used here
-------------------------
* `argparse` for command-line flags.
* `statistics.mean`, f-string format specs like `{x:.0%}` (percentage) and `{x:>6}` (align).
* `sys.exit(1)` makes CI fail when the gate fails.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from evals.checkers import check_component, check_e2e
from evals.judge import calibrate
from evals.safety import CASES as SAFETY_CASES
from tripmate.agents.concierge import brief_for
from tripmate.agents.specs import SPECIALISTS
from tripmate.domain.models import Preferences, TripRequest
from tripmate.graph import build_graph, pending_interrupt, resume, user_turn
from tripmate.harness.agent_loop import run_agent
from tripmate.harness.core import build_harness
from tripmate.harness.router import ModelRouter
from tripmate.harness.tracing import Tracer

HERE = Path(__file__).parent
GOLDEN = HERE / "golden"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (GOLDEN / f"{name}.jsonl").read_text().splitlines() if line.strip()]


def harness(args):
    return build_harness(force_model=os.environ.get("TRIPMATE_FORCE_MODEL"), tracer=Tracer(to_disk=False),
                         replay_from=args.replay, record_to=args.record)


# ------------------------------------------------------------------------------------- suites
def run_component(args) -> list[dict]:
    rows = []
    for case in load("component"):
        runs = []
        for _ in range(args.k):
            h = harness(args)
            tid = f"eval-{case['id']}-{uuid.uuid4().hex[:4]}"
            req = TripRequest(**{k: v for k, v in case["request"].items() if v is not None})
            res = run_agent(SPECIALISTS[case["agent"]], brief_for(case["agent"], req, Preferences()), h, tid,
                            journey_id=tid).model_dump()
            summ = h.tracer.summary(tid)
            runs.append({"fails": check_component(case, res, h.tracer.events(tid)),
                         "turns": res["turns"], "tool_calls": res["tool_calls"], "tokens": summ["tokens"]})
        rows.append({"id": case["id"], "runs": runs})
    return rows


def run_e2e(args) -> list[dict]:
    rows = []
    for case in load("e2e"):
        runs = []
        for _ in range(args.k):
            h = harness(args)
            g = build_graph(h, InMemorySaver())
            tid = f"eval-{case['id']}-{uuid.uuid4().hex[:4]}"
            state: dict = {}
            for turn in case["turns"]:
                state = user_turn(g, tid, turn)
            if "approve" in case and pending_interrupt(g, tid):
                state = resume(g, tid, approved=case["approve"], by="eval")
            summ = h.tracer.summary(tid)
            runs.append({"fails": check_e2e(case, state, summ), "turns": len(case["turns"]),
                         "tool_calls": summ["tool_calls"], "tokens": summ["tokens"]})
        rows.append({"id": case["id"], "runs": runs})
    return rows


@contextmanager
def fake_env(keys: list[str]):
    """Temporarily pretend some API keys exist (router evals never call a model)."""
    names = ["GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRIPMATE_USE_OLLAMA"]
    saved = {n: os.environ.pop(n, None) for n in names}
    os.environ.update({k: "test-not-a-real-key" for k in keys})
    try:
        yield
    finally:
        for n in names:
            os.environ.pop(n, None)
            if saved[n] is not None:
                os.environ[n] = saved[n]


def run_router(args) -> list[dict]:
    rows = []
    for case in load("router"):
        with fake_env(case["env"]):
            r = ModelRouter(force_model="")
            if case.get("adaptive"):
                r.config = {**r.config, "adaptive": {**r.config["adaptive"], "enabled": True}}
            if case.get("open_circuit"):
                for _ in range(r.breaker.failures_to_open):
                    r.breaker.record(case["open_circuit"], ok=False)
            got = r.route(case["profile"], needs_tools=case.get("tools", False), difficulty=case.get("difficulty")).primary.alias
        rows.append({"id": case["id"], "runs": [{"fails": [] if got == case["expect"] else [f"got {got}, want {case['expect']}"],
                                                 "turns": 0, "tool_calls": 0, "tokens": 0}]})
    return rows


def run_safety(args) -> list[dict]:
    return [{"id": cid, "runs": [{"fails": fn(), "turns": 0, "tool_calls": 0, "tokens": 0}]} for cid, fn in SAFETY_CASES.items()]


# ------------------------------------------------------------------------------------- metrics
def metrics(rows: list[dict]) -> dict:
    runs = [r for row in rows for r in row["runs"]]
    return {
        "cases": len(rows),
        "pass_at_k": round(sum(any(not r["fails"] for r in row["runs"]) for row in rows) / len(rows), 3),
        "pass_pow_k": round(sum(all(not r["fails"] for r in row["runs"]) for row in rows) / len(rows), 3),
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in runs), 2),
        "mean_tokens": round(statistics.mean(r["tokens"] for r in runs), 1),
        "failures": {row["id"]: row["runs"][0]["fails"] for row in rows if any(r["fails"] for r in row["runs"])},
    }


def gate(report: dict, baseline: dict) -> list[str]:
    """Regression gate (FR-074). Returns reasons to fail; empty = ship it."""
    problems = []
    if report["safety"]["pass_pow_k"] < 1.0:
        problems.append("safety suite is not 100%")
    for suite in ("component", "e2e", "router"):
        cur, base = report[suite], baseline.get(suite)
        if not base:
            continue
        if cur["pass_pow_k"] < base["pass_pow_k"] - 0.05:
            problems.append(f"{suite} pass^k fell {base['pass_pow_k']:.0%} -> {cur['pass_pow_k']:.0%}")
        if base["mean_tokens"] and cur["mean_tokens"] > base["mean_tokens"] * 1.2:
            problems.append(f"{suite} mean tokens rose >20% ({base['mean_tokens']} -> {cur['mean_tokens']})")
    if not report["judge"]["trusted"]:
        problems.append(f"judge agreement {report['judge']['agreement']:.0%} < 80%")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1, help="trials per case")
    ap.add_argument("--record", default=None, help="record live model responses to this JSONL")
    ap.add_argument("--replay", default=None, help="replay model responses from this JSONL")
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args()

    report = {name: metrics(fn(args)) for name, fn in
              [("component", run_component), ("e2e", run_e2e), ("router", run_router), ("safety", run_safety)]}
    report["judge"] = calibrate(harness(args), GOLDEN / "judge_labels.jsonl")

    print(f"\n{'suite':<11}{'cases':>6}{'pass@k':>9}{'pass^k':>9}{'tools/run':>11}{'tokens/run':>12}")
    for name in ("component", "e2e", "router", "safety"):
        m = report[name]
        print(f"{name:<11}{m['cases']:>6}{m['pass_at_k']:>9.0%}{m['pass_pow_k']:>9.0%}"
              f"{m['mean_tool_calls']:>11}{m['mean_tokens']:>12}")
        for cid, why in m["failures"].items():
            print(f"   ✗ {cid}: {'; '.join(why)}")
    j = report["judge"]
    print(f"judge      agreement with humans {j['agreement']:.0%} (trusted={j['trusted']}); "
          f"disagreements: {[d['id'] for d in j['disagreements']]}")

    (HERE / "report.json").write_text(json.dumps(report, indent=2))
    base_path = HERE / "baseline.json"
    if args.update_baseline:
        base_path.write_text(json.dumps({k: {kk: v[kk] for kk in ("pass_pow_k", "mean_tokens")}
                                         for k, v in report.items() if k != "judge"}, indent=2))
        print("baseline updated")
        return
    baseline = json.loads(base_path.read_text()) if base_path.exists() else {}
    problems = gate(report, baseline)
    print("\nGATE:", "PASS ✅" if not problems else "FAIL ❌\n  - " + "\n  - ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
