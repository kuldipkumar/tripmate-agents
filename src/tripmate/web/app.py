"""Web layer (FR-080..083): FastAPI + server-sent events + one static HTML page.

Endpoints
---------
GET  /                         the chat UI (static/index.html)
POST /api/chat                 {thread_id, message}: starts the graph in a background thread
GET  /api/stream/{thread_id}   SSE: live trace events, then a final "state" event
POST /api/approve              {thread_id, approved}: resumes the graph after interrupt()
GET  /api/routes               what the model router would pick per profile (no secrets)
GET  /api/preferences/{who}    long-term memory; PUT to update

Why a background thread? `graph.invoke` is synchronous and can take seconds (several model
calls). Running it in a thread lets the SSE endpoint stream trace spans while it works.

Python concepts used here
-------------------------
* `async def` + `await asyncio.sleep(...)`: the SSE generator yields control while waiting,
  so one server process can serve many browser connections.
* An async generator (`async def ... yield`) feeds `StreamingResponse`.
* `threading.Thread(target=fn, daemon=True)`: daemon threads don't block server shutdown.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from tripmate.domain.models import Preferences
from tripmate.graph import build_graph, pending_interrupt, resume, user_turn
from tripmate.harness.core import build_harness
from tripmate.harness.router import PROFILES
from tripmate.settings import RUNTIME_DIR

STATIC = Path(__file__).parent / "static"

h = build_harness(persist=True)
_conn = sqlite3.connect(RUNTIME_DIR / "checkpoints.sqlite", check_same_thread=False)
graph = build_graph(h, SqliteSaver(_conn))          # checkpoints survive restarts
_running: dict[str, dict] = {}                       # thread_id -> {"running": bool, "error": str|None}

app = FastAPI(title="TripMate Agents")


class ChatIn(BaseModel):
    thread_id: str
    message: str
    traveller: str = "demo"


class ApproveIn(BaseModel):
    thread_id: str
    approved: bool
    by: str = "web-approver"


def _run(thread_id: str, fn, *args) -> None:
    _running[thread_id] = {"running": True, "error": None}

    def work():
        try:
            fn(graph, thread_id, *args)
        except Exception as exc:  # surface failures in the UI instead of a silent hang
            h.tracer.span(thread_id, "error", agent="web", error=f"{type(exc).__name__}: {exc}")
            _running[thread_id]["error"] = str(exc)
        finally:
            _running[thread_id]["running"] = False

    threading.Thread(target=work, daemon=True).start()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.post("/api/chat")
def chat(body: ChatIn) -> dict:
    if _running.get(body.thread_id, {}).get("running"):
        raise HTTPException(409, "this conversation is still working")
    _run(body.thread_id, user_turn, body.message, body.traveller)
    return {"ok": True}


@app.post("/api/approve")
def approve(body: ApproveIn) -> dict:
    if not pending_interrupt(graph, body.thread_id):
        raise HTTPException(400, "nothing is waiting for approval")
    _run(body.thread_id, resume, body.approved, body.by)
    return {"ok": True}


def _final_state(thread_id: str) -> dict:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    msgs = snap.values.get("messages", [])
    last = msgs[-1] if msgs else None
    return {"answer": last.content if last is not None and last.type == "ai" else None,
            "interrupt": pending_interrupt(graph, thread_id),
            "booking": snap.values.get("booking"),
            "summary": h.tracer.summary(thread_id),
            "error": _running.get(thread_id, {}).get("error")}


@app.get("/api/stream/{thread_id}")
async def stream(thread_id: str, after: int = -1) -> StreamingResponse:
    async def events():
        seen = after
        await asyncio.sleep(0.05)
        while True:
            for ev in h.tracer.events(thread_id, seen):
                seen = ev["seq"]
                yield f"event: span\ndata: {json.dumps(ev, default=str)}\n\n"
            if not _running.get(thread_id, {}).get("running"):
                yield f"event: state\ndata: {json.dumps(_final_state(thread_id), default=str)}\n\n"
                return
            await asyncio.sleep(0.2)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/routes")
def routes() -> dict:
    out = {}
    for p in PROFILES:
        try:
            d = h.router.route(p, needs_tools=p == "tool_use")
            out[p] = {"chain": [c.alias for c in d.chain], "skipped": d.skipped}
        except RuntimeError as exc:
            out[p] = {"error": str(exc)}
    return {"forced": h.router.force_model, "routes": out}


@app.get("/api/preferences/{who}")
def get_prefs(who: str) -> dict:
    return h.prefs.get(who).model_dump()


@app.put("/api/preferences/{who}")
def put_prefs(who: str, prefs: Preferences) -> dict:
    h.prefs.put(who, prefs)
    return prefs.model_dump()
