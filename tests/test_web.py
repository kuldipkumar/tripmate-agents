"""Web API smoke test with FastAPI's TestClient (no real server needed)."""
import time

from fastapi.testclient import TestClient

from tripmate.web.app import app


def test_chat_stream_routes():
    c = TestClient(app)
    assert c.get("/").status_code == 200
    assert "routes" in c.get("/api/routes").json()
    assert c.post("/api/chat", json={"thread_id": "pytest-web", "message": "hello"}).status_code == 200
    time.sleep(1.0)
    body = c.get("/api/stream/pytest-web").text
    assert "event: state" in body and "TripMate" in body
