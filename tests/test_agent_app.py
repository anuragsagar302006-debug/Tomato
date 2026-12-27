from fastapi.testclient import TestClient

from app.agent_app import app


def test_agent_service_health_endpoints():
    client = TestClient(app)
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").json() == {"status": "ready"}
