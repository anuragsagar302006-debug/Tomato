import json
import time

import pytest
from fastapi.testclient import TestClient

import app.database as database
import app.evals as evals
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    evals.job_manager.status()
    db_path = tmp_path / "eval-tests.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setattr(database, "DB_PATH", db_path)
    database.init_db()
    return TestClient(app)


def _wait_for_run(client, run_id, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/api/evals/runs/{run_id}").json()
        if run["status"] in ("completed", "failed"):
            return run
        time.sleep(0.01)
    pytest.fail("Evaluation worker did not finish before timeout.")


def _create_prompt(client, name, template, variables, version=None):
    created = client.post("/api/prompts", json={
        "name": name,
        "template": template,
        "variables": variables,
    })
    assert created.status_code == 200
    if version is not None:
        assert created.json()["version"] == version
    return created.json()["version"]


def test_runs_real_prompt_versions_and_model_comparisons(client, monkeypatch):
    monkeypatch.setenv("TOMATO_OPENAI_INPUT_INR_PER_MILLION", "100")
    monkeypatch.setenv("TOMATO_OPENAI_OUTPUT_INR_PER_MILLION", "200")
    _create_prompt(client, "support_eval", "V1 order {order_id}: {input}",
                   {"order_id": "string"})
    _create_prompt(client, "support_eval", "V2 order {order_id}: {input}",
                   {"order_id": "string"})
    calls = []

    async def fake_call_provider(model, messages):
        calls.append((model, messages[0]["content"]))
        return {
            "content": "Approved refund",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

    monkeypatch.setattr(evals, "call_provider", fake_call_provider)
    response = client.post("/api/evals/runs", json={
        "name": "version comparison",
        "prompt_name": "support_eval",
        "prompt_versions": [1, 2],
        "models": ["openai", "mock"],
        "dataset": [{
            "variables": {"order_id": "order-42"},
            "input": "refund request",
            "expected": "approved",
        }],
    })
    assert response.status_code == 200
    run = _wait_for_run(client, response.json()["run_id"])

    assert run["status"] == "completed"
    result = run["result"]
    assert len(result["details"]) == 4
    assert {row["accuracy"] for row in result["details"]} == {1}
    assert {row["cost_inr"] for row in result["details"]} == {0.0014, 0}
    assert result["summary"]["1"]["by_model"]["openai"]["accuracy"] == 1
    assert len(result["comparisons"]) == 4
    assert ("mock", "V2 order order-42: refund request") in calls
    assert ("openai", "V1 order order-42: refund request") in calls

    listed = client.get("/api/evals/runs")
    assert listed.status_code == 200
    assert listed.json()["runs"][0]["id"] == run["id"]
    assert isinstance(listed.json()["runs"][0]["config"], str)


def test_rejects_unknown_versions_bad_models_and_invalid_rendering(client):
    _create_prompt(client, "required_vars", "Order {order_id}", {"order_id": "string"})
    endpoint = "/api/evals/runs"
    base = {
        "prompt_name": "required_vars",
        "prompt_versions": [1],
        "models": ["openai", "mock"],
        "dataset": [{"order_id": "A1", "expected": "done"}],
    }

    bad_version = dict(base, prompt_versions=[99])
    assert client.post(endpoint, json=bad_version).status_code == 400
    bad_model = dict(base, models=["unsupported", "mock"])
    assert client.post(endpoint, json=bad_model).status_code == 400
    missing_variable = dict(base, dataset=[{"expected": "done"}])
    assert client.post(endpoint, json=missing_variable).status_code == 400
    too_few_models = dict(base, models=["openai"])
    assert client.post(endpoint, json=too_few_models).status_code == 400
    assert client.get(endpoint).json()["runs"] == []


def test_provider_errors_are_safe_and_config_does_not_store_unknown_fields(
        client, monkeypatch):
    _create_prompt(client, "safe_errors", "Answer {question}", {"question": "string"})

    async def fake_call_provider(model, _messages):
        if model == "openai":
            raise RuntimeError("Authorization: Bearer secret-provider-key")
        return {"content": "yes", "usage": {}}

    monkeypatch.setattr(evals, "call_provider", fake_call_provider)
    response = client.post("/api/evals/runs", json={
        "prompt_name": "safe_errors",
        "prompt_versions": [1],
        "models": ["openai", "mock"],
        "dataset": [{"question": "Is it okay?", "expected": "yes"}],
        "api_key": "request-secret",
    })
    run = _wait_for_run(client, response.json()["run_id"])

    assert run["status"] == "completed"
    serialized = json.dumps(run)
    assert "secret-provider-key" not in serialized
    assert "request-secret" not in serialized
    errors = [detail for detail in run["result"]["details"] if "error" in detail]
    assert errors == [{
        "case_index": 0,
        "version": 1,
        "model": "openai",
        "accuracy": 0,
        "latency_ms": errors[0]["latency_ms"],
        "cost_inr": 0,
        "expected": "yes",
        "error": evals.SAFE_PROVIDER_ERROR,
    }]


def test_unexpected_worker_failure_is_persisted_safely(client, monkeypatch):
    _create_prompt(client, "worker_failure", "Question: {input}", {})

    async def fail_job(*_args, **_kwargs):
        raise RuntimeError("secret-token-from-provider")

    monkeypatch.setattr(evals, "run_eval_job", fail_job)
    response = client.post("/api/evals/runs", json={
        "prompt_name": "worker_failure",
        "prompt_versions": [1],
        "models": ["openai", "mock"],
        "dataset": [{"input": "question", "expected": "answer"}],
    })
    run = _wait_for_run(client, response.json()["run_id"])

    assert run["status"] == "failed"
    assert run["result"] == {"error": evals.SAFE_JOB_ERROR}
    assert "secret-token-from-provider" not in json.dumps(run)


def test_worker_status_is_bounded_and_exposes_no_job_data(client):
    response = client.get("/api/evals/runs/status")
    assert response.status_code == 200
    status = response.json()
    assert status["workers"] == evals.WORKER_COUNT
    assert status["capacity"] == evals.MAX_PENDING_JOBS
    assert status["accepting"] is True
    assert status["queued"] >= 0
    assert status["running"] >= 0
