import json
import time
import threading

from fastapi import APIRouter, HTTPException

from app.database import connect
from app.providers import call_provider

router = APIRouter(prefix="/api/evals", tags=["evals"])


async def run_eval_job(run_id: int, dataset: list[dict], prompt_versions: list[int],
                       models: list[str]):
    results = []
    for item in dataset:
        expected = item.get("expected", "")
        for version in prompt_versions:
            for model in models:
                prompt_template = f"You are a refund assistant. Prompt v{version}. "
                prompt_template += str(item.get("input", ""))
                started = time.perf_counter()
                try:
                    result = await call_provider(model if model in ("openai", "anthropic", "mock") else "mock",
                                                 [{"role": "user", "content": prompt_template}])
                    text = result["content"]
                    correct = expected.lower() in text.lower()
                    latency = round((time.perf_counter() - started) * 1000)
                    usage = result["usage"]
                    cost = round((usage.get("prompt_tokens", 0) * 0.0001 +
                                  usage.get("completion_tokens", 0) * 0.0003), 6)
                    results.append({"version": version, "model": model,
                                    "accuracy": 1 if correct else 0,
                                    "latency_ms": latency, "cost_inr": cost})
                except Exception as exc:
                    results.append({"version": version, "model": model,
                                    "accuracy": 0, "latency_ms": 0,
                                    "cost_inr": 0, "error": str(exc)})
    summary = {}
    for version in prompt_versions:
        rows = [r for r in results if r["version"] == version]
        summary[str(version)] = {
            "accuracy": sum(r["accuracy"] for r in rows) / len(rows) if rows else 0,
            "latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 2) if rows else 0,
            "cost_inr": round(sum(r["cost_inr"] for r in rows), 6),
        }
    with connect() as con:
        con.execute("UPDATE eval_runs SET status='completed',result=? WHERE id=?",
                    (json.dumps({"summary": summary, "details": results}), run_id))


@router.post("/runs")
async def start_eval(body: dict):
    dataset = body.get("dataset", [])
    prompt_versions = body.get("prompt_versions", [1, 2])
    models = body.get("models", ["openai", "anthropic"])
    config = {"dataset": dataset, "prompt_versions": prompt_versions, "models": models}
    with connect() as con:
        cur = con.execute(
            "INSERT INTO eval_runs(name,status,config,result) VALUES(?,?,?,NULL)",
            (body.get("name", "refund-eval"), "running", json.dumps(config)),
        )
        run_id = cur.lastrowid
    thread = threading.Thread(target=lambda: asyncio.run(
        run_eval_job(run_id, dataset, prompt_versions, models)), daemon=True)
    thread.start()
    return {"run_id": run_id, "status": "running"}


@router.get("/runs")
def list_runs():
    with connect() as con:
        rows = con.execute("SELECT * FROM eval_runs ORDER BY id DESC").fetchall()
    return {"runs": [dict(row) for row in rows]}


@router.get("/runs/{run_id}")
def get_run(run_id: int):
    with connect() as con:
        row = con.execute("SELECT * FROM eval_runs WHERE id=?", (run_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Eval run not found")
    data = dict(row)
    if data["result"]:
        data["result"] = json.loads(data["result"])
    return data
