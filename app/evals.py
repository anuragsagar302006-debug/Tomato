import asyncio
import atexit
import json
import logging
import re
import string
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException

from app.database import connect
from app.pricing import request_cost
from app.providers import PROVIDERS, call_provider

router = APIRouter(prefix="/api/evals", tags=["evals"])
logger = logging.getLogger("tomato.evals")

MAX_DATASET_CASES = 100
MAX_PROMPT_VERSIONS = 10
MAX_MODELS = 5
MAX_COMPARISONS = 1000
WORKER_COUNT = 2
MAX_PENDING_JOBS = 8
SAFE_PROVIDER_ERROR = "Provider call failed."
SAFE_JOB_ERROR = "Evaluation could not be completed."
_FORMATTER = string.Formatter()
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_NAMES = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": (int, float),
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
    "list": list,
    "array": list,
    "dict": dict,
    "object": dict,
}


class EvalJobManager:
    """Bounded executor for evaluation jobs with observable in-memory state."""

    def __init__(self, workers=WORKER_COUNT, capacity=MAX_PENDING_JOBS):
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eval")
        self._slots = threading.BoundedSemaphore(capacity)
        self._lock = threading.Lock()
        self._states = {}
        self._accepting = True
        self._workers = workers
        self._capacity = capacity

    def submit(self, run_id, function, args):
        with self._lock:
            if not self._accepting:
                return False
            if not self._slots.acquire(blocking=False):
                return False
            self._states[run_id] = "queued"
            try:
                future = self._executor.submit(self._execute, run_id, function, args)
            except Exception:
                self._states.pop(run_id, None)
                self._slots.release()
                raise
        future.add_done_callback(lambda _future: self._finished(run_id))
        return True

    def _execute(self, run_id, function, args):
        with self._lock:
            self._states[run_id] = "running"
        try:
            asyncio.run(function(*args))
        except Exception:
            _persist_failure(run_id)

    def _finished(self, run_id):
        with self._lock:
            self._states.pop(run_id, None)
            self._slots.release()

    def status(self):
        with self._lock:
            states = list(self._states.values())
            return {
                "accepting": self._accepting,
                "workers": self._workers,
                "capacity": self._capacity,
                "queued": states.count("queued"),
                "running": states.count("running"),
            }

    def shutdown(self, wait=True):
        with self._lock:
            self._accepting = False
        # Do not cancel queued work: each persisted run must reach a terminal state.
        self._executor.shutdown(wait=wait)


def _persist_failure(run_id):
    try:
        with connect() as con:
            con.execute(
                "UPDATE eval_runs SET status='failed',result=? WHERE id=?",
                (json.dumps({"error": SAFE_JOB_ERROR}), run_id),
            )
    except Exception as exc:
        logger.error("Could not persist evaluation failure (%s)", type(exc).__name__)


def _decode_variables(raw):
    try:
        variables = json.loads(raw or "{}")
    except (TypeError, ValueError):
        raise ValueError("Prompt variables must be valid JSON.")
    if not isinstance(variables, dict):
        raise ValueError("Prompt variables must be a JSON object.")
    for name in variables:
        if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
            raise ValueError("Prompt variable names must be identifiers.")
    return variables


def _variable_spec(spec):
    """Return (type, default, has_default) for a prompt variable declaration."""
    if isinstance(spec, dict):
        type_name = spec.get("type")
        if type_name is not None and (
                not isinstance(type_name, str) or type_name not in _TYPE_NAMES):
            raise ValueError("Prompt contains an unsupported variable type.")
        has_default = "default" in spec
        return (_TYPE_NAMES.get(type_name) if type_name else None,
                spec.get("default"), has_default)
    if isinstance(spec, str) and spec.lower() in _TYPE_NAMES:
        return _TYPE_NAMES[spec.lower()], None, False
    # Non-type declarations are usable as literal defaults.
    return None, spec, True


def _template_fields(template):
    try:
        parsed = list(_FORMATTER.parse(template))
    except ValueError:
        raise ValueError("Prompt template has invalid format syntax.")
    fields = set()
    for _literal, field_name, _format_spec, _conversion in parsed:
        if field_name is None:
            continue
        if not _IDENTIFIER.fullmatch(field_name):
            raise ValueError("Prompt template fields must be simple variable names.")
        fields.add(field_name)
    return fields


def _render_case(prompt, case):
    template = prompt.get("template")
    if not isinstance(template, str):
        raise ValueError("Prompt template must be text.")
    declarations = _decode_variables(prompt.get("variables"))
    fields = _template_fields(template)

    values = {}
    for name, spec in declarations.items():
        _expected_type, default, has_default = _variable_spec(spec)
        if has_default:
            values[name] = default

    supplied = {}
    if isinstance(case.get("input"), dict):
        supplied.update(case["input"])
    elif isinstance(case.get("input"), str):
        supplied["input"] = case["input"]
    elif "input" in case:
        raise ValueError("Dataset input must be text or an object.")
    if isinstance(case.get("variables"), dict):
        supplied.update(case["variables"])
    elif "variables" in case:
        raise ValueError("Dataset variables must be an object.")
    supplied.update({
        key: value for key, value in case.items()
        if key not in ("input", "variables", "expected")
    })
    for name in supplied:
        if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
            raise ValueError("Dataset variable names must be identifiers.")
    values.update(supplied)

    for name in fields.union(declarations):
        if name not in values:
            spec = declarations.get(name)
            if (name in declarations and name not in fields and
                    isinstance(spec, dict) and spec.get("required") is False and
                    "default" not in spec):
                continue
            raise ValueError("Dataset is missing a required prompt variable.")
        if name in declarations:
            expected_type, _default, _has_default = _variable_spec(declarations[name])
            value = values[name]
            if expected_type == (int, float):
                valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
            elif expected_type in (int, bool):
                valid_type = type(value) is expected_type
            else:
                valid_type = not expected_type or isinstance(value, expected_type)
            if not valid_type:
                raise ValueError("Dataset variable has an invalid type.")
            if expected_type is str and not value.strip():
                raise ValueError("Dataset string variables cannot be empty.")
    try:
        return template.format_map(values)
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        raise ValueError("Dataset could not be rendered with this prompt.")


def _validate_dataset(dataset, prompts, prompt_versions, models):
    if not isinstance(prompt_versions, list) or not prompt_versions:
        raise ValueError("prompt_versions must be a non-empty list.")
    if any(type(version) is not int or version < 1 for version in prompt_versions):
        raise ValueError("Prompt versions must be positive integers.")
    if len(set(prompt_versions)) != len(prompt_versions):
        raise ValueError("Prompt versions must be unique.")
    if not isinstance(models, list) or len(models) < 2 or len(models) > MAX_MODELS:
        raise ValueError("Select between two and five providers/models.")
    if any(not isinstance(model, str) or model not in PROVIDERS for model in models):
        raise ValueError("One or more selected providers/models are not supported.")
    if len(set(models)) != len(models):
        raise ValueError("Selected providers/models must be unique.")
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must contain at least one case.")
    if len(dataset) > MAX_DATASET_CASES:
        raise ValueError("Dataset contains too many cases.")
    if len(dataset) * len(prompt_versions) * len(models) > MAX_COMPARISONS:
        raise ValueError("Evaluation contains too many comparisons.")
    if len(prompt_versions) > MAX_PROMPT_VERSIONS:
        raise ValueError("Too many prompt versions were selected.")

    for case in dataset:
        if not isinstance(case, dict):
            raise ValueError("Each dataset case must be an object.")
        expected = case.get("expected")
        if not ((isinstance(expected, str) and expected.strip()) or
                (isinstance(expected, list) and expected and
                 all(isinstance(value, str) and value.strip() for value in expected))):
            raise ValueError("Each dataset case needs a non-empty expected answer.")
        for version in prompt_versions:
            _render_case(prompts[version], case)


def _expected_matches(expected, output):
    expected_values = expected if isinstance(expected, list) else [expected]
    normalized_output = output.casefold()
    return any(value.casefold() in normalized_output for value in expected_values)


def _usage_count(usage, primary, fallback):
    value = usage.get(primary, usage.get(fallback, 0))
    try:
        count = int(value)
        return count if count > 0 else 0
    except (TypeError, ValueError, OverflowError):
        return 0


async def run_eval_job(run_id: int, dataset: list[dict], prompt_versions: list[int],
                       models: list[str], prompt_name="refund_resolution",
                       prompt_rows=None):
    """Execute validated comparisons. The first four arguments remain compatible."""
    if prompt_rows is None:
        placeholders = ",".join("?" for _ in prompt_versions)
        with connect() as con:
            rows = con.execute(
                "SELECT name,version,template,variables FROM prompts "
                f"WHERE name=? AND version IN ({placeholders})",
                [prompt_name] + list(prompt_versions),
            ).fetchall()
        prompt_rows = [dict(row) for row in rows]
    prompts = {row["version"]: row for row in prompt_rows}
    results = []
    for case_index, item in enumerate(dataset):
        expected = item["expected"]
        for version in prompt_versions:
            rendered = _render_case(prompts[version], item)
            for model in models:
                started = time.perf_counter()
                try:
                    response = await call_provider(
                        model, [{"role": "user", "content": rendered}]
                    )
                    output = response.get("content", "")
                    if not isinstance(output, str):
                        raise ValueError("Invalid provider response.")
                    usage = response.get("usage") or {}
                    if not isinstance(usage, dict):
                        usage = {}
                    prompt_tokens = _usage_count(usage, "prompt_tokens", "input_tokens")
                    completion_tokens = _usage_count(
                        usage, "completion_tokens", "output_tokens"
                    )
                    cost = request_cost(model, prompt_tokens, completion_tokens)
                    correct = _expected_matches(expected, output)
                    results.append({
                        "case_index": case_index,
                        "version": version,
                        "model": model,
                        "accuracy": int(correct),
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                        "cost_inr": round(cost, 6),
                        "expected": expected,
                        "output": output,
                    })
                except Exception:
                    # Provider exceptions can contain request headers or API credentials.
                    results.append({
                        "case_index": case_index,
                        "version": version,
                        "model": model,
                        "accuracy": 0,
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                        "cost_inr": 0,
                        "expected": expected,
                        "error": SAFE_PROVIDER_ERROR,
                    })

    summary = {}
    comparisons = []
    for version in prompt_versions:
        version_rows = [row for row in results if row["version"] == version]
        by_model = {}
        for model in models:
            rows = [row for row in version_rows if row["model"] == model]
            metrics = {
                "accuracy": sum(row["accuracy"] for row in rows) / len(rows) if rows else 0,
                "latency_ms": round(
                    sum(row["latency_ms"] for row in rows) / len(rows), 2
                ) if rows else 0,
                "cost_inr": round(sum(row["cost_inr"] for row in rows), 6),
            }
            by_model[model] = metrics
            comparisons.append({"version": version, "model": model, **metrics})
        summary[str(version)] = {
            "accuracy": sum(row["accuracy"] for row in version_rows) / len(version_rows)
            if version_rows else 0,
            "latency_ms": round(
                sum(row["latency_ms"] for row in version_rows) / len(version_rows), 2
            ) if version_rows else 0,
            "cost_inr": round(sum(row["cost_inr"] for row in version_rows), 6),
            "by_model": by_model,
        }
    result = {"summary": summary, "comparisons": comparisons, "details": results}
    with connect() as con:
        con.execute(
            "UPDATE eval_runs SET status='completed',result=? WHERE id=?",
            (json.dumps(result), run_id),
        )


@router.post("/runs")
def start_eval(body: dict):
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be an object.")
    dataset = body.get("dataset")
    prompt_versions = body.get("prompt_versions", [1, 2])
    models = body.get("models", ["openai", "anthropic"])
    prompt_name = body.get("prompt_name", "refund_resolution")
    run_name = body.get("name", "refund-eval")
    if not isinstance(prompt_name, str) or not prompt_name.strip():
        raise HTTPException(status_code=400, detail="prompt_name must be non-empty text.")
    if not isinstance(run_name, str) or not run_name.strip() or len(run_name) > 100:
        raise HTTPException(status_code=400, detail="name must be text of at most 100 characters.")
    if not isinstance(prompt_versions, list) or not prompt_versions:
        raise HTTPException(status_code=400, detail="prompt_versions must be a non-empty list.")
    if any(type(version) is not int or version < 1 for version in prompt_versions):
        raise HTTPException(status_code=400, detail="Prompt versions must be positive integers.")
    if len(set(prompt_versions)) != len(prompt_versions):
        raise HTTPException(status_code=400, detail="Prompt versions must be unique.")
    if len(prompt_versions) > MAX_PROMPT_VERSIONS:
        raise HTTPException(status_code=400, detail="Too many prompt versions were selected.")
    if not isinstance(models, list) or len(models) < 2 or len(models) > MAX_MODELS:
        raise HTTPException(status_code=400, detail="Select between two and five providers/models.")
    if any(not isinstance(model, str) or model not in PROVIDERS for model in models):
        raise HTTPException(status_code=400, detail="One or more selected providers/models are not supported.")
    if len(set(models)) != len(models):
        raise HTTPException(status_code=400, detail="Selected providers/models must be unique.")
    if not isinstance(dataset, list) or not dataset or len(dataset) > MAX_DATASET_CASES:
        raise HTTPException(status_code=400, detail="Dataset must contain between one and 100 cases.")
    if len(dataset) * len(prompt_versions) * len(models) > MAX_COMPARISONS:
        raise HTTPException(status_code=400, detail="Evaluation contains too many comparisons.")

    placeholders = ",".join("?" for _ in prompt_versions)
    with connect() as con:
        rows = con.execute(
            "SELECT name,version,template,variables FROM prompts "
            f"WHERE name=? AND version IN ({placeholders})",
            [prompt_name, *prompt_versions],
        ).fetchall()
    prompt_rows = [dict(row) for row in rows]
    prompts = {row["version"]: row for row in prompt_rows}
    if set(prompts) != set(prompt_versions):
        raise HTTPException(status_code=400, detail="One or more prompt versions were not found.")
    try:
        _validate_dataset(dataset, prompts, prompt_versions, models)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Persist only evaluation inputs. Unknown request keys (including credential fields)
    # are intentionally excluded from both the run config and response.
    config = {
        "dataset": dataset,
        "prompt_name": prompt_name,
        "prompt_versions": prompt_versions,
        "models": models,
    }
    with connect() as con:
        cur = con.execute(
            "INSERT INTO eval_runs(name,status,config,result) VALUES(?,?,?,NULL)",
            (run_name, "running", json.dumps(config)),
        )
        run_id = cur.lastrowid
    accepted = job_manager.submit(
        run_id,
        run_eval_job,
        (run_id, dataset, prompt_versions, models, prompt_name, prompt_rows),
    )
    if not accepted:
        _persist_failure(run_id)
        raise HTTPException(status_code=503, detail="Evaluation worker capacity is unavailable.")
    return {"run_id": run_id, "status": "running"}


@router.get("/runs/status")
def eval_worker_status():
    return job_manager.status()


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


job_manager = EvalJobManager()
atexit.register(job_manager.shutdown, wait=False)
router.add_event_handler("shutdown", job_manager.shutdown)
