import threading
import time
from contextlib import contextmanager

from app import trace_pipeline
from app.trace_pipeline import TracePipeline


class RecordingConnection:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, _query, values):
        self.rows.append(values)


def test_emit_does_not_wait_for_storage(monkeypatch):
    storage_started = threading.Event()
    release_storage = threading.Event()
    rows = []

    @contextmanager
    def blocked_connect():
        storage_started.set()
        assert release_storage.wait(2)
        yield RecordingConnection(rows)

    monkeypatch.setattr(trace_pipeline, "connect", blocked_connect)
    pipeline = TracePipeline(queue_size=2)
    try:
        assert pipeline.emit({"team_id": "first"})
        assert storage_started.wait(1)

        started = time.monotonic()
        assert pipeline.emit({"team_id": "second"})
        assert time.monotonic() - started < 0.2
    finally:
        release_storage.set()
        assert pipeline.close(timeout=2)
    assert len(rows) == 2


def test_worker_retries_transient_storage_error(monkeypatch):
    attempts = []
    rows = []

    @contextmanager
    def flaky_connect():
        attempts.append(None)
        if len(attempts) == 1:
            raise OSError("sensitive provider response must not be exposed")
        yield RecordingConnection(rows)

    monkeypatch.setattr(trace_pipeline, "connect", flaky_connect)
    pipeline = TracePipeline(max_retries=2, retry_backoff=0.001)
    assert pipeline.emit({"team_id": "team", "error": "raw provider body"})
    assert pipeline.flush(timeout=2)
    snapshot = pipeline.status_snapshot()
    assert len(attempts) == 2
    assert snapshot["retries"] == 1
    assert snapshot["persisted"] == 1
    assert snapshot["failed"] == 0
    assert snapshot["last_error_type"] == "OSError"
    assert pipeline.close(timeout=1)
    assert rows[0][-1] == "request_failed"
    assert "sensitive" not in repr(snapshot)


def test_flush_timeout_and_close_drain(monkeypatch):
    storage_started = threading.Event()
    release_storage = threading.Event()
    rows = []

    @contextmanager
    def blocked_connect():
        storage_started.set()
        assert release_storage.wait(2)
        yield RecordingConnection(rows)

    monkeypatch.setattr(trace_pipeline, "connect", blocked_connect)
    pipeline = TracePipeline()
    assert pipeline.emit({"team_id": "team"})
    assert storage_started.wait(1)
    assert pipeline.flush(timeout=0.01) is False

    close_result = []
    closer = threading.Thread(target=lambda: close_result.append(pipeline.close(timeout=2)))
    closer.start()
    assert pipeline.status_snapshot()["accepting"] is False
    release_storage.set()
    closer.join(timeout=2)
    assert close_result == [True]
    assert pipeline.flush(timeout=0.1)
    assert pipeline.emit({"team_id": "after-close"}) is False
    snapshot = pipeline.status_snapshot()
    assert snapshot["persisted"] == 1
    assert snapshot["dropped"] == 1
    assert snapshot["worker_alive"] is False


def test_queue_overflow_is_counted_without_blocking(monkeypatch):
    storage_started = threading.Event()
    release_storage = threading.Event()
    rows = []

    @contextmanager
    def blocked_connect():
        storage_started.set()
        assert release_storage.wait(2)
        yield RecordingConnection(rows)

    monkeypatch.setattr(trace_pipeline, "connect", blocked_connect)
    pipeline = TracePipeline(queue_size=1)
    try:
        assert pipeline.emit({"team_id": "in-flight"})
        assert storage_started.wait(1)
        assert pipeline.emit({"team_id": "queued"})
        started = time.monotonic()
        assert pipeline.emit({"team_id": "overflow"}) is False
        assert time.monotonic() - started < 0.2

        snapshot = pipeline.status_snapshot()
        assert snapshot["queue_depth"] == 1
        assert snapshot["queue_capacity"] == 1
        assert snapshot["dropped"] == 1
        assert snapshot["emitted"] == 2
    finally:
        release_storage.set()
        assert pipeline.close(timeout=2)
    assert len(rows) == 2
