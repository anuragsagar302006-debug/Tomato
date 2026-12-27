import queue
import threading
import time

from app.database import connect


class TracePipeline:
    """Persist request traces off the request path using a bounded queue."""

    def __init__(
        self,
        queue_size=1000,
        max_retries=3,
        retry_backoff=0.05,
        max_retry_backoff=0.5,
    ):
        self.queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff = max(0.0, float(retry_backoff))
        self._max_retry_backoff = max(0.0, float(max_retry_backoff))

        self._condition = threading.Condition()
        self._accepting = True
        self._shutdown = threading.Event()
        self._pending = 0
        self._emitted = 0
        self._dropped = 0
        self._persisted = 0
        self._failed = 0
        self._retries = 0
        self._last_error_type = None

        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def emit(self, trace: dict):
        """Queue a trace without waiting for storage; return whether it was accepted."""
        # Copy before crossing the thread boundary so caller mutations cannot
        # change an event that has already been accepted.
        payload = dict(trace)
        with self._condition:
            if not self._accepting:
                self._dropped += 1
                return False
            try:
                self.queue.put_nowait(payload)
            except queue.Full:
                self._dropped += 1
                return False
            self._pending += 1
            self._emitted += 1
            return True

    def flush(self, timeout=None):
        """Wait until all accepted traces finish, returning False on timeout."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            while self._pending:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, timeout=5.0):
        """Stop accepting traces, drain queued work, and wait up to timeout."""
        with self._condition:
            self._accepting = False
            self._shutdown.set()
        self.worker.join(None if timeout is None else max(0.0, timeout))
        return not self.worker.is_alive()

    def status_snapshot(self):
        """Return operational counters without exposing trace or exception content."""
        with self._condition:
            return {
                "accepting": self._accepting,
                "worker_alive": self.worker.is_alive(),
                "queue_depth": self.queue.qsize(),
                "queue_capacity": self.queue.maxsize,
                "pending": self._pending,
                "emitted": self._emitted,
                "dropped": self._dropped,
                "persisted": self._persisted,
                "failed": self._failed,
                "retries": self._retries,
                "last_error_type": self._last_error_type,
            }

    def _persist(self, trace):
        error = trace.get("error")
        # Preserve the existing error column/field while avoiding storage of
        # provider error bodies, which may contain prompts or other sensitive data.
        safe_error = "request_failed" if error else None
        with connect() as con:
            con.execute(
                """
                INSERT INTO traces(team_id,route,provider,model,prompt_tokens,
                completion_tokens,cost_inr,latency_ms,provider_latency_ms,
                gateway_overhead_ms,pre_provider_ms,post_provider_ms,
                cache_hit,fallback,status,error)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    trace.get("team_id"),
                    trace.get("route"),
                    trace.get("provider"),
                    trace.get("model"),
                    trace.get("prompt_tokens", 0),
                    trace.get("completion_tokens", 0),
                    trace.get("cost_inr", 0),
                    trace.get("latency_ms", 0),
                    trace.get("provider_latency_ms"),
                    trace.get("gateway_overhead_ms"),
                    trace.get("pre_provider_ms"),
                    trace.get("post_provider_ms"),
                    int(trace.get("cache_hit", False)),
                    int(trace.get("fallback", False)),
                    trace.get("status", 200),
                    safe_error,
                ),
            )

    def _run(self):
        while True:
            try:
                trace = self.queue.get(timeout=0.1)
            except queue.Empty:
                with self._condition:
                    if self._shutdown.is_set() and self._pending == 0:
                        return
                continue

            try:
                for attempt in range(self._max_retries + 1):
                    try:
                        self._persist(trace)
                    except Exception as exc:
                        with self._condition:
                            self._last_error_type = type(exc).__name__
                        if attempt >= self._max_retries:
                            with self._condition:
                                self._failed += 1
                            break

                        with self._condition:
                            self._retries += 1
                        delay = min(
                            self._retry_backoff * (2 ** attempt),
                            self._max_retry_backoff,
                        )
                        if delay:
                            self._shutdown.wait(delay)
                    else:
                        with self._condition:
                            self._persisted += 1
                        break
            finally:
                self.queue.task_done()
                with self._condition:
                    self._pending -= 1
                    self._condition.notify_all()
