import queue
import threading
from app.database import connect


class TracePipeline:
    def __init__(self):
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def emit(self, trace: dict):
        self.queue.put(trace)

    def _run(self):
        while True:
            trace = self.queue.get()
            try:
                with connect() as con:
                    con.execute("""
                    INSERT INTO traces(team_id,route,provider,model,prompt_tokens,
                    completion_tokens,cost_inr,latency_ms,cache_hit,fallback,status,error)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    """, (
                        trace.get("team_id"), trace.get("route"), trace.get("provider"),
                        trace.get("model"), trace.get("prompt_tokens", 0),
                        trace.get("completion_tokens", 0), trace.get("cost_inr", 0),
                        trace.get("latency_ms", 0), int(trace.get("cache_hit", False)),
                        int(trace.get("fallback", False)), trace.get("status", 200),
                        trace.get("error"),
                    ))
            finally:
                self.queue.task_done()
