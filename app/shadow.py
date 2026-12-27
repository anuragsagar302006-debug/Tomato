import asyncio
import logging


logger = logging.getLogger("tomato.shadow")


class ShadowRunner:
    """Run a bounded number of non-blocking candidate comparisons."""

    def __init__(self, capacity=32):
        self._capacity = max(1, int(capacity))
        self._tasks = set()
        self._accepting = True
        self._submitted = 0
        self._dropped = 0
        self._completed = 0
        self._failed = 0

    def submit(self, coroutine):
        if not self._accepting or len(self._tasks) >= self._capacity:
            self._dropped += 1
            coroutine.close()
            return False
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        self._submitted += 1
        task.add_done_callback(self._finished)
        return True

    def _finished(self, task):
        self._tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            self._failed += 1
            logger.error("Shadow task failed unexpectedly (%s)", type(exc).__name__)
        else:
            self._completed += 1

    def status(self):
        return {
            "accepting": self._accepting,
            "capacity": self._capacity,
            "active": len(self._tasks),
            "submitted": self._submitted,
            "dropped": self._dropped,
            "completed": self._completed,
            "failed": self._failed,
        }

    async def close(self, timeout=5.0):
        self._accepting = False
        if not self._tasks:
            return
        _done, pending = await asyncio.wait(self._tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
