"""Bound executor queues, including work that outlives coroutine timeouts."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


class CapacityError(RuntimeError):
    pass


class BoundedExecutor(ThreadPoolExecutor):
    def __init__(self, max_workers, *, thread_name_prefix="", max_pending=None):
        super().__init__(max_workers=max_workers, thread_name_prefix=thread_name_prefix)
        self._slots = BoundedSemaphore(max_pending or max_workers * 2)

    def submit(self, fn, /, *args, **kwargs):
        if not self._slots.acquire(blocking=False):
            raise CapacityError("Inference capacity reached")
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self._slots.release()
            raise
        # Release when native work really ends, not when an awaiter times out.
        future.add_done_callback(lambda _: self._slots.release())
        return future
