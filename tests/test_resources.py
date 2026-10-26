import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from src.batching import MicroBatcher
from src.executors import BoundedExecutor, CapacityError


class ExecutorTests(unittest.TestCase):
    def test_native_work_keeps_slot_until_done(self):
        release = threading.Event()
        pool = BoundedExecutor(1, max_pending=1)
        try:
            first = pool.submit(release.wait)
            self.assertFalse(first.cancel())
            with self.assertRaises(CapacityError):
                pool.submit(lambda: None)
            release.set()
            first.result(timeout=2)
            self.assertEqual(pool.submit(lambda: 42).result(timeout=2), 42)
        finally:
            release.set()
            pool.shutdown()


class BatchingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool = ThreadPoolExecutor(1)

    async def asyncTearDown(self):
        self.pool.shutdown()

    async def test_batch_order_and_wrong_result_count(self):
        batcher = MicroBatcher(lambda items: [x * 2 for x in items], self.pool,
                               max_batch=3, max_wait=0.01)
        batcher.start()
        try:
            self.assertEqual(await asyncio.gather(*(batcher.submit(i) for i in range(3))),
                             [0, 2, 4])
            self.assertEqual(batcher.stats()["largest_batch"], 3)
        finally:
            await batcher.stop()
        broken = MicroBatcher(lambda items: [], self.pool, max_wait=0)
        broken.start()
        try:
            with self.assertRaises(RuntimeError):
                await broken.submit(1)
        finally:
            await broken.stop()

    async def test_stop_cancels_items_already_removed_from_queue(self):
        batcher = MicroBatcher(lambda items: items, self.pool, max_wait=10)
        batcher.start()
        pending = asyncio.create_task(batcher.submit(1))
        await asyncio.sleep(0.01)
        self.assertEqual(batcher.stats()["queued"], 0)
        await batcher.stop()
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_cancelled_requests_do_not_run_inference(self):
        calls = []
        batcher = MicroBatcher(lambda items: calls.append(items) or items,
                               self.pool, max_wait=0.03)
        batcher.start()
        pending = asyncio.create_task(batcher.submit(1))
        await asyncio.sleep(0)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await asyncio.sleep(0.05)
        await batcher.stop()
        self.assertEqual(calls, [])

    async def test_submit_before_start_or_after_stop_fails(self):
        batcher = MicroBatcher(lambda items: items, self.pool)
        with self.assertRaises(RuntimeError):
            await batcher.submit(1)
        batcher.start()
        await batcher.stop()
        with self.assertRaises(RuntimeError):
            await batcher.submit(1)

class ConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_sibling_cancelled_on_error(self):
        from src.concurrency import gather_checks
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def waiting():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def broken():
            await started.wait()
            raise ValueError("bad inference")

        with self.assertRaises(ValueError):
            await gather_checks(waiting(), broken())
        self.assertTrue(cancelled.is_set())
