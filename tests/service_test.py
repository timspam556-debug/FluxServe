import sys
import threading
import time
import traceback
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
sys.path.insert(0, "scripts")
from service import Service

class Fake:
    def __init__(self): self.calls = 0
    def infer(self, model, x):
        self.calls += 1
        return [x[0]] * 16

class Tests(unittest.TestCase):
    def test_lru(self):
        w = Fake()
        s = Service(w, 2)
        for i in [1, 2, 1, 3, 2]:
            self.assertEqual(s.infer("mlp:v1", [i]*64), [i] * 16)
        self.assertEqual(w.calls, 4)
        self.assertIn("fluxserve_cache_hits_total 1", s.metrics())
    def test_validation(self):
        s = Service(Fake())
        for values in [[float("nan")]*64, [True]*64, [1], [10**1000]*64]:
            with self.assertRaises(ValueError): s.infer("mlp:v1", values)
    def test_disabled(self):
        w = Fake()
        s = Service(w, 0)
        for _ in range(2): s.infer("mlp:v1", [0]*64)
        self.assertEqual(w.calls, 2)

    def test_failed_output_not_cached(self):
        malformed = [[], [0.0], [0.0] * 15, [0.0] * 17, [True] * 16,
                     [float("nan")] * 16, [float("inf")] * 16]
        for capacity in (0, 1):
            for bad in malformed:
                with self.subTest(capacity=capacity, bad=bad):
                    worker = Mock()
                    worker.infer.side_effect = [bad, [0.5] * 16, [0.5] * 16]
                    service = Service(worker, capacity)
                    with self.assertRaisesRegex(RuntimeError, "invalid worker output"):
                        service.infer("mlp:v1", [0]*64)
                    self.assertFalse(service.cache)
                    self.assertFalse(service.pending)
                    for _ in range(2):
                        self.assertEqual(service.infer("mlp:v1", [0]*64), [0.5] * 16)
                    self.assertEqual(worker.infer.call_count, 2 if capacity else 3)
                    self.assertIn("fluxserve_errors_total 1", service.metrics())

class PausedWorker:
    """Keep the first key cold until the test has observed the other callers."""

    def __init__(self, failure=None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = Counter()
        self.lock = threading.Lock()
        self.failure = failure

    def infer(self, model, values):
        key = values[0]
        with self.lock:
            self.calls[key] += 1
            pause = key == 1 and self.calls[key] == 1
        if pause:
            self.started.set()
            if not self.release.wait(5):
                raise TimeoutError("test worker timed out")
            if isinstance(self.failure, list):
                return self.failure
            if self.failure:
                raise self.failure
        return [key] * 16


class ConcurrentTests(unittest.TestCase):
    def setUp(self):
        self.worker = PausedWorker()
        self.service = Service(self.worker, capacity=1)
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.worker.release.set)

    def submit(self, key=1):
        return self.pool.submit(self.service.infer, "mlp:v1", [key] * 64)

    def joined_requests(self, count):
        calls = [self.submit()]
        self.assertTrue(self.worker.started.wait(2))
        calls.extend(self.submit() for _ in range(count - 1))
        deadline = time.monotonic() + 2
        while f"fluxserve_coalesced_total {count - 1}\n" not in self.service.metrics():
            if time.monotonic() >= deadline:
                self.fail("callers failed to join the pending key")
            time.sleep(0.001)
        return calls

    def test_share_only_matching_misses(self):
        calls = self.joined_requests(6)
        # A distinct key must finish before the paused leader can proceed.
        self.assertEqual(self.submit(2).result(timeout=2), [2] * 16)
        self.assertIn("fluxserve_inflight_keys 1", self.service.metrics())
        self.worker.release.set()
        outputs = [c.result(timeout=2) for c in calls]
        self.assertEqual(outputs, [[1] * 16] * 6)
        self.assertEqual(len({id(y) for y in outputs}), 6)
        outputs[0][0] = 88
        self.assertEqual(self.submit().result(timeout=2), [1] * 16)
        self.assertEqual(self.worker.calls, {1: 1, 2: 1})
        metrics = self.service.metrics()
        for line in ("requests_total 8", "cache_misses_total 7", "cache_hits_total 1",
                     "worker_calls_total 2", "coalesced_total 5", "inflight_keys 0",
                     "cache_entries 1", "inference_seconds_count 8"):
            self.assertIn(f"fluxserve_{line}\n", metrics)
        self.assertEqual(self.submit(2).result(timeout=2), [2] * 16)
        self.assertEqual(self.worker.calls[2], 2)

    def check_failed_burst(self, failure, error, message):
        self.worker.failure = failure
        calls = self.joined_requests(4)
        self.worker.release.set()
        for call in calls:
            with self.assertRaisesRegex(error, message):
                call.result(timeout=2)
        metrics = self.service.metrics()
        self.assertIn("fluxserve_errors_total 4", metrics)
        self.assertIn("fluxserve_inflight_keys 0", metrics)
        self.assertIn("fluxserve_cache_entries 0", metrics)
        self.assertEqual(self.submit().result(timeout=2), [1] * 16)
        self.assertEqual(self.worker.calls[1], 2)

    def test_backend_error_allows_retry(self):
        self.check_failed_burst(OverflowError("overloaded"), OverflowError, "overloaded")

    def test_waiters_have_independent_exceptions_and_tracebacks(self):
        self.worker.failure = TimeoutError("deadline")
        calls = self.joined_requests(8)
        self.worker.release.set()
        # Inspect without re-raising in the test thread.
        errors = [call.exception(timeout=2) for call in calls]
        self.assertEqual(len({id(exc) for exc in errors}), len(calls))
        for exc in errors:
            self.assertIsInstance(exc, TimeoutError)
            self.assertEqual(exc.args, ("deadline",))
            stack = traceback.extract_tb(exc.__traceback__)
            frames = [f for f in stack if f.filename.endswith("service.py") and f.name == "infer"]
            self.assertEqual(len(frames), 1)
        self.assertEqual(self.worker.calls[1], 1)
        self.assertFalse(self.service.pending)

    def test_invalid_result_allows_retry(self):
        self.check_failed_burst([float("nan")] * 16, RuntimeError, "invalid worker output")

    def test_short_result_fails_entire_burst_and_allows_retry(self):
        self.check_failed_burst([0.2], RuntimeError, "invalid worker output")

    def test_disabled_cache_does_not_join(self):
        self.service = Service(self.worker, 0)
        first = self.submit()
        self.assertTrue(self.worker.started.wait(2))
        self.assertEqual(self.submit().result(timeout=2), [1] * 16)
        self.worker.release.set()
        self.assertEqual(first.result(timeout=2), [1] * 16)
        self.assertEqual(self.worker.calls[1], 2)
        self.assertIn("fluxserve_coalesced_total 0", self.service.metrics())


if __name__ == "__main__": unittest.main()
