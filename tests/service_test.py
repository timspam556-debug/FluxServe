import sys
import threading
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "scripts")
from service import Service

class Fake:
    def __init__(self): self.calls = 0
    def infer(self, model, x):
        self.calls += 1
        return [x[0]]

class Tests(unittest.TestCase):
    def test_lru(self):
        w = Fake()
        s = Service(w, 2)
        for i in [1, 2, 1, 3, 2]:
            self.assertEqual(s.infer("mlp:v1", [i]*64), [i])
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
        class Broken:
            def __init__(self): self.calls = 0
            def infer(self, model, values):
                self.calls += 1
                return [float("nan")] if self.calls == 1 else [0.5]
        worker = Broken()
        service = Service(worker)
        with self.assertRaisesRegex(RuntimeError, "invalid worker output"):
            service.infer("mlp:v1", [0]*64)
        self.assertIn("fluxserve_cache_entries 0", service.metrics())
        self.assertEqual(service.infer("mlp:v1", [0]*64), [0.5])
        self.assertEqual(service.infer("mlp:v1", [0]*64), [0.5])
        self.assertEqual(worker.calls, 2)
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
            if self.failure == "invalid":
                return [float("nan")]
            if self.failure:
                raise self.failure
        return [key]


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
        self.assertEqual(self.submit(2).result(timeout=2), [2])
        self.assertIn("fluxserve_inflight_keys 1", self.service.metrics())
        self.worker.release.set()
        outputs = [c.result(timeout=2) for c in calls]
        self.assertEqual(outputs, [[1]] * 6)
        self.assertEqual(len({id(y) for y in outputs}), 6)
        outputs[0][0] = 88
        self.assertEqual(self.submit().result(timeout=2), [1])
        self.assertEqual(self.worker.calls, {1: 1, 2: 1})
        metrics = self.service.metrics()
        for line in ("requests_total 8", "cache_misses_total 7", "cache_hits_total 1",
                     "worker_calls_total 2", "coalesced_total 5", "inflight_keys 0",
                     "cache_entries 1", "inference_seconds_count 8"):
            self.assertIn(f"fluxserve_{line}\n", metrics)
        self.assertEqual(self.submit(2).result(timeout=2), [2])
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
        self.assertEqual(self.submit().result(timeout=2), [1])
        self.assertEqual(self.worker.calls[1], 2)

    def test_backend_error_allows_retry(self):
        self.check_failed_burst(OverflowError("overloaded"), OverflowError, "overloaded")

    def test_invalid_result_allows_retry(self):
        self.check_failed_burst("invalid", RuntimeError, "invalid worker output")

    def test_disabled_cache_does_not_join(self):
        self.service = Service(self.worker, 0)
        first = self.submit()
        self.assertTrue(self.worker.started.wait(2))
        self.assertEqual(self.submit().result(timeout=2), [1])
        self.worker.release.set()
        self.assertEqual(first.result(timeout=2), [1])
        self.assertEqual(self.worker.calls[1], 2)
        self.assertIn("fluxserve_coalesced_total 0", self.service.metrics())


if __name__ == "__main__": unittest.main()
