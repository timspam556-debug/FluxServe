"""Transport-independent inference with a bounded LRU and per-key single-flight."""
from collections import OrderedDict, Counter
from concurrent.futures import Future
from copy import copy
import math
import threading
import time

MLP_OUTPUTS = 16


class Service:
    def __init__(self, worker, capacity=128):
        if capacity < 0:
            raise ValueError("negative cache capacity")
        self.worker = worker
        self.capacity = capacity
        self.cache = OrderedDict()
        self.pending = {}
        self.lock = threading.Lock()
        self.counts = Counter()
        self.buckets = (0.001, 0.005, 0.01, 0.05, 0.1, 1, 10)
        self.hist = [0] * len(self.buckets)
        self.total = 0.0

    def infer(self, model, values):
        if model != "mlp:v1" or not isinstance(values, list) or len(values) != 64:
            raise ValueError("expected mlp:v1 and 64 inputs")
        inputs = tuple(values)
        if not all(type(v) in (float, int) and abs(v) <= 1e6 and math.isfinite(v) for v in inputs):
            raise ValueError("invalid input")
        key = (model, inputs)
        start = time.monotonic()
        try:
            with self.lock:
                self.counts["requests"] += 1
                if key in self.cache:
                    self.counts["cache_hits"] += 1
                    self.cache.move_to_end(key)
                    return list(self.cache[key])
                self.counts["cache_misses"] += 1
                flight = self.pending.get(key)
                leader = flight is None
                if leader:
                    self.counts["worker_calls"] += 1
                    if self.capacity:
                        flight = self.pending[key] = Future()
                else:
                    self.counts["coalesced"] += 1
            # Never wait or run inference while holding the cache lock.
            if not leader:
                # Future.result() would re-raise the same instance for every
                # waiter and append unrelated callers to its traceback.
                failure = flight.exception()
                if failure is not None:
                    raise copy(failure).with_traceback(None) from None
                return list(flight.result())
            return self._compute(key, flight)
        except Exception:
            with self.lock:
                self.counts["errors"] += 1
            raise
        finally:
            elapsed = time.monotonic() - start
            with self.lock:
                self.total += elapsed
                self.counts["observed"] += 1
                for i, limit in enumerate(self.buckets):
                    self.hist[i] += elapsed <= limit

    def _compute(self, key, flight):
        model, inputs = key
        try:
            result = self.worker.infer(model, list(inputs))
            # mlp:v1 returns exactly 16 logits. Validate before publishing to
            # either the waiters or the cache, including in pass-through mode.
            if not isinstance(result, list) or len(result) != MLP_OUTPUTS or not all(
                type(v) in (float, int) and math.isfinite(v) for v in result
            ):
                raise RuntimeError("invalid worker output")
            if flight is None:  # Capacity zero bypasses both sharing and storage.
                return result
            output = tuple(result)
            with self.lock:
                self.cache[key] = output
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
                del self.pending[key]
        except BaseException as exc:
            if flight is not None:
                with self.lock:
                    del self.pending[key]
                flight.set_exception(exc)
            raise
        flight.set_result(output)
        return list(output)

    def metrics(self):
        with self.lock:
            lines = []
            for name in ("requests", "cache_hits", "cache_misses", "coalesced",
                         "worker_calls", "errors"):
                lines += [f"# TYPE fluxserve_{name}_total counter", f"fluxserve_{name}_total {self.counts[name]}"]
            lines += ["# TYPE fluxserve_cache_entries gauge", f"fluxserve_cache_entries {len(self.cache)}",
                      "# TYPE fluxserve_inflight_keys gauge", f"fluxserve_inflight_keys {len(self.pending)}",
                      "# TYPE fluxserve_inference_seconds histogram"]
            for b, n in zip(self.buckets, self.hist):
                lines.append(f'fluxserve_inference_seconds_bucket{{le="{b}"}} {n}')
            lines += [f'fluxserve_inference_seconds_bucket{{le="+Inf"}} {self.counts["observed"]}',
                      f'fluxserve_inference_seconds_count {self.counts["observed"]}',
                      f"fluxserve_inference_seconds_sum {self.total}"]
            return "\n".join(lines) + "\n"
