"""Transport-independent inference service with bounded LRU and metrics."""
from collections import OrderedDict, Counter
import math
import threading
import time

class Service:
    def __init__(self, worker, capacity=128):
        if capacity < 0:
            raise ValueError("negative cache capacity")
        self.worker = worker
        self.capacity = capacity
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.counts = Counter()
        self.buckets = (0.001, 0.005, 0.01, 0.05, 0.1, 1, 10)
        self.hist = [0] * len(self.buckets)
        self.total = 0.0

    def infer(self, model, values):
        if model != "mlp:v1" or not isinstance(values, list) or len(values) != 64:
            raise ValueError("expected mlp:v1 and 64 inputs")
        if not all(type(v) in (float, int) and abs(v) <= 1e6 and math.isfinite(v) for v in values):
            raise ValueError("invalid input")
        key = (model, tuple(values))
        start = time.monotonic()
        try:
            with self.lock:
                self.counts["requests"] += 1
                if key in self.cache:
                    self.counts["cache_hits"] += 1
                    self.cache.move_to_end(key)
                    return list(self.cache[key])
                self.counts["cache_misses"] += 1
            result = self.worker.infer(model, values)
            if not isinstance(result, list) or not result or not all(
                type(v) in (float, int) and math.isfinite(v) for v in result
            ):
                raise RuntimeError("invalid worker output")
            with self.lock:
                if self.capacity:
                    self.cache[key] = tuple(result)
                    self.cache.move_to_end(key)
                    while len(self.cache) > self.capacity:
                        self.cache.popitem(last=False)
            return result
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

    def metrics(self):
        with self.lock:
            lines = []
            for name in ("requests", "cache_hits", "cache_misses", "errors"):
                lines += [f"# TYPE fluxserve_{name}_total counter", f"fluxserve_{name}_total {self.counts[name]}"]
            lines += ["# TYPE fluxserve_cache_entries gauge", f"fluxserve_cache_entries {len(self.cache)}",
                      "# TYPE fluxserve_inference_seconds histogram"]
            for b, n in zip(self.buckets, self.hist):
                lines.append(f'fluxserve_inference_seconds_bucket{{le="{b}"}} {n}')
            lines += [f'fluxserve_inference_seconds_bucket{{le="+Inf"}} {self.counts["observed"]}',
                      f'fluxserve_inference_seconds_count {self.counts["observed"]}',
                      f"fluxserve_inference_seconds_sum {self.total}"]
            return "\n".join(lines) + "\n"
