"""Count actual C++ calls on synchronized, cold bursts. Run from the repo root."""

import argparse
import csv
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from server import Worker
from service import Service


class CountingWorker:
    def __init__(self, worker):
        self.worker = worker
        self.lock = threading.Lock()
        self.calls = 0

    def infer(self, model, values):
        with self.lock:
            self.calls += 1
        return self.worker.infer(model, values)


def run(worker, width, distinct, bursts):
    counted = CountingWorker(worker)
    service = Service(counted, capacity=width)
    start = threading.Barrier(width, timeout=10)

    def request(key):
        start.wait()
        return service.infer("mlp:v1", [key] * 64)

    # Keep sequential reference traffic out of the counters, scheduler and LRU
    # under test. Both processes run the same deterministic, zero-bias MLP.
    with closing(Worker()) as reference, ThreadPoolExecutor(max_workers=width) as pool:
        zero = reference.infer("mlp:v1", [0] * 64)
        unit = reference.infer("mlp:v1", [1] * 64)
        if zero != [0.0] * 16 or len(unit) != 16 or unit == zero:
            raise RuntimeError("degenerate reference for mlp:v1")
        for i in range(bursts):
            # Fresh keys for every burst. Slow arrivals can still see a warm hit.
            keys = [1 + i * width + j % distinct for j in range(width)]
            expected = {
                key: reference.infer("mlp:v1", [key] * 64)
                for key in dict.fromkeys(keys)
            }
            outputs = list(pool.map(request, keys))
            for key, output in zip(keys, outputs, strict=True):
                if len(output) != 16 or output != expected[key]:
                    raise RuntimeError(f"reference mismatch in burst {i} for key {key}")
    hits = service.counts["cache_hits"]
    joined = service.counts["coalesced"]
    if counted.calls + hits + joined != bursts * width:
        raise RuntimeError("request accounting mismatch")
    return [width, distinct, bursts, counted.calls, hits, joined]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bursts", type=int, default=100)
    parser.add_argument("--width", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.width <= 64 or not 1 <= args.bursts <= 10000:
        parser.error("require 1..64 threads and 1..10000 bursts")

    rows = csv.writer(sys.stdout, lineterminator="\n")
    rows.writerow(["threads", "keys", "bursts", "worker_calls", "hits", "coalesced"])
    worker = Worker()
    try:
        worker.infer("mlp:v1", [0] * 64)
        for distinct in sorted({1, min(4, args.width), args.width}):
            rows.writerow(run(worker, args.width, distinct, args.bursts))
    finally:
        worker.close()


if __name__ == "__main__":
    main()
