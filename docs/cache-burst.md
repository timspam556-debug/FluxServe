# How much work does a cold miss duplicate?

A completed-result LRU cannot serve a second request that arrives while the
first is still computing. [Service.infer](../scripts/service.py) now keeps a
future per active key alongside the LRU. The key is the same model version and
input tuple used by the cache. Pending work does not compete for LRU entries.
Gateway concurrency limits bound the number of active callers.

## Measurement

Each row below represents 1,600 requests. A barrier releases 16 calling threads
per burst. The next burst starts after all responses arrive and uses fresh keys.
Each key appears equally often within the burst. The driver counts calls at
the Python/C++ worker boundary and checks response dimensions and agreement for
repeated keys. The service uses a 16-entry LRU in both versions.

| Distinct keys per burst | Original worker calls, median [min, max] | With sharing, all five runs |
| ---: | ---: | ---: |
| 1 | 1,583 [1,561, 1,591] | 100 |
| 4 | 1,596 [1,592, 1,600] | 400 |
| 16 | 1,600 [1,600, 1,600] | 1,600 |

[Raw counts for all 30 cases](../results/cache-burst.csv). A late thread can
observe a completed cache hit even within one burst. Each process warmed the
C++ worker once before measurement. The order of the two versions alternated
over five runs, starting with the original. Local Windows x64, CPython 3.14.0,
MinGW GCC 16.2.0, C++20 with `-O2`. Both versions used the same worker binary.

These counts describe a synchronized burst against the built-in MLP. A worker
call is one submitted input. The C++ scheduler can still batch multiple inputs
together. HTTP, gRPC, end-to-end latency and realistic key frequencies were
outside this measurement. An unusually slow operation also delays its waiters.

## Reproduce

From this checkout, using a POSIX shell and a separate checkout for the baseline:

```sh
make worker
git worktree add --detach ../flux-original 3a9ea82d967816f784f7d29dae3cb9d15ac3a329
mkdir -p ../flux-original/build
cp build/worker ../flux-original/build/
driver="$PWD/benchmarks/cache_burst.py"
(cd ../flux-original && python "$driver")
python "$driver"
```

The driver imports the service from the working directory. Reversing the last
two commands changes the order for the next pair of runs.

## Accounting and failure behavior

For validated requests, `requests = cache_hits + cache_misses` and
`cache_misses = worker_calls + coalesced`. Prometheus exposes these counters
with the `fluxserve_` prefix and `_total` suffix. The `fluxserve_inflight_keys`
gauge counts active shared keys. Errors and latency are recorded per caller,
including waiters. With capacity zero every valid request reaches the worker.

[Concurrency tests](../tests/service_test.py) hold one worker call open while a
different key completes, exercise eviction and output isolation, and verify
retry after both an overloaded worker and a non-finite result.
