# FluxServe

**CPU inference serving and online latency-aware microbatch scheduling.**

FluxServe is an experimental ML systems project in C++20 and Python. It compares immediate, fixed-window, adaptive and learned batching policies under different arrival patterns.

[![Release checks](https://github.com/timspam556-debug/FluxServe/actions/workflows/ci.yml/badge.svg)](https://github.com/timspam556-debug/FluxServe/actions/workflows/ci.yml)

## Engineering highlights

- **Learn execution cost online.** Instead of a fixed batching window alone, [the latency predictor](include/fluxserve/predictor.hpp) estimates batch execution time using exponentially weighted least squares and [the C++ scheduler](include/fluxserve/batcher.hpp) chooses the largest available batch predicted to fit the oldest request's remaining budget. This is a lightweight mean-time estimate, not a hard deadline; the unit tests cover both the feasible choice and the already-late case.
- **Preserve throughput under overload.** A bounded FIFO rejects excess work. When even a singleton is predicted to be late, the scheduler drains the largest available batch up to its configured cap rather than falling back to individual execution. In the [synthetic 8,000 req/s experiment](docs/tail-benchmark.md), cap-16 batching achieved about 7,997 successful req/s versus 5,013 for immediate execution; the learned policy was not consistently better than fixed batching across loads. Across the complete experiment, 1,120,000 attempts yielded 840,752 completions, 279,248 rejections and zero backend failures. These are shared-host scheduler measurements, not a production SLA.
- **Verify real-model interoperability.** The [ONNX adapter](include/fluxserve/onnx.hpp) validates a narrow dynamic-batch float32 contract and executes the batch in one Runtime call. On 16 held-out digits from a trained MLP, Python and C++ adapters matched direct ONNX Runtime logits exactly in single and grouped modes ([parity report](docs/onnx-digits.md)). This is direct backend evidence, not an accuracy or gateway benchmark; the default HTTP/gRPC gateway does not expose ONNX.

## Architecture

```mermaid
flowchart TD
    HTTP[HTTP gateway] --> S[Shared service]
    RPC[gRPC gateway] --> S
    S --> C[LRU cache]
    S --> W[C++ worker]
    W --> R[Versioned registry]
    R --> Q[Bounded FIFO]
    Q --> P[Batch scheduler]
    P --> B[CPU executor]
    B --> L[Online latency model]
    L --> P
    S --> M[Prometheus metrics]
```

## Quick start

Requires a C++20 compiler, Make and Python 3.12.

```sh
make test worker
python tests/service_test.py
python tests/http_smoke.py
python scripts/server.py
```

Send a request:
```sh
python -c 'import json; print(json.dumps({"model":"mlp:v1","inputs":[1]*64}))' | curl -s -H 'Content-Type: application/json' -d @- http://localhost:8080/infer
```

HTTP: `GET /health`, `GET /models`, `POST /infer`, `GET /metrics`. The default model is a deterministic randomly initialized MLP, not a trained classifier. Set `CACHE_CAPACITY=0` on the HTTP gateway to disable both caching and in-flight sharing.

### Concurrent cache misses

When several callers ask for the same uncached model version and input, one
caller submits work. The others wait for its result outside the LRU lock. Each
gets a separate output list. A failed call wakes all waiters and leaves the key
available for retry. This is local to one service process.

In [five cold-burst runs](docs/cache-burst.md), 100 bursts of 16 identical
requests each took 100 worker calls, down from a median of 1,583. With 16
distinct inputs per burst both versions made 1,600 calls.

### gRPC

```sh
pip install -r requirements-grpc.txt
python -m grpc_tools.protoc -Iproto --python_out=scripts --grpc_python_out=scripts proto/fluxserve.proto
python tests/grpc_smoke.py
python scripts/grpc_server.py
```

The service listens on localhost:50051 by default. HTTP and gRPC are alternative entrypoints, each owning its worker.

### Monitoring

```sh
docker compose up --build
```

Local endpoints: HTTP 8080, Prometheus 9090, Grafana 3000. A provisioned dashboard displays request rate, hit ratio, P95 and errors. This is a local development stack; do not expose it to untrusted networks.

## Scheduling model

The scheduler fits batch execution time with exponentially weighted least squares, updating after successful backend calls. It constrains the batching window and selects the largest available batch predicted to fit the oldest request's latency budget. If even one request cannot meet the budget, it drains the largest batch instead of worsening overload. The deadline is best-effort, not a hard guarantee.

## Experiments

```sh
pip install numpy==2.3.5 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 python scripts/train.py
make trained-test build/benchmark
python scripts/repeat_benchmark.py 5 --output-dir results/new-benchmark
```

Two classifiers trained on sklearn Digits with a stratified 75/25 split (1,347 train, 450 held out). Exported weights are generated locally, and C++ logits are checked against Python for 16 held-out samples per model.

| Hidden width | Held-out accuracy |
|---|---:|
| 32 | 89.56% |
| 256 | 95.78% |

The files linked below are historical observations from the original fixed-order runner. The revised runner preserves them by default and writes a new output directory. It records scenario order, seed, planned and observed arrival rate, warmup count and measured requests; every policy receives the same nominal trace for a workload. Actual send times can differ due to OS scheduling. Warmup submits one request at a time; the learned predictor initially observes batch size 1, so this does not establish a steady-state predictor. Policy names distinguish immediate (batch size 1), fixed, adaptive and learned. P95 uses nearest-rank percentiles. Positive paired mean delta means the policy was slower than fixed at the same cap; the median of each policy's P95 and the mean of paired differences need not have the same ordering.

A short CPU pilot without trained weights:

```sh
make build/benchmark
python scripts/repeat_benchmark.py 2 --no-trained --requests 50 --warmup 10 --output-dir results/pilot-new
```

The bootstrap interval describes variation across repeated runs of this same host/workload. A short pilot is not evidence about rare tails or production performance.

Five repeated runs compare 1,000 requests in burst and nominal 4,000 req/s steady workloads, on a synthetic executor, randomly initialized MLP and both trained classifiers. The two trained executors use constant feature inputs for timing; classification accuracy is evaluated separately.

- [Raw observations](results/repeated.csv)
- [Paired bootstrap summary](results/summary.csv)
- [Training metrics](results/training.json)

Example: on the larger trained MLP under burst load, max batch 16, median P95 was 8.968 ms fixed and 9.409 ms learned. The paired mean delta was -0.56 ms (exploratory 95% bootstrap interval -1.81 to +0.56 ms). **This does not establish superiority.** Five repeats and non-randomized policy order are limited; performance depends on hardware and workload.

## Bounded queue and tail latency

A separate predeclared 10,000-attempt/scenario experiment compared immediate, fixed, adaptive and learned policies at two steady rates and burst load. All 112 scenario rows passed request accounting, with 840,752 completed and 279,248 rejected attempts, zero backend failures. At 8k nominal req/s on the synthetic executor, cap16 fixed/learned policies sustained ~8k successful req/s while immediate sustained ~5k after draining; cap16 policies had lower measured tail in this workload. See the [experiment report, raw CSV and plot](docs/tail-benchmark.md) for all outcomes and limitations. This is not a production benchmark and the 100k/scenario target was not reached.

## Optional ONNX backend

The C++ adapter supports one rank-2 float32 input and output, dynamic batch dimension and fixed feature widths. Download the ONNX Runtime Linux SDK, install Python `onnx`, and run:

```sh
make onnx-test ORT_ROOT=/absolute/path/to/sdk
```

The native integration test creates a dynamic-batch graph and verifies outputs through the scheduler. Native SDK downloads are blocked in the current CI environment; the separate Python ONNX Runtime executor is tested in CI using the official wheel. Neither ONNX adapter is exposed by the default gateway.

A separate actual-input test trained a tiny MLP on scikit-learn digits and compared 16 held-out inputs against direct ONNX Runtime. Both Python and native C++ adapter single/grouped comparisons passed, with measured maximum absolute logit difference 0.0 on this host. See [real-input parity, commands and scope](docs/onnx-digits.md). No training data or model weights are committed.

## Scope

Research prototype, not production-ready infrastructure. CPU only; no authentication, distributed model placement, arbitrary-rank ONNX tensors, or per-request cancellation. Cache keys include model version; only deterministic models should be cached. The HTTP gateway is a lightweight demo transport.

The short design pilot was executed on CPU (AMD EPYC shared virtual host, g++ C++20 `-O2`), with seeds 42/43, 50 measured requests and 10 sequential warmup requests per scenario. All 56 expected observations passed the complete-grid check. See [pilot raw rows](results/pilot-new/repeated.csv) and [paired summary](results/pilot-new/summary.csv); these are only a pipeline smoke check, not performance conclusions.
