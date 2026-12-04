# FluxServe

**CPU inference serving and online latency-aware microbatch scheduling.**

FluxServe is an experimental ML systems project in C++20 and Python. It compares immediate, fixed-window, adaptive and learned batching policies under different arrival patterns.

[![Release checks](https://github.com/timspam556-debug/FluxServe/actions/workflows/ci.yml/badge.svg)](https://github.com/timspam556-debug/FluxServe/actions/workflows/ci.yml)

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

HTTP: `GET /health`, `GET /models`, `POST /infer`, `GET /metrics`. The default model is a deterministic randomly initialized MLP, not a trained classifier. Set `CACHE_CAPACITY=0` to disable caching.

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
python scripts/repeat_benchmark.py 5
```

Two classifiers trained on sklearn Digits with a stratified 75/25 split (1,347 train, 450 held out). Exported weights are generated locally, and C++ logits are checked against Python for 16 held-out samples per model.

| Hidden width | Held-out accuracy |
|---|---:|
| 32 | 89.56% |
| 256 | 95.78% |

Five repeated runs compare 1,000 requests in burst and nominal 4,000 req/s steady workloads, on a synthetic executor, randomly initialized MLP and both trained classifiers. The two trained executors use constant feature inputs for timing; classification accuracy is evaluated separately.

- [Raw observations](results/repeated.csv)
- [Paired bootstrap summary](results/summary.csv)
- [Training metrics](results/training.json)

Example: on the larger trained MLP under burst load, max batch 16, median P95 was 8.968 ms fixed and 9.409 ms learned. The paired mean delta was -0.56 ms (exploratory 95% bootstrap interval -1.81 to +0.56 ms). **This does not establish superiority.** Five repeats and non-randomized policy order are limited; performance depends on hardware and workload.

## Optional ONNX backend

The C++ adapter supports one rank-2 float32 input and output, dynamic batch dimension and fixed feature widths. Download the ONNX Runtime Linux SDK, install Python `onnx`, and run:

```sh
make onnx-test ORT_ROOT=/absolute/path/to/sdk
```

The native integration test creates a dynamic-batch graph and verifies outputs through the scheduler. Native SDK downloads are blocked in the current CI environment; the separate Python ONNX Runtime executor is tested in CI using the official wheel. Neither ONNX adapter is exposed by the default gateway.

## Scope

Research prototype, not production-ready infrastructure. CPU only; no authentication, distributed model placement, arbitrary-rank ONNX tensors, or per-request cancellation. Cache keys include model version; only deterministic models should be cached. The HTTP gateway is a lightweight demo transport.
