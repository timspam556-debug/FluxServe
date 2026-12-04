# FluxServe

Experimental C++20 inference scheduler exploring throughput and tail-latency trade-offs under bursty workloads.

## Features

- Bounded asynchronous FIFO queue and future-based responses
- Fixed-window microbatching and a light-load adaptive wait heuristic
- Pluggable batch executor, graceful draining and exception propagation
- Concurrent counters for accepted, rejected, completed and failed requests
- Dependency-free CPU dense neural network with deterministic random weights

## Build and run

Requires a C++20 compiler and Make.

```sh
make test
make benchmark
./build/benchmark > results.csv
```

## Benchmark methodology

The benchmark submits 1,000 requests per configuration, either in one burst or at a nominal 4,000 requests/s. A separate collector measures observed response latency per request. It reports throughput, p50/p95/p99 and executed batches. The synthetic backend models fixed invocation overhead; the MLP computes actual dense layers with ReLU but is not trained and is not optimized for batching. Results are machine-dependent; repeat runs before drawing conclusions.

Example single local run, steady MLP, max batch 16:

| Policy | Throughput (req/s) | p95 (ms) |
|---|---:|---:|
| Fixed | 3996 | 0.621 |
| Adaptive | 3997 | 0.341 |
| Immediate (batch 1) | 4002 | 0.065 |

Adaptive waiting improves over fixed windows here, but immediate execution wins when the backend is cheap and the arrival rate is low. Under saturation, batching can improve throughput. No GPU or ONNX performance claims are made.

## Roadmap

- ONNX Runtime adapter and tensor validation
- RPC transport and model registry
- Learned execution-time predictor and latency-budget-aware scheduling
- Repeated benchmarks, overload tests and production telemetry

## End-to-end demo

```sh
make worker
python scripts/server.py
```

In another terminal:
```sh
python -c 'import json; print(json.dumps({"model":"mlp:v1","inputs":[1]*64}))' | curl -s -H 'Content-Type: application/json' -d @- http://localhost:8080/infer
```

Endpoints: GET /health, GET /models, POST /infer. The Python HTTP gateway multiplexes requests onto a persistent C++ process with bounded outstanding requests and ordered responses. This is a local experimental service, not an authenticated production endpoint.

### Learned scheduler

Online exponentially weighted least squares fits execution time as a function of batch size from observed backend calls. The predicted time constrains the waiting window and selects the largest available batch fitting the oldest request's remaining latency budget. When no batch fits, it executes one request. This is a best-effort target, not a hard latency guarantee. Prediction under unobserved batch sizes may be inaccurate.

See `results/example.csv` for one local run comparing fixed, adaptive and learned modes. The result is not statistically representative and the learner is not guaranteed to outperform a fixed policy.

### ONNX Runtime integration

The optional adapter supports a single rank-2 float32 input and output with dynamic batch dimension and fixed feature dimensions. Set `ORT_ROOT` to an extracted Linux ONNX Runtime C++ SDK, install Python `onnx`, then run `make onnx-test ORT_ROOT=/absolute/path`. The adapter is exercised independently of the HTTP service in CI; the default gateway serves the native MLP only. Local SDK and Docker are unavailable in the development environment, so those paths require external verification.

### Container

```sh
docker build -t fluxserve .
docker run --rm -p 127.0.0.1:8080:8080 fluxserve
```

### Limitations and future work

No GPU backend, no authentication, no gRPC transport, no distributed model placement, no production-grade request cancellation. Model registry versions are explicit names rather than a remote artifact store. The current HTTP service is a dependency-free alternative to gRPC. LRU response caching and external Prometheus/Grafana integration are not implemented.
