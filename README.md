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
