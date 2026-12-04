# FluxServe

An experimental C++20 inference scheduler exploring throughput/latency trade-offs under bursty workloads.

## Current scope
Bounded request queue, asynchronous futures, deadline-based microbatching, graceful shutdown, pluggable batch executor. The initial benchmark uses a synthetic executor; it does not measure ONNX or GPU inference.

## Build and run
```sh
make test
make benchmark
```

## Roadmap
- ONNX Runtime backend and tensor validation
- RPC transport and model registry
- Fixed versus adaptive batching under reproducible workloads
- Learned execution-time predictor, evaluated against heuristic baselines
- Tail latency, throughput and overload measurements
