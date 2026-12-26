# Bounded-queue tail latency experiment

Measured on the same shared virtual AMD EPYC 9V74 CPU host, g++ 14.2.0 C++20 `-O2`, using synthetic and randomly initialized MLP executors (the trained classifier experiment remains historical). The actual FS01 base tree was `4b3d1fb4a7c5a2f11012ae7993316e507b776022`; measured source Git blobs: `benchmark.cpp` `7b5e5a9d05de1519ee4ab7822bea777fe07d41b4`, `repeat_benchmark.py` `e0fa84defe5e259788d889369593e6cb499651fe`.

The experiment was predeclared as two complete repeats, seeds 42/43, nominal steady rates 4,000 and 8,000 req/s; each repeat also includes all-at-once burst traces. The 50-request FS01 pilot suggested immediate synthetic throughput around 4.9k/s under burst, so the two steady rates straddle that observed capacity. Each run has the same 10,000 scheduled attempts and 100 sequential warmup requests, queue capacity 4,096 and a best-effort 2ms latency budget. Scenarios are shuffled per seed. The 100k attempts per scenario target was not executed: this smaller experiment is partial for rare-tail characterization. No flaky run was excluded.

```sh
make build/benchmark
python scripts/repeat_benchmark.py 2 --no-trained --requests 10000 --warmup 100 --capacity 4096 --budget-us 2000 --interval-us 250 --output-dir results/tail-4000
python scripts/repeat_benchmark.py 2 --no-trained --requests 10000 --warmup 100 --capacity 4096 --budget-us 2000 --interval-us 125 --output-dir results/tail-8000
python scripts/tail_report.py results/tail-4000/repeated.csv results/tail-8000/repeated.csv --output-dir results/tail-summary
```

All 112 scenario rows passed complete-grid, seed/order/configuration, percentile and request-accounting checks. Across the four complete repeats there were 1,120,000 attempts, 840,752 successes, 279,248 queue rejections, and zero backend failures. Rejected requests are excluded from successful latency and throughput; their fraction is separately reported. The scheduler has no enforced cancellation/timeout, so timed-out requests are not measured; budget violations among completed requests are counted instead. The throughput numerator is successfully completed requests, divided by time from start of arrivals through drain. The observer obtains futures in submission order, so its latency includes scheduling/collection delay. Nominal trace is identical across policies; actual send times and arrival rates vary.

P50/P95/P99/P99.9 use nearest rank over successful requests; p99.9 has around ten successful tail observations for a 10k run, fewer when the queue rejects requests. The summary uses medians of per-run percentiles (not pooled quantiles), pooled rejection and budget violation fractions, process CPU milliseconds during each scenario and Linux process lifetime peak RSS (not isolated per-scenario memory). The two burst repeat sets are pooled into four repeats because their trace does not depend on the steady rate; they use the same seeds twice. These are exploratory host measurements, not generalizable production/SLA evidence.

## Selected synthetic steady rows (two repeats each)

| Nominal req/s | Policy/cap | Successful req/s median | P50 ms | P95 ms | P99 ms | P99.9 ms | Over 2ms of completed | Rejected |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|4000|immediate/1|3999.66|0.216|28.166|39.202|43.215|15.685%|0%|
|4000|fixed/16|3999.22|0.576|0.883|1.214|2.526|0.285%|0%|
|4000|adaptive/16|3999.57|0.405|0.678|1.492|3.116|0.555%|0%|
|4000|learned/16|3999.25|0.573|0.922|1.581|3.690|0.675%|0%|
|8000|immediate/1|5013.38|376.417|708.882|737.802|744.006|99.735%|0%|
|8000|fixed/16|7996.66|0.587|0.882|1.442|4.327|0.540%|0%|
|8000|adaptive/16|7997.52|0.595|0.910|1.991|3.689|1.005%|0%|
|8000|learned/16|7997.09|0.592|0.873|1.054|2.467|0.240%|0%|

At nominal 8k/s the immediate executor was saturated and required substantial draining, whereas cap16 policies kept pace in this synthetic experiment. At 4k/s, all kept pace but immediate had worse measured tail. Learned is not consistently better than fixed across these two loads; only two repeats on an uncontrolled virtual host, so do not claim superiority. The burst stress test rejected many arrivals; inspect raw rows rather than comparing completed-only latencies as though availability were identical.

![Selected measured p99](../results/tail-summary/tail-p99.svg)

- [4k raw observations](../results/tail-4000/repeated.csv); SHA-256 `1125d079d7f78fc11a0312b9a24885ac034a0ef97080495e49413af7f2c10a07`
- [8k raw observations](../results/tail-8000/repeated.csv); SHA-256 `e2b0580234c122c05d64af8b2f24122cce978edd1b4be12dc49ce6441d802426`
- [All per-group aggregate rows](../results/tail-summary/tail-summary.csv); SHA-256 `85a10cd59f867223f1198350c61769d4a9956efeb1d9349220937192e46fb0e5`
