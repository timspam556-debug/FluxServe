"""Repeated paired runs; positive p95 delta means slower than fixed."""
import argparse
import csv
import io
import math
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


def summarize(rows, seed=42):
    groups = defaultdict(dict)
    for row in rows:
        key = (row['backend'], row['load'], row['policy'], row['max_batch'])
        run = int(row['run'])
        if run in groups[key]:
            raise ValueError(f'duplicate observation {key}/{run}')
        value = float(row['p95_ms'])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid p95 {key}/{run}')
        groups[key][run] = value
    result = []
    rng = random.Random(seed)
    for (backend, load, policy, size), values in sorted(groups.items()):
        baseline = groups[backend, load, 'immediate' if policy == 'immediate' else 'fixed', size]
        if set(values) != set(baseline) or len(values) < 2:
            raise ValueError('incomplete paired repetitions')
        diffs = [values[run] - baseline[run] for run in sorted(values)]
        draws = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
        result.append(dict(backend=backend, load=load, max_batch=size, policy=policy,
                           p95_median_ms=statistics.median(values.values()),
                           paired_mean_delta_ms=statistics.mean(diffs), bootstrap_low=draws[50],
                           bootstrap_high=draws[1949]))
    return result


def validate_run(rows, *, model_count, seed, requests, warmup, interval_us, capacity=None, budget_us=None):
    backends = ['synthetic', 'mlp'] + [f'trained_{i}' for i in range(model_count)]
    expected = {(backend, load, policy, cap) for backend in backends
                for load in ('burst', 'steady')
                for cap, policies in ((1, ('immediate',)), (4, ('fixed','adaptive','learned')),
                                      (16, ('fixed','adaptive','learned')))
                for policy in policies}
    actual = {(row['backend'], row['load'], row['policy'], int(row['max_batch'])) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError('incomplete or duplicated scenario grid')
    if {int(row['order']) for row in rows} != set(range(len(expected))):
        raise ValueError('invalid scenario order')
    for row in rows:
        if (int(row['seed']), int(row['requests']), int(row['warmup'])) != (seed, requests, warmup):
            raise ValueError('scenario configuration drift')
        expected_rate = 0 if row['load'] == 'burst' else 1e6 / interval_us
        if not math.isclose(float(row['nominal_rate']), expected_rate, abs_tol=.001):
            raise ValueError('nominal arrival rate drift')
        for field in ('req_per_second','p50_ms','p95_ms','p99_ms','actual_arrival_rate'):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid {field}')
        if not float(row['p50_ms']) <= float(row['p95_ms']) <= float(row['p99_ms']):
            raise ValueError('invalid percentile order')
        if capacity is not None:
            if (int(row['capacity']), int(row['budget_us'])) != (capacity, budget_us):
                raise ValueError('capacity/budget drift')
            completed, rejected, failed, violations = (int(row[name]) for name in ('completed','rejected','failed','budget_violations'))
            if min(completed,rejected,failed,violations)<0 or completed+rejected+failed!=requests or violations>completed:
                raise ValueError('invalid request accounting')
            if not math.isfinite(float(row['p999_ms'])) or float(row['p999_ms']) < float(row['p99_ms']):
                raise ValueError('invalid p99.9')
            if not math.isfinite(float(row['cpu_ms'])) or float(row['cpu_ms'])<0:
                raise ValueError('invalid CPU time')
            if int(row['peak_rss_kib']) < -1:
                raise ValueError('invalid process peak RSS')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('repeats', type=int, nargs='?', default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--requests', type=int, default=1000)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--interval-us', type=int, default=250)
    p.add_argument('--output-dir', type=Path, default=Path('results/new-benchmark'))
    p.add_argument('--no-trained', action='store_true')
    p.add_argument('--capacity', type=int, default=0)
    p.add_argument('--budget-us', type=int, default=2000)
    a = p.parse_args()
    if a.repeats < 2:
        p.error('need at least two runs')
    rows = []
    models = [] if a.no_trained else ['models/digits-32.weights', 'models/digits-256.weights']
    for run in range(a.repeats):
        output = subprocess.check_output(['./build/benchmark', *models, '--seed', str(a.seed+run),
                                          '--requests', str(a.requests), '--warmup', str(a.warmup),
                                          '--interval-us', str(a.interval_us), '--capacity', str(a.capacity),
                                          '--budget-us', str(a.budget_us)], text=True)
        current = list(csv.DictReader(io.StringIO(output)))
        validate_run(current, model_count=len(models), seed=a.seed+run, requests=a.requests,
                     warmup=a.warmup, interval_us=a.interval_us, capacity=a.capacity or a.requests, budget_us=a.budget_us)
        rows.extend(dict(row, run=run) for row in current)
        print(f'run {run+1}/{a.repeats}', flush=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, a.seed)
    for name, records in [('repeated.csv', rows), ('summary.csv', summary)]:
        with (a.output_dir/name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    main()
