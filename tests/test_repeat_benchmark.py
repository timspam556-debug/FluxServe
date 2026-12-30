import unittest
from unittest.mock import patch

from benchmarks import cache_burst
from scripts.repeat_benchmark import summarize, validate_run


class CacheBurstTests(unittest.TestCase):
    class Reference:
        def infer(self, model, values):
            return [float(values[0])] * 16

        def close(self):
            pass

    def test_compares_each_key_including_singletons(self):
        class Swapped:
            def infer(self, model, values):
                return [float(values[0] + 1)] * 16

        with patch.object(cache_burst, "Worker", self.Reference):
            for distinct in (1, 2, 4):
                with self.subTest(distinct=distinct), self.assertRaisesRegex(
                    RuntimeError, "reference mismatch"
                ):
                    cache_burst.run(Swapped(), 4, distinct, 1)

    def test_rejects_all_zero_worker_even_if_reference_is_broken(self):
        class Zeros(self.Reference):
            def infer(self, model, values):
                return [0.0] * 16

        with patch.object(cache_burst, "Worker", Zeros):
            with self.assertRaisesRegex(RuntimeError, "degenerate reference"):
                cache_burst.run(Zeros(), 4, 4, 1)

    def test_reference_calls_are_not_counted(self):
        with patch.object(cache_burst, "Worker", self.Reference):
            rows = cache_burst.run(self.Reference(), 4, 2, 3)
        self.assertEqual(rows[:4], [4, 2, 3, 6])
        self.assertEqual(sum(rows[3:]), 12)


class PairedSummaryTests(unittest.TestCase):
    def test_paired_delta_sign_and_order(self):
        rows = [dict(backend='synthetic', load='trace', policy=policy, max_batch='4', run=str(run), p95_ms=str(value))
                for policy, run, value in [('fixed', 1, 10), ('adaptive', 0, 7), ('fixed', 0, 5), ('adaptive', 1, 12)]]
        result = {row['policy']:row for row in summarize(rows)}
        self.assertEqual(result['adaptive']['paired_mean_delta_ms'], 2)
        self.assertEqual(result['adaptive']['bootstrap_low'], 2)
        self.assertEqual(result['adaptive']['bootstrap_high'], 2)
        self.assertEqual(result['fixed']['paired_mean_delta_ms'], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize(rows+[rows[0]])

    def test_immediate_self_baseline(self):
        rows = [dict(backend='mlp',load='burst',policy='immediate',max_batch='1',run=str(run),p95_ms=str(run+1)) for run in range(2)]
        self.assertEqual(summarize(rows)[0]['paired_mean_delta_ms'],0)

    def test_complete_run_grid(self):
        rows = []
        for backend in ('synthetic','mlp'):
            for load in ('burst','steady'):
                for cap, policies in ((1,('immediate',)), (4,('fixed','adaptive','learned')), (16,('fixed','adaptive','learned'))):
                    for policy in policies:
                        rows.append(dict(backend=backend,load=load,policy=policy,max_batch=str(cap),order=str(len(rows)), seed='42',requests='50',warmup='10',nominal_rate='0' if load=='burst' else '4000',actual_arrival_rate='3500',req_per_second='100', p50_ms='1',p95_ms='2',p99_ms='3'))
        opts = dict(model_count=0,seed=42,requests=50,warmup=10,interval_us=250)
        validate_run(rows, **opts)
        self.assertEqual(len(rows),28)
        extended = [dict(row, capacity='20',budget_us='2000',completed='30',rejected='20',failed='0',budget_violations='10',p999_ms='4',cpu_ms='1',peak_rss_kib='1000') for row in rows]
        validate_run(extended, **opts, capacity=20, budget_us=2000)
        with self.assertRaises(ValueError):
            validate_run([dict(extended[0],rejected='21'),*extended[1:]], **opts, capacity=20, budget_us=2000)
        for corrupted in (rows[:-1], [*rows[:-1],rows[0]], [dict(rows[0],p95_ms='nan'),*rows[1:]], [dict(rows[0],seed='43'),*rows[1:]]):
            with self.assertRaises(ValueError):
                validate_run(corrupted,**opts)
