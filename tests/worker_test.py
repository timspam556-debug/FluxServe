"""Regression tests for process failure, concurrent traffic and admission."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "scripts")
from server import Worker

class WorkerTests(unittest.TestCase):
    def test_concurrent_responses(self):
        worker = Worker()
        try:
            with ThreadPoolExecutor(max_workers=32) as pool:
                outputs = list(pool.map(lambda n: worker.infer("mlp:v1", [n]*64), range(96)))
            self.assertEqual(outputs[0], [0]*16)
            self.assertEqual(len(outputs), 96)
            for n, output in enumerate(outputs):
                self.assertEqual(len(output), 16)
                for a, b in zip(output, outputs[1]):
                    self.assertAlmostEqual(a, n*b, delta=0.001)
        finally:
            worker.close()

    def test_dead_worker(self):
        worker = Worker()
        try:
            worker.proc.kill()
            worker.proc.wait(timeout=5)
            self.assertFalse(worker.healthy())
            for _ in range(300):
                with self.assertRaises(RuntimeError):
                    worker.infer("mlp:v1", [0]*64)
        finally:
            worker.close()

if __name__ == "__main__":
    unittest.main()
