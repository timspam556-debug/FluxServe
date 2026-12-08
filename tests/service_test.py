import sys
import unittest
sys.path.insert(0, "scripts")
from service import Service

class Fake:
    def __init__(self): self.calls = 0
    def infer(self, model, x):
        self.calls += 1
        return [x[0]]

class Tests(unittest.TestCase):
    def test_lru(self):
        w = Fake()
        s = Service(w, 2)
        for i in [1, 2, 1, 3, 2]:
            self.assertEqual(s.infer("mlp:v1", [i]*64), [i])
        self.assertEqual(w.calls, 4)
        self.assertIn("fluxserve_cache_hits_total 1", s.metrics())
    def test_validation(self):
        s = Service(Fake())
        for values in [[float("nan")]*64, [True]*64, [1], [10**1000]*64]:
            with self.assertRaises(ValueError): s.infer("mlp:v1", values)
    def test_disabled(self):
        w = Fake()
        s = Service(w, 0)
        for _ in range(2): s.infer("mlp:v1", [0]*64)
        self.assertEqual(w.calls, 2)

    def test_failed_output_not_cached(self):
        class Broken:
            def __init__(self): self.calls = 0
            def infer(self, model, values):
                self.calls += 1
                return [float("nan")] if self.calls == 1 else [0.5]
        worker = Broken()
        service = Service(worker)
        with self.assertRaisesRegex(RuntimeError, "invalid worker output"):
            service.infer("mlp:v1", [0]*64)
        self.assertIn("fluxserve_cache_entries 0", service.metrics())
        self.assertEqual(service.infer("mlp:v1", [0]*64), [0.5])
        self.assertEqual(service.infer("mlp:v1", [0]*64), [0.5])
        self.assertEqual(worker.calls, 2)
        self.assertIn("fluxserve_errors_total 1", service.metrics())

if __name__ == "__main__": unittest.main()
