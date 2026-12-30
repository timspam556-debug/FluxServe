import json
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import os

env = dict(os.environ, PORT="18080", CACHE_CAPACITY="128")
p = subprocess.Popen(["python", "scripts/server.py"], env=env)
url = "http://127.0.0.1:18080"
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(url+"/health", timeout=1) as r:
                assert json.load(r)["healthy"]
            break
        except OSError:
            time.sleep(.05)
    else:
        raise RuntimeError("server not ready")
    def infer(i):
        req = urllib.request.Request(url+"/infer", data=json.dumps({"model":"mlp:v1","inputs":[i]*64}).encode(),
                                     headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.load(r)["outputs"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(infer, range(16)))
    assert all(len(y)==16 for y in outputs)
    assert outputs[0]==[0]*16
    assert outputs[1]!=outputs[2]

    # Open a full burst of independent connections to one uncached key.
    gate = threading.Barrier(16, timeout=10)
    def cold_request(_):
        gate.wait()
        return infer(42)

    with ThreadPoolExecutor(max_workers=16) as pool:
        repeated = list(pool.map(cold_request, range(16)))
    assert all(len(y) == 16 and y == repeated[0] for y in repeated)
    assert repeated[0] != outputs[0]
    with urllib.request.urlopen(url + "/metrics", timeout=5) as r:
        counters = r.read().decode().splitlines()
    assert "fluxserve_requests_total 32" in counters
    assert "fluxserve_worker_calls_total 17" in counters
finally:
    p.terminate()
    p.wait(timeout=5)
