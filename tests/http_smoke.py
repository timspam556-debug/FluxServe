import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import os

env = dict(os.environ, PORT="18080")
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
finally:
    p.terminate()
    p.wait(timeout=5)
