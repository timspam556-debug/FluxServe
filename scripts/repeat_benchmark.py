"""Repeated paired runs with deterministic bootstrap confidence intervals."""
import csv
import io
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
n=int(sys.argv[1]) if len(sys.argv)>1 else 5
if n < 2: raise ValueError("need at least two runs")
groups=defaultdict(list)
all_rows=[]
for run in range(n):
    output=subprocess.check_output(["./build/benchmark","models/digits-32.weights","models/digits-256.weights"],text=True)
    for row in csv.DictReader(io.StringIO(output)):
        row["run"]=run
        all_rows.append(row)
        groups[(row["backend"],row["load"],row["policy"],row["max_batch"])].append(float(row["p95_ms"]))
    print(f"run {run+1}/{n}",flush=True)
with open("results/repeated.csv","w") as f:
    w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
    w.writeheader(); w.writerows(all_rows)
rng=random.Random(42)
with open("results/summary.csv","w") as f:
    w=csv.writer(f)
    w.writerow(["backend","load","max_batch","policy","p95_median_ms","paired_mean_delta_ms","bootstrap_low","bootstrap_high"])
    for (backend,load,policy,size),values in sorted(groups.items()):
        base=groups[(backend,load,"fixed",size)]
        diffs=[a-b for a,b in zip(values,base)]
        draws=sorted(statistics.mean(rng.choices(diffs,k=n)) for _ in range(2000))
        w.writerow([backend,load,size,policy,statistics.median(values),statistics.mean(diffs),draws[50],draws[1949]])
