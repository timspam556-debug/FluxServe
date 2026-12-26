"""Summarize measured tail CSVs and render a dependency-free comparison SVG."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(paths):
    groups = defaultdict(list)
    for path in paths:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                rate = int(float(row['nominal_rate']))
                if row['load'] == 'burst':
                    # Each run directory is a separate repeat set, even for the common burst trace.
                    rate = 0
                groups[(row['backend'],row['load'],rate,int(row['max_batch']),row['policy'])].append(row)
    result=[]
    for (backend,load,rate,cap,policy),rows in sorted(groups.items()):
        totals={key:sum(int(r[key]) for r in rows) for key in ('requests','completed','rejected','failed','budget_violations')}
        result.append(dict(backend=backend,load=load,nominal_rate=rate,max_batch=cap,policy=policy,repeats=len(rows),
                           **totals,**{f'{key}_median':median(float(r[key]) for r in rows) for key in
                                       ('req_per_second','p50_ms','p95_ms','p99_ms','p999_ms','actual_arrival_rate','cpu_ms')},
                           process_peak_rss_kib_max=max(int(r['peak_rss_kib']) for r in rows),
                           budget_violation_fraction=totals['budget_violations']/totals['completed'],
                           rejection_fraction=totals['rejected']/totals['requests']))
    return result


def svg(rows):
    from html import escape
    chosen=[r for r in rows if r['backend']=='synthetic' and r['load']=='steady' and r['max_batch'] in (1,16)]
    # Log scale keeps the overloaded immediate case readable beside batched policies.
    import math
    max_log=max(math.log10(1+r['p99_ms_median']) for r in chosen)
    width,height=850,85+len(chosen)*40
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="sans-serif" fill="#10243d">',
           '<text x="20" y="27" font-size="18" font-weight="bold">Synthetic steady workload: median p99</text>',
           '<text x="20" y="48" font-size="12">Log length = log10(1 + p99 ms); values at right in ms. Two runs per group.</text>']
    for i,r in enumerate(chosen):
        y=75+i*40
        value=r['p99_ms_median']
        length=0 if max_log==0 else 470*math.log10(1+value)/max_log
        label=f"{r['nominal_rate']} req/s · cap {r['max_batch']} · {r['policy']}"
        lines += [f'<text x="20" y="{y+15}" font-size="12">{escape(label)}</text>',
                  f'<rect x="285" y="{y}" width="{length:.1f}" height="20" fill="#3783b8"/>',
                  f'<text x="{290+length:.1f}" y="{y+15}" font-size="12">{value:.3f}</text>']
    return '\n'.join(lines+['</g></svg>'])+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    rows=load(a.inputs)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    with (a.output_dir/'tail-summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (a.output_dir/'tail-p99.svg').write_text(svg(rows),encoding='utf-8')


if __name__=='__main__':main()
