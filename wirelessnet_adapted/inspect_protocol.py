"""Extract observable AFQL training settings from historical tqdm logs.
Missing values are NOT inferred from defaults. Review against original command.
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path


def inspect(path):
    info=defaultdict(lambda: {k:set() for k in ('loss','epoch_budget','initial_lr','patience')})
    with open(path,encoding='utf-8',errors='replace') as f:
        for line in f:
            m=re.search(r'\[(SC\d+/Throughput)\]',line)
            if not m: continue
            sc=m[1].split('/')[0]; data=info[sc]
            h=re.search(r'\bTrain\s+(MAE|MAPE)\b',line)
            if 'Epoch' in line and h: data['loss'].add(h[1].lower())
            if 'ep/s' in line or '?ep/s' in line or 's/ep' in line:
                b=re.search(r'\|\s*\d+/(\d+)\s*\[',line)
                if b: data['epoch_budget'].add(int(b[1]))
            if re.search(r'\]\s+1\s+[-+\d.]',line):
                lr=re.search(r'([\d.]+e[-+]\d+)\s+[\d.]+s\s*$',line,re.I)
                if lr: data['initial_lr'].add(float(lr[1]))
            p=re.search(r'patience=(\d+)',line)
            if p: data['patience'].add(int(p[1]))
    return {sc:{k:sorted(v) for k,v in vals.items()} for sc,vals in sorted(info.items())}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('logs',nargs='+',type=Path); a=p.parse_args()
    for path in a.logs:
        print(json.dumps({'log':str(path),'observed':inspect(path)},indent=2))
