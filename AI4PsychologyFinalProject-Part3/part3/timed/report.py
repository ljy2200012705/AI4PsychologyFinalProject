"""Regenerate reports from saved trials. No calls to the model or Part1."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

from ..common import read, save
from .engine import GROUPS

TITLES = dict(S0='串行', S1='每 2 秒起草', S2='语义触发')
CLIP = dict(exact1800_head_down='低头', exact1800_neutral='平视')


def analyse(rows):
    pairs = {(r['clip'], r['group']): r for r in rows}
    if len(pairs) != len(rows) or len({r['kind'] for r in rows}) != 1 or len({r['model'] for r in rows}) != 1:
        raise ValueError('存在重复记录或混合实验')
    clips = list(dict.fromkeys(r['clip'] for r in rows))
    if any((c, g) not in pairs for c in clips for g in GROUPS):
        raise ValueError('缺少配对结果')
    formal = rows[0]['kind'] == 'recording' and set(clips) == {f'cn-{i:02}' for i in range(1,13)}
    stats = {}
    for g in GROUPS:
        group = [pairs[c,g] for c in clips]
        good = [r for r in group if r['valid']]
        values = sorted(r['latency_ms'] for r in good)
        def count(attr):
            return sum(int(x[attr]) for x in group)
        deltas = []
        for r in group:
            ref = pairs[r['clip'],'S0']
            delta = None
            if r['valid'] and ref['valid']:
                delta = round(ref['latency_ms'] - r['latency_ms'],1)
                deltas.append(delta)
            r['saved_ms'] = delta
        p50 = round(median(values),1) if values else None
        p90 = values[math.ceil(.9*len(values))-1] if values else None
        passed = None
        if formal and g != 'S0':
            passed = len(deltas) == len(clips) and p50 < stats['S0']['p50_ms']
        stats[g] = dict(total=len(clips), valid=len(good), p50_ms=p50, p90_ms=p90,
                        quicker=sum(d > 0 for d in deltas), paired=len(deltas), early_cut=count('early_cut'),
                        early=count('early'), stale=count('stale'), missing=count('missing'), reused=count('reused'),
                        within_2s=count('within_2s'), requests=count('requests'), discarded=count('discarded'),
                        api_usd=round(sum(r['api_usd'] for r in group),6) if all(
                            r['api_usd'] is not None for r in group) else None, passed=passed)
    return dict(formal=formal, groups=stats, clips=clips)


def report(folder):
    folder = Path(folder)
    rows = read(folder/'summary.json')
    summary = analyse(rows)
    save(folder/'metrics.json', summary)
    with (folder/'paired.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: ("'" + v if isinstance(v,str) and v.lstrip().startswith(('=', '+', '-', '@')) else v)
                        for k, v in row.items()})
    from .viewer import write_html
    write_html(folder, rows, summary)
    print('报告', (folder/'index.html').resolve())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    report(p.parse_args().folder)
