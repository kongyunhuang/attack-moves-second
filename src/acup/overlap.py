"""
overlap.py, how often players end up almost on top of each other
============================
The model treats each player as a point, so nothing stops two players from standing a metre apart or less. For every
attacking-third pass this counts, after the reply within 3.5 m (the larger of the two replies, as everywhere), whether two
reacting receivers end within 1 m of each other, for staying put, the static plan (S), the fixed-reach plan (R) and the robust
plan (Ua); and whether two moved defenders stand within 1 m of each other at the actual positions and under each plan.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/overlap/summary.json

Usage
  PYTHONPATH=src python -u -m acup.overlap --workers 3
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from .danger import load_model
from .data import final_third, load_passes
from .mechanisms import SETUPS, replies

NEAR = 1.0
_M = None


def _init():
    global _M
    _M = load_model()


def min_gap(pts):
    return min((float(np.hypot(*(a - b))) for a, b in combinations(pts, 2)), default=np.inf)


def one(arg):
    r, e = arg
    sc, dfn, rec, RP = replies(r, e, _M)
    out = dict(match=e['match'], event_id=e['event_id'])
    for name in SETUPS:
        out['rec_' + name] = min_gap(list(RP[name]['pos']))
        out['def_' + name] = min_gap(list(RP[name]['def_']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'overlap'; out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    print(f'{len(eng)} passes, {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, q in enumerate(ex.map(one, [(passes[(e['match'], e['event_id'])], e) for e in eng], chunksize=8)):
            rows.append(q)
            if (i + 1) % 200 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    names = dict(stay='actual', S='S', R='R', Ua='Ua')
    summ = dict(n_passes=len(rows), near_m=NEAR,
                receivers_after_reply={names[n]: float(np.mean([q['rec_' + n] < NEAR for q in rows])) for n in SETUPS},
                defenders={names[n]: float(np.mean([q['def_' + n] < NEAR for q in rows])) for n in SETUPS},
                receivers_after_reply_n={names[n]: int(np.sum([q['rec_' + n] < NEAR for q in rows])) for n in SETUPS},
                defenders_n={names[n]: int(np.sum([q['def_' + n] < NEAR for q in rows])) for n in SETUPS})
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
