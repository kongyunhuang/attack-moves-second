"""
naive_setups.py, two defensive set-ups that this package did not search, judged like the plans
============================
An answer to "the model only grades its own plans": two simple rules for the same defenders the plans move, judged by the same
rule as everything else (acup.api.stress_test: the danger with the attack still, and after the reply within 0.875 m and 3.5 m,
each the larger of the solver's reply and the reply on a grid of step rad / 28).
  carry_on   every moved defender stands at the centre of his reachable disc, where his run was taking him (no decision)
  mark       every moved defender moves 2 m from where he stood straight towards the nearest of the reacting receivers, kept inside
             his reachable disc (radius 3.5 m round that centre), a close-marking rule
Staying put, the static plan and the robust plan are read from results/engine for the same passes.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/naive_setups/judged.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.naive_setups --workers 6
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, fine_reply, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, reply

RADII = (0.875, 3.5)
MARK_M = 2.0
_M = None


def _init():
    global _M
    _M = load_model()


def judge(att, de, args, rec, rcx, rcy, cfg, tmp, st):
    v = dict(D=float(danger(att, de, *args)))
    for rad in RADII:
        agx, agy, ox, oy = steps(rad)
        own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, tmp, st)
        fine = fine_reply(att, de, args, rec, rcx, rcy, rad, cfg.att_rounds, JUDGE_DIV, tmp, st)
        v[f'{rad:g}'] = float(max(own, fine))
    return v


def clamp(x, y, cx, cy, r):
    dx, dy = x - cx, y - cy; d = math.hypot(dx, dy)
    return (x, y) if d <= r else (cx + dx / d * r, cy + dy / d * r)


def judge_row(pair):
    r, e = pair
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    carry = np.column_stack([dcx, dcy])
    mark = np.empty_like(act)
    for q in range(len(dfn)):
        x, y = act[q]
        dd = [math.hypot(att[k, 0] - x, att[k, 1] - y) for k in rec]
        k = rec[int(np.argmin(dd))]; d = min(dd)
        step = min(MARK_M, d)
        tx, ty = (x, y) if d == 0 else (x + (att[k, 0] - x) / d * step, y + (att[k, 1] - y) / d * step)
        mark[q] = clamp(tx, ty, dcx[q], dcy[q], cfg.rad)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=e['match'], event_id=e['event_id'])
    for name, pos in (('carry_on', carry), ('mark', mark)):
        de[dfn, :2] = pos
        out[name] = judge(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        de[dfn, :2] = act
    out['stay'] = dict(D=e['D0'], **{f'{rad:g}': e['by_radius']['stay'][e['true_radii'].index(rad)] for rad in RADII})
    for n in ('S', 'Ua'):
        out[n] = dict(D=e['D_S' if n == 'S' else 'D_Ua'], **{f'{rad:g}': e['by_radius'][n][e['true_radii'].index(rad)] for rad in RADII})
    out['move_m'] = dict(carry_on=float(np.mean(np.hypot(*(carry - act).T))), mark=float(np.mean(np.hypot(*(mark - act).T))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'naive_setups'; out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    print(f'{len(eng)} passes, {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, row in enumerate(ex.map(judge_row, [(passes[(e['match'], e['event_id'])], e) for e in eng], chunksize=8)):
            rows.append(row)
            if (i + 1) % 200 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    with open(out / 'judged.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    summ = dict(n_passes=len(rows), mark_m=MARK_M, move_m={k: float(np.mean([r['move_m'][k] for r in rows])) for k in ('carry_on', 'mark')})
    for rad in ('D', '0.875', '3.5'):
        s = {k: float(np.mean([r[k][rad] for r in rows])) for k in ('stay', 'carry_on', 'mark', 'S', 'Ua')}
        for k in ('carry_on', 'mark', 'S', 'Ua'):
            s[f'{k}_worse'] = float(np.mean([r[k][rad] > r['stay'][rad] + 1e-9 for r in rows]))
        summ[rad] = s
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
