"""
converged_check.py, whether the converged resolution, scaled with the reach radius, is still converged at another radius
============================
acup.converged scales every step with the reach radius (defence grid rad / 1.75, attack grid rad / 7, refinement lattice
rad / 14 within rad / 3.5); the resolution was chosen at 3.5 m only (acup.grid_converge). For one radius this repeats the
3.5 m check on a few passes. Cell A is the converged search (attack grid rad / 7 plus refinement, cell d2r x a05r scaled);
cell B is the finest reference (attack grid rad / 14, two rounds, no refinement, cell d2r x a025 scaled). Staying put, the
refined S and the R of each cell are judged with A's reply, with B's reply and with a still finer one (grid rad / 28, cell
a0125 scaled). The criteria are those used at 3.5 m. A's own means within 0.5 points of B's own means, and A's R judged
with B's reply (and with the finest) within 0.5 points of B's R.

Input  results/passes.jsonl, results/engine/engine_passes.jsonl (pass list), the package model
Output <out>/check_<rad>.jsonl and check_<rad>_summary.json

Usage
  PYTHONPATH=src python -u -m acup.converged_check --rad 1.75 --step 85 --workers 6 --out results/converged/robust/check_reach
  PYTHONPATH=src python -u -m acup.converged_check --reach 1.5,9 --step 85 --workers 6 --out results/converged/robust/check_reach
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .cachecheck import check_compiled
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, lattice, plan, reply
from .converged import movers
from .reach import disc_grid
from .robust import _reach

TOL = 1e-9


def check_pass(r, M, cfgd, abs_steps=False):
    cfg = Config(**cfgd)
    rad = cfg.rad
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    k = rad / 3.5
    dgx, dgy = disc_grid(cfg.def_step, rad)
    ox, oy = lattice(0.25, 1.0) if abs_steps else lattice(0.25 * k, 1.0 * k)
    att_cells = dict(A=(disc_grid(0.5 if abs_steps else rad / 7, rad), True), B=(disc_grid(rad / 14, rad), False), F=(disc_grid(rad / 28, rad), False))
    ar = cfg.att_rounds
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64); tmp = np.empty((len(rec), 2))
    g2 = disc_grid(2.0 * k, rad)
    plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, rad, CAP, rec, rcx, rcy, *g2, ar, False, pos, st)
    plans = dict(stay=act, S=pos.copy())
    de[dfn, :2] = act
    sec = {}
    for c in ('A', 'B'):
        (gx, gy), ref = att_cells[c]
        t = time.perf_counter()
        plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, True, True, ox, oy, rad, CAP, rec, rcx, rcy, gx, gy, ar, ref, pos, st)
        sec[c] = time.perf_counter() - t
        plans['R' + c] = pos.copy()
        de[dfn, :2] = act
    out = dict(match=r['match'], event_id=r['event_id'], sec=sec, cap=int(st[0] + st[1]))
    for name, p in plans.items():
        de[dfn, :2] = p
        for c, ((gx, gy), ref) in att_cells.items():
            out[f'{name}|{c}'] = reply(att, de, *args, rec, rcx, rcy, gx, gy, ar, ref, ox, oy, rad, CAP, tmp, st)
        de[dfn, :2] = act
    return out


_M = None


def _init():
    global _M
    _M = load_model()


def _work(job):
    r, cfgd, abs_steps = job
    return check_pass(r, _M, cfgd, abs_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rad', type=float, default=None, help='radius with T = 1 s (centres unchanged)')
    ap.add_argument('--reach', default=None, help='T,a of a reach setting of acup.robust (radius, centres and earlier state as there)')
    ap.add_argument('--step', type=int, default=85)
    ap.add_argument('--abs', action='store_true', help='cell A with the 3.5 m steps unscaled (attack grid 0.5 m, lattice 0.25 m within 1 m)')
    ap.add_argument('--results', default='results'); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.reach:
        T, acc = (float(x) for x in a.reach.split(','))
        cfgd = _reach(T, acc)
        tag = f'T{T:g}_a{acc:g}'
    else:
        cfgd = dict(rad=a.rad, def_step=a.rad / 1.75)
        tag = f'{a.rad:g}'
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    if Config(**cfgd).prev_lag != 10:
        for q in load_passes(R / 'prev_states.jsonl'):
            if (q['match'], q['event_id']) in passes:
                passes[(q['match'], q['event_id'])]['prev_states'] = q
    keys = [(q['match'], q['event_id']) for q in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))][::a.step]
    jobs = [(passes[k], cfgd, a.abs) for k in keys]
    tag += '_abs' if a.abs else ''
    _init(); check_compiled(_M, jobs[0][0])
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for n, q in enumerate(ex.map(_work, jobs), 1):
            res.append(q)
            print(f'  {n}/{len(jobs)} passes  {time.time() - t0:.0f} s', flush=True)
    with open(out / f'check_{tag}.jsonl', 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    X = lambda key: np.array([q[key] for q in res])
    s = dict(config=cfgd, n_passes=len(res), cap=int(sum(q['cap'] for q in res)),
             sec_A=float(np.mean([q['sec']['A'] for q in res])), sec_B=float(np.mean([q['sec']['B'] for q in res])), judges={})
    for j in ('A', 'B', 'F'):
        B0, S = X(f'stay|{j}'), X(f'S|{j}')
        e = dict(stay=float(B0.mean()), S=float(S.mean()))
        for rr in ('RA', 'RB'):
            Rv = X(f'{rr}|{j}')
            e[rr] = float(Rv.mean())
            e[rr + '_over_S'] = float((B0 - Rv).mean() / (B0 - S).mean() - 1)
            e[rr + '_worse_than_stay'] = float(np.mean(Rv - B0 > TOL))
        e['S_worse_than_stay'] = float(np.mean(S - B0 > TOL))
        s['judges'][j] = e
    A, B, F = s['judges']['A'], s['judges']['B'], s['judges']['F']
    s['own_A_minus_own_B_pp'] = dict(stay=(A['stay'] - B['stay']) * 100, S=(A['S'] - B['S']) * 100, R=(A['RA'] - B['RB']) * 100,
                                     ratio=(A['RA_over_S'] - B['RB_over_S']) * 100)
    s['cross_RA_minus_RB_pp'] = dict(judged_B=(B['RA'] - B['RB']) * 100, judged_F=(F['RA'] - F['RB']) * 100)
    s['seconds'] = round(time.time() - t0, 1)
    (out / f'check_{tag}_summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
