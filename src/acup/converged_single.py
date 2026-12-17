"""
converged_single.py, the single-defender analysis of the page at the converged resolution, computed offline for every case
============================
The page's first screen moves one defender while the others stay. Here, for every moved defender of every attacking-third
pass (the defenders of results/converged/engine, about 20,000 cases), three spots are computed with only him moving, the
receivers chosen as on the page (acup.engine.solve_single, the four with the highest chosen probability) and every grid and
lattice offset multiplied by the attacking direction sgn, as the page walks them.
  S   lowest danger with the attack standing still, anywhere a visitor can put him. Starts at his actual spot, then every
      point of a 0.1 m lattice inside his reach circle, then 0.01 m and 0.001 m lattices around the best point (inside the
      circle), strict improvement. A free drag cannot beat it by more than the last lattice allows.
  R   lowest danger after the attack's reply within 3.5 m (0.5 m grid plus local refinement), found on a 1 m grid inside the
      circle (one sweep, as the page) and then a 0.25 m lattice within 1 m until he stops moving.
  Ua  the same search on the plain mean of the danger with the attack standing still and after replies within 0.875, 1.75
      and 3.5 m (the recommended plan).
Staying put, S, R and Ua are judged with the solver's reply and with the finer reply (grid rad / 28), and the larger of the
two is the value shown. Run in pure fpmath mode (ACUP_FPMATH=pure) so the page's JavaScript gives the same numbers.

Input  results/passes.jsonl, results/converged/engine/engine_passes.jsonl (which defenders move), the package model
Output <out>/single_cases.jsonl (one line per case), <out>/summary.json

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.converged_single --out results/converged/single --workers 8
  (--limit n for the first n passes, --resume to keep the cases already written)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .cachecheck import check_compiled
from .converged import JUDGE_DIV, PLAN_RADII, level_arrays, plan_mean, steps, _NO
from .danger import danger, load_model, top_receivers
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, plan, reply, lattice
from .grid_refine import fine_single
from .reach import centres, disc_grid
from .scene import scene_from_record

TOL = 1e-9
CFG = Config()
FGX, FGY = disc_grid(0.1, CFG.rad)
L1X, L1Y = lattice(0.01, 0.1)
L2X, L2Y = lattice(0.001, 0.01)


def single_pass(r, M, ids):
    """All moved defenders of one pass, one at a time."""
    cfg = CFG
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    sg = sc.sgn
    rec = top_receivers(att, de, *args, cfg.n_att)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, cfg.T)
    agx, agy, ox, oy = steps(cfg.rad)
    agx, agy, ox, oy = sg * agx, sg * agy, sg * ox, sg * oy
    dgx, dgy = (sg * g for g in disc_grid(1.0, cfg.rad))
    fgx, fgy = (sg * g for g in disc_grid(cfg.rad / JUDGE_DIV, cfg.rad))
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    GX, GY, LX, LY = sg * GX, sg * GY, sg * LX, sg * LY
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = []
    for pid in ids:
        me = int(np.where(sc.def_ids == pid)[0][0])
        dfn = np.array([me], dtype=np.int64)
        dcx, dcy = centres(sc.def_ids[dfn], de[dfn], sc.prev, cfg.T)
        cx, cy = float(dcx[0]), float(dcy[0])
        act = de[me, :2].copy()
        D0 = danger(att, de, *args)
        F, fx, fy = fine_single(att, de, *args, me, cx, cy, cfg.rad, sg * FGX, sg * FGY, sg * L1X, sg * L1Y, sg * L2X, sg * L2Y)
        S = (fx, fy) if F < D0 - 1e-12 else (float(act[0]), float(act[1]))
        pos = np.empty((1, 2)); sR = np.zeros(2, dtype=np.int64); sU = np.zeros(2, dtype=np.int64)
        t = time.perf_counter()
        plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, 1, True, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, sR)
        Rp = (float(pos[0, 0]), float(pos[0, 1])); tR = time.perf_counter() - t
        de[me, :2] = act
        t = time.perf_counter()
        plan_mean(att, de, *args, dfn, dcx, dcy, dgx, dgy, 1, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, pos, sU)
        Up = (float(pos[0, 0]), float(pos[0, 1])); tU = time.perf_counter() - t
        de[me, :2] = act
        q = dict(match=r['match'], event_id=r['event_id'], defender=int(pid), center=[cx, cy], act=[float(act[0]), float(act[1])],
                 S=list(S), R=list(Rp), Ua=list(Up), recv=[int(sc.att_ids[k]) for k in rec], R_cap=int(sR[1]), Ua_cap=int(sU[1]),
                 sec_R=tR, sec_Ua=tU)
        for name, p in (('stay', act), ('S', S), ('R', Rp), ('Ua', Up)):
            de[me, 0], de[me, 1] = p[0], p[1]
            own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st)
            fine = reply(att, de, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, _NO, _NO, cfg.rad, CAP, tmp, st)
            q[name + '_D'] = danger(att, de, *args)
            q[name + '_own'], q[name + '_fine'], q[name + '_max'] = own, fine, max(own, fine)
            de[me, :2] = act
        q['reply_cap'] = int(st[0] + sR[0] + sU[0])
        out.append(q)
    return out


_M = None


def _init():
    global _M
    _M = load_model()


def _work(job):
    r, ids = job
    return single_pass(r, _M, ids)


def summarize(rows):
    A = lambda k: np.array([q[k] for q in rows])
    s = dict(n_cases=len(rows), n_passes=len({(q['match'], q['event_id']) for q in rows}))
    for n in ('stay', 'S', 'R', 'Ua'):
        s[n + '_max_mean'] = float(A(n + '_max').mean()); s[n + '_D_mean'] = float(A(n + '_D').mean())
    for n in ('S', 'R', 'Ua'):
        s[n + '_worse_than_stay'] = float(np.mean(A(n + '_max') - A('stay_max') > TOL))
        s[n + '_worse_than_stay_1pp'] = float(np.mean(A(n + '_max') - A('stay_max') >= 0.01))
    s.update(n_R_cap=int(A('R_cap').sum()), n_Ua_cap=int(A('Ua_cap').sum()), n_reply_cap=int(A('reply_cap').sum()),
             sec_R_mean=float(A('sec_R').mean()), sec_Ua_mean=float(A('sec_Ua').mean()))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--engine', default='results/converged/engine')
    ap.add_argument('--out', default='results/converged/single'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None); ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if os.environ.get('ACUP_FPMATH') != 'pure':
        raise SystemExit('run with ACUP_FPMATH=pure, the mode of the page')
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(Path(a.engine) / 'engine_passes.jsonl')][:a.limit]
    path = out / 'single_cases.jsonl'
    done = set()
    if a.resume and path.exists():
        done = {(q['match'], q['event_id']) for q in map(json.loads, open(path))}
    jobs = [(passes[(q['match'], q['event_id'])], [d['id'] for d in q['defs']]) for q in rows if (q['match'], q['event_id']) not in done]
    print(f'{len(rows)} passes, {len(done)} already written, {len(jobs)} to run ({sum(len(j[1]) for j in jobs)} cases); {a.workers} processes', flush=True)
    _init()
    if jobs:
        check_compiled(_M, jobs[0][0])
    t0 = time.time()
    with open(path, 'a' if a.resume else 'w') as f, ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        fut = [ex.submit(_work, j) for j in jobs]
        for n, x in enumerate(as_completed(fut), 1):
            for q in x.result():
                f.write(json.dumps(q) + '\n')
            f.flush()
            if n % max(1, len(jobs) // 50) == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    res = [json.loads(l) for l in open(path)]
    s = summarize(res); s['seconds_this_run'] = round(time.time() - t0, 1)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == '__main__':
    main()
