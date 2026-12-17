"""
single_blend.py, the robust plan (lam 0.5) for one defender at a time, for the page's single-defender cases
============================
acup.converged_single gives, for every moved defender of every attacking-third pass with only him moving, the static spot S, the
fixed-reach spot R and the reaction-only spot Ua. This adds the robust plan's spot for him alone, B: the search of Ua (a 1 m grid
over his reachable disc in one sweep, then the 0.25 m lattice within 1 m until he stops moving, every offset multiplied by the
attacking direction as the page walks them) on the robust plan's objective, half the mean danger over the 20 planning draws of
real movement plus half the mean danger after the solver's replies within 0.875, 1.75 and 3.5 m (acup.blend_plan, lam 0.5). The
receivers are those of the single-defender case (the four the passer is most likely to pick), the draws those of the pass in the
published results (seed 101000 plus its place in params/draw_order.json, the pool of its match as acup.real_moves). The search
starts from the best, on this objective, of where he stood, S and Ua. B is judged as the page judges a spot: with the attack still,
and after the larger of the solver's reply and the reply on a grid of step rad / 28 at 3.5 m and at 0.875 m (pure fpmath mode, so
the page's JavaScript gives the same numbers), and under the 20 test draws (seed 1000 plus the place).

Input   results/passes.jsonl, results/engine/engine_passes.jsonl (places and pools), results/converged/single/single_cases.jsonl,
        --cases <json list of [match, event_id, defender]>, --moment-pool (the cases acup.moments draws the play's moments from: every
        case where the tool's spot ends at least one point worse than staying put after the reply within 3.5 m, and the POOL_HOLDS cases
        where it ends most below staying put, at least two points), or --all
Output  <out>/single_blend.jsonl (one line per case; written case by case, a run started again skips the cases already there)

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.single_blend --cases cases.json --workers 11
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.single_blend --moment-pool --workers 11
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.single_blend --all --workers 11
"""
import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .blend_plan import blend_obj, plan_blend
from .converged import JUDGE_DIV, PLAN_RADII, _NO, level_arrays, steps
from .danger import danger, load_model, top_receivers
from .data import final_third, load_passes
from .engine import Config
from .expected_plan import PLAN_SEED0, mean_draws
from .grid_converge import CAP, reply
from .reach import centres, disc_grid
from .real_moves import SEED0, draw_positions, places, pools
from .scene import scene_from_record

LAM = 0.5
POOL_HOLDS = 500
_M = None


def _init():
    global _M
    _M = load_model()


def one_pass(arg):
    """Every listed defender of one pass, one at a time."""
    r, cases, pool, place = arg
    M, cfg = _M, Config()
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    sg = sc.sgn
    rec = top_receivers(att, de, *args, cfg.n_att)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, cfg.T)
    dgx, dgy = (sg * g for g in disc_grid(1.0, cfg.rad))
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    GX, GY, LX, LY = sg * GX, sg * GY, sg * LX, sg * LY
    _, _, ox, oy = (sg * g for g in steps(cfg.rad))
    Pp = draw_positions(pool, sg, rcx, rcy, PLAN_SEED0 + place)
    Pt = draw_positions(pool, sg, rcx, rcy, SEED0 + place)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)

    def judge(rad):
        agx, agy, jx, jy = (sg * g for g in steps(rad))
        fgx, fgy = (sg * g for g in disc_grid(rad / JUDGE_DIV, rad))
        own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, jx, jy, rad, CAP, tmp, st)
        fine = reply(att, de, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, _NO, _NO, rad, CAP, tmp, st)
        return float(own), float(fine)
    out = []
    for q in cases:
        assert [int(sc.att_ids[k]) for k in rec] == q['recv'], (q['match'], q['event_id'], q['defender'])
        me = int(np.where(sc.def_ids == q['defender'])[0][0])
        dfn = np.array([me], dtype=np.int64)
        dcx, dcy = centres(sc.def_ids[dfn], de[dfn], sc.prev, cfg.T)
        act = de[me, :2].copy()
        starts = dict(stay=act, S=np.array(q['S']), Ua=np.array(q['Ua']))
        sobj = {}
        for k, p in starts.items():
            de[me, 0], de[me, 1] = p[0], p[1]
            sobj[k] = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, CAP, tmp, st))
        de[me, :2] = act
        s0 = min(sobj, key=lambda k: sobj[k])
        de[me, 0], de[me, 1] = starts[s0][0], starts[s0][1]
        pos = np.empty((1, 2)); st2 = np.zeros(2, dtype=np.int64)
        t = time.perf_counter()
        v = plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, 1, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, pos, st2)
        sec = time.perf_counter() - t
        B = (float(pos[0, 0]), float(pos[0, 1]))
        de[me, 0], de[me, 1] = B
        own, fine = judge(cfg.rad)
        own8, fine8 = judge(0.875)
        row = dict(match=q['match'], event_id=q['event_id'], defender=q['defender'], place=place, lam=LAM, B=list(B), obj=float(v),
                   start=s0, start_obj=sobj, cap_hit=int(st2[1]), B_D=float(danger(att, de, *args)), B_own=own, B_fine=fine, B_max=max(own, fine),
                   B_0875=max(own8, fine8), B_test=float(mean_draws(att, de, *args, rec, Pt)), sec=sec)
        de[me, :2] = act
        row['stay_test'] = float(mean_draws(att, de, *args, rec, Pt))
        de[me, 0], de[me, 1] = q['S'][0], q['S'][1]
        row['S_test'] = float(mean_draws(att, de, *args, rec, Pt))
        de[me, :2] = act
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/converged/single_blend')
    ap.add_argument('--cases', default=None, help='json list of [match, event_id, defender]'); ap.add_argument('--all', action='store_true')
    ap.add_argument('--moment-pool', action='store_true', help='the cases the play moments are drawn from (see the header)')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if os.environ.get('ACUP_FPMATH') != 'pure':
        raise SystemExit('run with ACUP_FPMATH=pure, the mode of the page')
    if not (a.all or a.cases or a.moment_pool):
        raise SystemExit('give --cases, --moment-pool or --all')
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    place = {(e['match'], e['event_id']): i for i, e in zip(places(eng), eng)}
    PO = pools(eng)
    if a.moment_pool:
        sc = [json.loads(l) for l in open(R / 'converged' / 'single' / 'single_cases.jsonl')]
        bf = [q for q in sc if q['S_max'] - q['stay_max'] >= 0.01]
        hd = sorted([q for q in sc if q['stay_max'] - q['S_max'] >= 0.02], key=lambda q: q['S_max'] - q['stay_max'])[:POOL_HOLDS]
        want = {(q['match'], q['event_id'], q['defender']) for q in bf + hd}
    else:
        want = None if a.all else {(int(m), str(e), int(d)) for m, e, d in json.loads(Path(a.cases).read_text())}
    path = out / 'single_blend.jsonl'
    done = {(q['match'], q['event_id'], q['defender']) for q in map(json.loads, open(path))} if path.exists() else set()
    by = defaultdict(list)
    for q in map(json.loads, open(R / 'converged' / 'single' / 'single_cases.jsonl')):
        k = (q['match'], q['event_id'], q['defender'])
        if (want is None or k in want) and k not in done:
            by[k[:2]].append(q)
    if want is not None:
        missing = want - done - {k for v in by.values() for k in [(q['match'], q['event_id'], q['defender']) for q in v]}
        if missing:
            raise SystemExit(f'{len(missing)} cases are not in single_cases.jsonl, for example {sorted(missing)[:3]}')
    jobs = [(passes[k], qs, PO[k], place[k]) for k, qs in by.items()]
    n_cases = sum(len(j[1]) for j in jobs)
    print(f'robust plan lam {LAM} for one defender, {n_cases} cases in {len(jobs)} passes to run ({len(done)} already written), {a.workers} processes', flush=True)
    t0 = time.time(); n = 0
    with open(path, 'a') as f, ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        fut = [ex.submit(one_pass, j) for j in jobs]
        for x in as_completed(fut):
            for row in x.result():
                f.write(json.dumps(row) + '\n'); n += 1
            f.flush()
            el = time.time() - t0
            print(f'  {n}/{n_cases} cases  {el:.0f} s, about {el / max(n, 1) * (n_cases - n):.0f} s left', flush=True)
    print(f'done, {path}', flush=True)


if __name__ == '__main__':
    main()
