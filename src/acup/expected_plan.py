"""
expected_plan.py, a plan made for how real receivers move, one of the starts of the robust plan's search
============================
On one pass in five (682 passes, the sample of acup.jitter; every pass with --every 1, which the robust plan needs), the defence is searched against the receivers' real movement: the
objective is the mean danger over 20 draws of acup.real_moves (each reacting receiver at the centre of his run plus a real
deviation from the other passes of the same match), with planning draws (seed 101000 plus the pass's place in params/draw_order.json)
kept apart from the test draws (seed 1000 plus that place, the draws of acup.real_moves). The search is the static plan's search (acup.grid_converge.plan:
grid descent on the reachable discs, then local refinement on the same offsets, the same rounds and cap) with only the objective
changed, started from where the defenders stood, from the static spots (S) and from the reaction-only spots (Ua); the best is kept.
Call it E.
The static plan that does not peek (S_c of acup.real_moves_centre) is searched again here, so the run stands on its own.
Reported on the test draws: E, S, S_c, R and Ua (mean, shares worse than staying put); with the attack still at the real positions;
and E and S_c under the adversarial replies at the six radii, judged as everywhere (acup.api.stress_test), next to the stored plans.
Written pass by pass; a run started again skips the passes already written.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/expected_plan/per_pass.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.expected_plan --workers 11              (one pass in five)
  PYTHONPATH=src python -u -m acup.expected_plan --every 1 --workers 11     (every pass)
  PYTHONPATH=src python -m acup.expected_plan --summary
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numba import njit

from .converged import TRUE_RADII, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, EPS, plan
from .multistart import judge_all, read_done
from .reach import disc_grid
from .real_moves import DRAWS, SEED0, draw_positions, places, pools

EVERY = 5
PLAN_SEED0 = 101000 + int(os.environ.get('ACUP_SEED_OFFSET', 0))   # planning draws of pass i seed PLAN_SEED0 + i (ACUP_SEED_OFFSET as in acup.real_moves)
PLANS = ('stay', 'S', 'S_c', 'R', 'Ua', 'E')
_M = None


def _init():
    global _M
    _M = load_model()


@njit(cache=True)
def mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P):
    """Mean danger over the draws P (draws x receivers x 2) of the reacting receivers' positions; att is restored."""
    nr = rec.shape[0]
    keep = np.empty((nr, 2))
    for j in range(nr):
        keep[j, 0] = att[rec[j], 0]
        keep[j, 1] = att[rec[j], 1]
    s = 0.0
    for t in range(P.shape[0]):
        for j in range(nr):
            att[rec[j], 0] = P[t, j, 0]
            att[rec[j], 1] = P[t, j, 1]
        s += danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for j in range(nr):
        att[rec[j], 0] = keep[j, 0]
        att[rec[j], 1] = keep[j, 1]
    return s / P.shape[0]


@njit(cache=True)
def plan_expected(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap, rec, P,
                  pos_out, stat):
    """acup.grid_converge.plan with refine on, the objective being the mean danger over the draws P. Same loops, same strict
    improvement, same cap (stat[1] is 1 when the cap was hit). Returns the objective, writes the positions to pos_out."""
    nd = dfn.shape[0]
    v = mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                val = mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            def_[k, 0] = px
            def_[k, 1] = py
    n = 0
    moved = True
    while moved and n < cap:
        moved = False
        n += 1
        for q in range(nd):
            k = dfn[q]
            x0 = def_[k, 0]
            y0 = def_[k, 1]
            px = x0
            py = y0
            for g in range(ox.shape[0]):
                x = x0 + ox[g]
                y = y0 + oy[g]
                if (x - dcx[q]) * (x - dcx[q]) + (y - dcy[q]) * (y - dcy[q]) > rad * rad + 1e-9:
                    continue
                def_[k, 0] = x
                def_[k, 1] = y
                val = mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P)
                if val < v - EPS:
                    v = val
                    px = x
                    py = y
                    moved = True
            def_[k, 0] = px
            def_[k, 1] = py
    if moved:
        stat[1] = 1
    for q in range(nd):
        pos_out[q, 0] = def_[dfn[q], 0]
        pos_out[q, 1] = def_[dfn[q], 1]
    return v


def one(arg):
    r, e, pool, i = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy(); a0 = att[rec, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy, ox, oy = steps(cfg.rad)
    spots = dict(stay=act, **{k: np.array([d[k] for d in e['defs']]) for k in ('S', 'R', 'Ua')})
    # S_c, the static search with the receivers at the centres of their runs (as acup.real_moves_centre)
    att[rec, 0] = rcx; att[rec, 1] = rcy
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
    plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, st)
    de[dfn, :2] = act; att[rec, :2] = a0
    spots['S_c'] = pos.copy()
    # E, against the planning draws, from three starts
    Pp = draw_positions(pool, sc.sgn, rcx, rcy, PLAN_SEED0 + i)
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)
    tries, best = {}, None
    for start in ('stay', 'S', 'Ua'):
        de[dfn, :2] = spots[start]
        pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
        v = plan_expected(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, Pp, pos, st)
        de[dfn, :2] = act
        tries[start] = dict(obj=float(v), cap_hit=int(st[1]))
        if best is None or v < best[0] - 1e-12:
            best = (v, pos.copy(), start)
    spots['E'] = best[1]

    def frozen(p):
        de[dfn, :2] = spots[p]; v = float(danger(att, de, *args)); de[dfn, :2] = act; return v

    def drawn(p, P):
        de[dfn, :2] = spots[p]; v = float(mean_draws(att, de, *args, rec, P)); de[dfn, :2] = act; return v
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    de[dfn, :2] = spots['E']
    e_rad = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
    de[dfn, :2] = spots['S_c']
    sc_rad = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
    de[dfn, :2] = act
    return dict(match=e['match'], event_id=e['event_id'], index=i, tries=tries, E_from=best[2],
                test={p: drawn(p, Pt) for p in PLANS}, plan_draws={p: drawn(p, Pp) for p in PLANS}, frozen={p: frozen(p) for p in PLANS},
                E_by_radius=e_rad, S_c_by_radius=sc_rad, spots={p: spots[p].round(4).tolist() for p in ('S_c', 'E')},
                move_E_m=float(np.mean(np.hypot(*(spots['E'] - act).T))))


def summary(R):
    rows = list(read_done(R / 'robust' / 'expected_plan' / 'per_pass.jsonl').values())
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(0); boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]

    def ci(f):
        v = [f(ix) for ix in boot]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    s = dict(n_passes=len(rows), draws=DRAWS, E_from={k: sum(q['E_from'] == k for q in rows) for k in ('stay', 'S', 'Ua')},
             E_cap_hit=int(sum(any(t['cap_hit'] for t in q['tries'].values()) for q in rows)), move_E_m=float(np.mean([q['move_E_m'] for q in rows])))
    for lab in ('test', 'plan_draws', 'frozen'):
        X = {p: np.array([q[lab][p] for q in rows]) for p in PLANS}
        b = {p: float(X[p].mean()) for p in PLANS}
        for p, base in (('Ua', 'S'), ('Ua', 'S_c'), ('E', 'S'), ('E', 'S_c'), ('Ua', 'E')):
            g = lambda ix, p=p, base=base: float((X['stay'][ix] - X[p][ix]).mean() / (X['stay'][ix] - X[base][ix]).mean() - 1)
            d = lambda ix, p=p, base=base: 100 * float((X[p][ix] - X[base][ix]).mean())
            b[f'{p}_over_{base}'] = g(np.arange(len(rows))); b[f'{p}_over_{base}_ci'] = ci(g)
            b[f'{p}_minus_{base}_pp'] = d(np.arange(len(rows))); b[f'{p}_minus_{base}_pp_ci'] = ci(d)
        for p in PLANS[1:]:
            b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        s[lab] = b
    # the adversarial replies, E next to the stored plans on the same passes
    keys = ['D' if r == 0 else f'{r:g}' for r in TRUE_RADII]
    for j, key in enumerate(keys):
        X = {p: np.array([eng[(q['match'], q['event_id'])]['by_radius'][p][j] for q in rows]) for p in ('stay', 'S', 'R', 'Ua')}
        X['E'] = np.array([q['E_by_radius'][j] for q in rows])
        X['S_c'] = np.array([q['S_c_by_radius'][j] for q in rows])
        b = {p: float(X[p].mean()) for p in X}
        for p in ('S', 'R', 'Ua', 'E', 'S_c'):
            b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        if key != 'D':
            for p in ('Ua', 'E', 'S_c'):
                g = lambda ix, p=p: float((X['stay'][ix] - X[p][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)
                b[p + '_over_S'] = g(np.arange(len(rows))); b[p + '_over_S_ci'] = ci(g)
        s['stress_' + key] = b
    (R / 'robust' / 'expected_plan' / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--every', type=int, default=EVERY, help='one pass in this many (5, the jitter sample, by default; 1 for every pass)')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'expected_plan'; out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
        eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        PO = pools(eng)
        fout = out / 'per_pass.jsonl'; done = set(read_done(fout))
        jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], i) for i, e in zip(places(eng), eng) if i % a.every == 0 and (e['match'], e['event_id']) not in done]
        print(f'{len(eng[::a.every])} passes (one in {a.every}; {len(eng[::a.every]) - len(jobs)} already done), {DRAWS} planning and {DRAWS} test draws, {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, j) for j in jobs]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                if n % 25 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    s = summary(R)
    print(json.dumps({k: v for k, v in s.items() if k in ('n_passes', 'E_from', 'E_cap_hit', 'test', 'stress_3.5')}, indent=1))


if __name__ == '__main__':
    main()
