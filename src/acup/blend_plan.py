"""
blend_plan.py, the robust plan (lam 0.5) and the other plans between the plan made for real movement and the reaction-only plan
============================
The trade-off line between E (acup.expected_plan, made for how real receivers move) and the reaction-only plan (Ua, made for the
solver's replies). lam 0.5 on every pass is the recommended robust plan. On one pass in five (682 passes) or every pass, the objective is
    lam * (mean danger over the 20 planning draws of real movement) + (1 - lam) * (mean danger after the solver's replies within
    0.875, 1.75 and 3.5 m)
so lam = 0.25 is the reaction-only plan with its attack-still term replaced by real movement, and lam = 1 is E. The search is the
reaction-only plan's (acup.converged.plan_mean: grid descent on the reachable discs, then local refinement until nobody moves, the same rounds,
steps and cap) with only the objective changed. It starts from the best, on this objective, of three set-ups (where the defenders
stood, the reaction-only spots, the E spots of acup.expected_plan), one search per lam. Each plan is read like E: on the test draws (the
draws of acup.real_moves), with the attack still, and after the larger of the two replies at the six radii (acup.api.stress_test).
Written pass by pass; a run started again skips the passes already written.

The spots are stored rounded to 1e-4 m. They lie on the search's 0.25 m lattice around centres given to the centimetre, so the rounding
only removes float noise of about 1e-15 m: the objective recomputed at the stored spots equals the stored obj within 1e-12 on 3,406
of the 3,407 passes of lam 0.5, and on one (2006229 8_294) that noise flips a tie in a reply search and the objective differs by
1.8e-4. The judged values (by_radius, frozen, test) recomputed at the stored spots agree within 5e-16 on 110 passes checked.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/expected_plan/per_pass.jsonl (the E spots)
Output  results/robust/blend_plan/per_pass_lam<lam>.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.blend_plan --lam 0.25 0.5 --workers 11            (one pass in five)
  PYTHONPATH=src python -u -m acup.blend_plan --lam 0.25 --every 1 --workers 11       (every pass, after acup.expected_plan --every 1)
  PYTHONPATH=src python -u -m acup.blend_plan --lam 0.25 --every 1 --reverse --workers 11   (a second machine, from the last pass back; merge the two files)
  PYTHONPATH=src python -m acup.blend_plan --summary
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numba import njit

from .converged import PLAN_RADII, TRUE_RADII, level_arrays, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .expected_plan import EVERY, PLAN_SEED0, mean_draws
from .grid_converge import CAP, EPS, reply
from .multistart import judge_all, read_done
from .reach import disc_grid
from .real_moves import DRAWS, SEED0, draw_positions, places, pools

_M = None


def _init():
    global _M
    _M = load_model()


@njit(cache=True)
def blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat):
    v = 0.0
    for l in range(GN.shape[0]):
        v += reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX[l, :GN[l]], GY[l, :GN[l]],
                   arounds, True, LX[l], LY[l], RADS[l], cap, tmp, stat)
    return lam * mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P) + (1.0 - lam) * v / GN.shape[0]


@njit(cache=True)
def plan_blend(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap,
               rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, pos_out, stat):
    """acup.converged.plan_mean with blend_obj in place of mean_obj."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    v = blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                val = blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat)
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
                val = blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat)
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
    r, e, pool, i, lam, espots = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    Pp = draw_positions(pool, sc.sgn, rcx, rcy, PLAN_SEED0 + i)
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    starts = dict(stay=act, Ua=np.array([d['Ua'] for d in e['defs']]), E=np.array(espots))

    def obj(pos):
        de[dfn, :2] = pos
        v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, lam, cfg.att_rounds, CAP, tmp, st))
        de[dfn, :2] = act
        return v
    start_obj = {k: obj(v) for k, v in starts.items()}
    s0 = min(start_obj, key=lambda k: start_obj[k])
    de[dfn, :2] = starts[s0]
    pos = np.empty((len(dfn), 2)); st2 = np.zeros(2, dtype=np.int64)
    v = plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, lam, cfg.att_rounds, pos, st2)
    de[dfn, :2] = pos
    rad6 = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
    frozen = float(danger(att, de, *args))
    test = float(mean_draws(att, de, *args, rec, Pt))
    de[dfn, :2] = act
    return dict(match=e['match'], event_id=e['event_id'], index=i, lam=lam, start_obj=start_obj, start=s0, obj=float(v), cap_hit=int(st2[1]),
                test=test, frozen=frozen, by_radius=rad6, spots=pos.round(4).tolist(), move_m=float(np.mean(np.hypot(*(pos - act).T))))


def summary(R, lams):
    out = R / 'robust' / 'blend_plan'
    ep = {(q['match'], q['event_id']): q for q in read_done(R / 'robust' / 'expected_plan' / 'per_pass.jsonl').values()}
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    keys = ['D' if r == 0 else f'{r:g}' for r in TRUE_RADII]
    s = dict(draws=DRAWS, lams={})
    for lam in lams:
        rows = list(read_done(out / f'per_pass_lam{lam:g}.jsonl').values())
        if not rows:
            continue
        match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
        rng = np.random.default_rng(0); boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
        k_ = [(q['match'], q['event_id']) for q in rows]
        T = dict(stay=np.array([ep[k]['test']['stay'] for k in k_]), S=np.array([ep[k]['test']['S'] for k in k_]), S_c=np.array([ep[k]['test']['S_c'] for k in k_]),
                 Ua=np.array([ep[k]['test']['Ua'] for k in k_]), E=np.array([ep[k]['test']['E'] for k in k_]), B=np.array([q['test'] for q in rows]))
        b = dict(n_passes=len(rows), cap_hit=int(sum(q['cap_hit'] for q in rows)), start={k: sum(q['start'] == k for q in rows) for k in ('stay', 'Ua', 'E')},
                 move_m=float(np.mean([q['move_m'] for q in rows])))
        b['test'] = {p: float(T[p].mean()) for p in T}
        for p in ('B', 'Ua', 'E'):
            g = lambda ix, p=p: float((T['stay'][ix] - T[p][ix]).mean() / (T['stay'][ix] - T['S_c'][ix]).mean() - 1)
            v = [g(ix) for ix in boot]
            b['test'][p + '_over_S_c'] = g(np.arange(len(rows))); b['test'][p + '_over_S_c_ci'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for p in ('S', 'S_c', 'Ua', 'E', 'B'):
            b['test'][p + '_worse'] = float(np.mean(T[p] > T['stay'] + 1e-9)); b['test'][p + '_worse_1pp'] = float(np.mean(T[p] >= T['stay'] + 0.01))
        b['frozen'] = dict(B=float(np.mean([q['frozen'] for q in rows])), stay=float(np.mean([eng[k]['D0'] for k in k_])))
        for j, key in enumerate(keys):
            X = {p: np.array([eng[k]['by_radius'][p][j] for k in k_]) for p in ('stay', 'S', 'Ua')}
            X['E'] = np.array([ep[k]['E_by_radius'][j] for k in k_]); X['S_c'] = np.array([ep[k]['S_c_by_radius'][j] for k in k_])
            X['B'] = np.array([q['by_radius'][j] for q in rows])
            e = {p: float(X[p].mean()) for p in X}
            for p in ('S', 'S_c', 'Ua', 'E', 'B'):
                e[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); e[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
            b['stress_' + key] = e
        s['lams'][f'{lam:g}'] = b
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lam', type=float, nargs='+', default=[0.25, 0.5]); ap.add_argument('--summary', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='only the first n passes of the sample (a timing check)')
    ap.add_argument('--every', type=int, default=EVERY, help='one pass in this many (5 by default, the passes of acup.expected_plan; 1 for every pass, which needs E on every pass)')
    ap.add_argument('--reverse', action='store_true', help='search the passes from the last one back, so a second machine writing its own file meets the first in the middle (each pass keeps its own seed)')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'blend_plan'; out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
        eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        PO = pools(eng)
        ep = {(q['match'], q['event_id']): q for q in read_done(R / 'robust' / 'expected_plan' / 'per_pass.jsonl').values()}
        for lam in a.lam:
            fout = out / f'per_pass_lam{lam:g}.jsonl'; done = set(read_done(fout))
            jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], i, lam, ep[(e['match'], e['event_id'])]['spots']['E'])
                    for i, e in zip(places(eng), eng) if i % a.every == 0 and (e['match'], e['event_id']) not in done]
            if a.reverse:
                jobs = jobs[::-1]
            if a.limit:
                jobs = jobs[:a.limit]
            print(f'lam {lam:g}, {len(jobs)} passes to search, {a.workers} processes', flush=True)
            t0 = time.time(); n = 0
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
                futs = [ex.submit(one, j) for j in jobs]
                for fu in as_completed(futs):
                    f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                    if n % 11 == 0 or n == len(jobs):
                        el = time.time() - t0
                        print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    s = summary(R, a.lam)
    print(json.dumps({k: {q: (w if not isinstance(w, dict) else {z: y for z, y in w.items() if z in ('B', 'Ua', 'E', 'S_c', 'B_worse', 'Ua_worse', 'E_worse')})
                          for q, w in v.items() if q in ('n_passes', 'start', 'test', 'stress_3.5', 'stress_0.875')} for k, v in s['lams'].items()}, indent=1))


if __name__ == '__main__':
    main()
