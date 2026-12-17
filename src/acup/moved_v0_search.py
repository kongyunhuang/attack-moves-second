"""
moved_v0_search.py, the static and robust (lam 0.5) plans searched again with every moved defender standing still
============================
The model keeps a moved defender's velocity at his new spot, as if he arrived running, and acup.moved_v0 only judges the stored
spots again with that velocity set to zero. Here the searches themselves use the rule: whenever a search puts a defender anywhere
but where he stood, his velocity is zero; back on his own spot he has his own velocity again. The static plan (the search of
acup.grid_converge.plan with the attack still), the plan made for real movement (E, acup.expected_plan) and the robust plan
(acup.blend_plan, lam 0.5) are searched with the rule, with the same grids, rounds, cap, starts and draws (E from staying put, the
new static plan and the stored Ua; the robust plan from staying put, the stored Ua and the new E). Staying put, the stored static
and robust spots and the new plans are then judged with the same rule, after the larger of the two replies at the six radii
(acup.api.stress_test), with the attack still and on the test draws of real movement. One pass in five (682 passes, the sample of
acup.moved_v0). With --rule off the searches are the stored ones, which a check compares field by field with the stored spots.
For each defender the speed at release and whether each plan moved him are kept, to count the runners a plan leaves where they are.

Input   <results>/passes.jsonl, <results>/engine/engine_passes.jsonl (S, Ua, the pools and places of the draws),
        <results>/robust/blend_plan/per_pass_lam0.5.jsonl (the stored robust spots)
Output  <out>/per_pass.jsonl and <out>/summary.json
Usage
  PYTHONPATH=src python -u -m acup.moved_v0_search --results results --out <dir> --workers 2
  PYTHONPATH=src python -u -m acup.moved_v0_search --results results --out <dir> --rule off --limit 6 --workers 3   (the check)
  PYTHONPATH=src python -m acup.moved_v0_search --results results --out <dir> --summary
  (scripts/reproduce.sh 6b runs it into results/robust/moved_v0_search, left out with SKIP_HEAVY=1; acup.evidence reads that
  folder for the keys moved_v0_search.*)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numba import njit

from .blend_plan import blend_obj
from .converged import PLAN_RADII, TRUE_RADII, level_arrays, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .evidence import _boot_idx, _ci
from .expected_plan import PLAN_SEED0, mean_draws
from .grid_converge import CAP, EPS
from .multistart import judge_all, read_done
from .reach import disc_grid
from .real_moves import SEED0, draw_positions, places, pools

LAM = 0.5
EVERY = 5
MOVED = 1e-9                 # a defender more than this from where he stood has moved (as acup.moved_v0)
SPEEDS = (2.0, 4.0)          # m/s, the speeds at release above which a defender is counted as running
JUDGED = ('stay', 'S', 'S_v0', 'E_v0', 'B', 'B_v0')
_M = None


def _init():
    global _M
    _M = load_model()


@njit(cache=True)
def _put(def_, k, x, y, ax, ay, vx, vy, rule):
    """Defender k at (x, y): his own velocity on his own spot, zero anywhere else when rule is on (his own velocity always when off)."""
    def_[k, 0] = x
    def_[k, 1] = y
    if rule and (x - ax) * (x - ax) + (y - ay) * (y - ay) > MOVED * MOVED:
        def_[k, 2] = 0.0
        def_[k, 3] = 0.0
    else:
        def_[k, 2] = vx
        def_[k, 3] = vy


@njit(cache=True)
def plan_static_v0(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap,
                   AX, AY, VX, VY, rule, pos_out, stat):
    """acup.grid_converge.plan with robust off and refine on (the static plan), every placement through _put."""
    nd = dfn.shape[0]
    v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                _put(def_, k, dcx[q] + dgx[g], dcy[q] + dgy[g], AX[q], AY[q], VX[q], VY[q], rule)
                val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            _put(def_, k, px, py, AX[q], AY[q], VX[q], VY[q], rule)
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
                _put(def_, k, x, y, AX[q], AY[q], VX[q], VY[q], rule)
                val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val < v - EPS:
                    v = val
                    px = x
                    py = y
                    moved = True
            _put(def_, k, px, py, AX[q], AY[q], VX[q], VY[q], rule)
    if moved:
        stat[1] = 1
    for q in range(nd):
        pos_out[q, 0] = def_[dfn[q], 0]
        pos_out[q, 1] = def_[dfn[q], 1]
    return v


@njit(cache=True)
def plan_expected_v0(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap, rec, P,
                     AX, AY, VX, VY, rule, pos_out, stat):
    """acup.expected_plan.plan_expected, every placement through _put."""
    nd = dfn.shape[0]
    v = mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                _put(def_, k, dcx[q] + dgx[g], dcy[q] + dgy[g], AX[q], AY[q], VX[q], VY[q], rule)
                val = mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            _put(def_, k, px, py, AX[q], AY[q], VX[q], VY[q], rule)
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
                _put(def_, k, x, y, AX[q], AY[q], VX[q], VY[q], rule)
                val = mean_draws(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, P)
                if val < v - EPS:
                    v = val
                    px = x
                    py = y
                    moved = True
            _put(def_, k, px, py, AX[q], AY[q], VX[q], VY[q], rule)
    if moved:
        stat[1] = 1
    for q in range(nd):
        pos_out[q, 0] = def_[dfn[q], 0]
        pos_out[q, 1] = def_[dfn[q], 1]
    return v


@njit(cache=True)
def plan_blend_v0(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap,
                  rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, AX, AY, VX, VY, rule, pos_out, stat):
    """acup.blend_plan.plan_blend, every placement through _put."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    v = blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                _put(def_, k, dcx[q] + dgx[g], dcy[q] + dgy[g], AX[q], AY[q], VX[q], VY[q], rule)
                val = blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            _put(def_, k, px, py, AX[q], AY[q], VX[q], VY[q], rule)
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
                _put(def_, k, x, y, AX[q], AY[q], VX[q], VY[q], rule)
                val = blend_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, lam, arounds, cap, tmp, stat)
                if val < v - EPS:
                    v = val
                    px = x
                    py = y
                    moved = True
            _put(def_, k, px, py, AX[q], AY[q], VX[q], VY[q], rule)
    if moved:
        stat[1] = 1
    for q in range(nd):
        pos_out[q, 0] = def_[dfn[q], 0]
        pos_out[q, 1] = def_[dfn[q], 1]
    return v


def one(arg):
    r, e, pool, i, bspots, rule = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    keep = de[dfn].copy()
    AX, AY, VX, VY = keep[:, 0].copy(), keep[:, 1].copy(), keep[:, 2].copy(), keep[:, 3].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    _, _, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    Pp = draw_positions(pool, sc.sgn, rcx, rcy, PLAN_SEED0 + i)
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)

    def place(pos):   # every mover at pos, through the same rule as the searches
        for q, k in enumerate(dfn):
            _put(de, k, pos[q, 0], pos[q, 1], AX[q], AY[q], VX[q], VY[q], rule)

    def restore():
        de[dfn] = keep
    spots = dict(stay=keep[:, :2].copy(), S=np.array([d['S'] for d in e['defs']]), Ua=np.array([d['Ua'] for d in e['defs']]), B=np.array(bspots))
    t0 = time.perf_counter()
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
    plan_static_v0(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, AX, AY, VX, VY, rule, pos, st)
    restore()
    spots['S_v0'] = pos.copy(); S_cap = int(st[1])
    t1 = time.perf_counter()
    tries, best = {}, None   # E, as acup.expected_plan, from staying put, the new static plan and the stored Ua
    for start in ('stay', 'S_v0', 'Ua'):
        place(spots[start])
        pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
        v = plan_expected_v0(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, Pp, AX, AY, VX, VY, rule, pos, st)
        restore()
        tries[start] = dict(obj=float(v), cap_hit=int(st[1]))
        if best is None or v < best[0] - 1e-12:
            best = (v, pos.copy(), start)
    spots['E_v0'] = best[1]
    t2 = time.perf_counter()
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)

    def obj(p):
        place(p)
        v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, CAP, tmp, st))
        restore()
        return v
    starts = dict(stay=spots['stay'], Ua=spots['Ua'], E=np.array(spots['E_v0'].round(4).tolist()))   # E as stored, to 1e-4 m (acup.blend_plan)
    start_obj = {k: obj(v) for k, v in starts.items()}
    s0 = min(start_obj, key=lambda k: start_obj[k])
    place(starts[s0])
    pos = np.empty((len(dfn), 2)); st2 = np.zeros(2, dtype=np.int64)
    vb = plan_blend_v0(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM,
                       cfg.att_rounds, AX, AY, VX, VY, rule, pos, st2)
    restore()
    spots['B_v0'] = pos.copy()
    t3 = time.perf_counter()
    out = dict(match=e['match'], event_id=e['event_id'], index=i, rule=bool(rule), S_cap=S_cap, E_tries=tries, E_from=best[2],
               B_start_obj=start_obj, B_start=s0, B_obj=float(vb), B_cap_hit=int(st2[1]), by_radius={}, frozen={}, test={},
               speed=[float(np.hypot(VX[q], VY[q])) for q in range(len(dfn))], moved={})
    for p in JUDGED:
        place(spots[p])
        out['by_radius'][p] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        out['frozen'][p] = float(danger(att, de, *args))
        out['test'][p] = float(mean_draws(att, de, *args, rec, Pt))
        restore()
        out['moved'][p] = [bool(x) for x in np.hypot(*(spots[p] - keep[:, :2]).T) > MOVED]
    out['spots'] = {p: spots[p].round(4).tolist() for p in ('S_v0', 'E_v0', 'B_v0')}
    out['sec'] = dict(S=round(t1 - t0, 1), E=round(t2 - t1, 1), B=round(t3 - t2, 1), judge=round(time.perf_counter() - t3, 1))
    return out


def summary(out_dir):
    """Shares of passes worse than staying put (by more than 1e-9) at 0.875 and 3.5 m and on the test draws, the means, how much
    more danger the robust plan removes than the static plan (match bootstrap, seed 7), and the runners each plan leaves unmoved."""
    rows = list(read_done(out_dir / 'per_pass.jsonl').values())
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match, seed=7)
    s = dict(n_passes=len(rows), rule=rows[0]['rule'], B_start={k: sum(q['B_start'] == k for q in rows) for k in ('stay', 'Ua', 'E')},
             E_from={k: sum(q['E_from'] == k for q in rows) for k in ('stay', 'S_v0', 'Ua')}, B_cap_hit=int(sum(q['B_cap_hit'] for q in rows)))
    reads = [('frozen', lambda q, p: q['frozen'][p])] + [(f'r{rd:g}', lambda q, p, j=j: q['by_radius'][p][j]) for j, rd in enumerate(TRUE_RADII) if rd]
    reads.append(('test', lambda q, p: q['test'][p]))
    for name, get in reads:
        X = {p: np.array([get(q, p) for q in rows]) for p in JUDGED}
        e = {p: float(X[p].mean()) for p in JUDGED}
        for p in JUDGED[1:]:
            e[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
        for b, a in (('B', 'S'), ('B_v0', 'S_v0')):
            f = lambda ix, X=X, b=b, a=a: float((X['stay'][ix] - X[b][ix]).mean() / (X['stay'][ix] - X[a][ix]).mean() - 1)
            e[f'{b}_over_{a}'] = f(np.arange(len(rows))); e[f'{b}_over_{a}_ci'] = _ci(boot, f)
        s[name] = e
    sp = np.concatenate([q['speed'] for q in rows])
    mv = {p: np.concatenate([q['moved'][p] for q in rows]) for p in JUDGED[1:]}
    s['defenders'] = dict(n=int(len(sp)), speed_median=float(np.median(sp)), speed_p90=float(np.percentile(sp, 90)))
    for t in SPEEDS:
        run = sp >= t
        s['defenders'][f'speed_ge_{t:g}'] = dict(n=int(run.sum()), **{f'{p}_unmoved': float(np.mean(~mv[p][run])) for p in mv},
                                                 **{f'{p}_unmoved_slower': float(np.mean(~mv[p][~run])) for p in mv})
    (out_dir / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser(description='the static and robust plans searched with moved defenders standing still')
    ap.add_argument('--results', default='results'); ap.add_argument('--out', required=True)
    ap.add_argument('--rule', choices=('on', 'off'), default='on', help='off searches as the stored plans do (the check)')
    ap.add_argument('--every', type=int, default=EVERY); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        PO = pools(eng)
        B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{LAM:g}.jsonl')
        fout = out / 'per_pass.jsonl'; done = set(read_done(fout))
        jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], i, B[(e['match'], e['event_id'])]['spots'], a.rule == 'on')
                for i, e in zip(places(eng), eng) if i % a.every == 0 and (e['match'], e['event_id']) not in done]
        if a.limit:
            jobs = jobs[:a.limit]
        print(f'{len(eng[::a.every])} passes (one in {a.every}), {len(done)} already written, {len(jobs)} to run; rule {a.rule}; {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, j) for j in jobs]
            for fu in as_completed(futs):
                q = fu.result()
                f.write(json.dumps(q) + '\n'); f.flush(); n += 1
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left  (last pass {q["sec"]})', flush=True)
    s = summary(out)
    print(json.dumps({k: ({z: y for z, y in v.items() if z.endswith('_worse') or '_over_' in z} if k in ('r0.875', 'r3.5', 'test') else v)
                      for k, v in s.items() if k in ('n_passes', 'rule', 'B_start', 'r0.875', 'r3.5', 'test', 'defenders')}, indent=1))


if __name__ == '__main__':
    main()
