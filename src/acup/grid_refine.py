"""
grid_refine.py, how much the defensive plans lose by being picked on a grid, for one defender on the page and for six in the main run
============================
The engine picks every defender's point on a grid inside the reach circle (radius 3.5 m around the position one second
before release plus the velocity times one second). A visitor on the page can drag a defender anywhere in the circle, so
a grid point can be beaten. Two checks.
  single  every single-defender case of the page (each moved defender of each pass in results/web_engine, run in pure
          fpmath mode like the page). S is the page's static point (acup.engine.solve_single, 1 m grid, one round, the
          attack standing still). The same circle is searched on a 0.1 m lattice for the lowest danger D, then on a 0.01 m
          and a 0.001 m lattice around the best point (always inside the circle). The visitor can also leave the
          defender where he stands, which may lie outside the circle (S then stays there when no grid point beats it),
          so the best reachable value is the lower of the fine point and the actual spot. Reports how often it is lower
          than S by 0.1 percentage points or more and the largest gap, split by whether the fine point puts one more
          attacker offside (D jumps there, a narrow band a 1 m grid can step over).
  six     every pass of the main run (results/engine, default settings). Starting from the engine's S and R, each
          defender in turn tries its point plus every offset of a 0.25 m lattice within 1 m (half the 2 m grid step) in x
          and y, kept inside its circle, and moves only on a strict improvement (by more than 1e-12), round after round
          until nobody moves (at most 10 rounds). S is refined on D with the attack standing still, R on D after the
          attack's best reply, and the attack's reply keeps the engine's 2 m grid. Reports how the share removed by R
          beyond S (37% in the main run) and the share of passes where S backfires (8.3%) change.
  reply   for every pass, staying put, the engine's S and R and the refined S and R (from six) judged with the attack's
          best reply on a 2, 1 and 0.5 m grid. Plans searched against the 2 m reply grid could sit where that grid leaves
          the attack no good point; a finer reply shows whether the gain holds.

Input  results/passes.jsonl, results/web_engine/engine_passes.jsonl (single) or results/engine/engine_passes.jsonl (six),
       the package model
Output <out>/single_cases.jsonl and single_summary.json, <out>/six_passes.jsonl and six_summary.json, <out>/reply_passes.jsonl and reply_summary.json

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.grid_refine single --results results --out results/robust/grid_refine --workers 8
  PYTHONPATH=src python -u -m acup.grid_refine six --results results --out results/robust/grid_refine --workers 8
  PYTHONPATH=src python -u -m acup.grid_refine reply --results results --out results/robust/grid_refine --workers 8   (after six)
  (add --step 5 for one pass in five; add --post to reread the per-case file and only rewrite the summary)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from .cachecheck import check_compiled
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config, solve_single
from .pitch_control import offside_mask
from .reach import centres, disc_grid
from .reach_uncertain import setup
from .reply import best_response
from .scene import scene_from_record

EPS = 1e-12
TOL = 1e-9
CFG = Config()
RAD = CFG.rad


def lattice(step, half):
    """Offsets of a square lattice with step step from -half to +half in x and y, without the origin."""
    n = int(round(half / step))
    pts = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1) if i or j]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


@njit(cache=True)
def fine_single(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, me, cx, cy, rad, gx, gy, l1x, l1y, l2x, l2y):
    """Lowest D for defender me anywhere in its circle (frozen attack): the offsets gx, gy from the centre, then the local
    lattices l1 and l2 around the best point, every candidate inside the circle. def_ is restored. Returns (value, x, y)."""
    sx = def_[me, 0]
    sy = def_[me, 1]
    best = 1e9
    px = cx
    py = cy
    for g in range(gx.shape[0]):
        def_[me, 0] = cx + gx[g]
        def_[me, 1] = cy + gy[g]
        v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
        if v < best:
            best = v
            px = def_[me, 0]
            py = def_[me, 1]
    for lev in range(2):
        lx = l1x if lev == 0 else l2x
        ly = l1y if lev == 0 else l2y
        x0 = px
        y0 = py
        for g in range(lx.shape[0]):
            x = x0 + lx[g]
            y = y0 + ly[g]
            if (x - cx) * (x - cx) + (y - cy) * (y - cy) > rad * rad + 1e-9:
                continue
            def_[me, 0] = x
            def_[me, 1] = y
            v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
            if v < best:
                best = v
                px = x
                py = y
    def_[me, 0] = sx
    def_[me, 1] = sy
    return best, px, py


@njit(cache=True)
def refine(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V,
           dfn, dcx, dcy, rad, ox, oy, max_rounds, robust, rec, rcx, rcy, agx, agy, arounds):
    """Local coordinate descent from the current positions of the defenders dfn. Each in turn tries its point plus every
    offset (ox, oy) inside its circle and moves only on a strict improvement, until a round moves nobody (at most
    max_rounds). The objective is D (robust false) or D after the attack's best reply (robust true). def_ keeps the
    result. Returns (objective, rounds run)."""
    tmp = np.empty((rec.shape[0], 2))
    if robust:
        v = best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, tmp)
    else:
        v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    nr = 0
    for _ in range(max_rounds):
        nr += 1
        moved = False
        for q in range(dfn.shape[0]):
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
                if robust:
                    val = best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, tmp)
                else:
                    val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val < v - EPS:
                    v = val
                    px = x
                    py = y
                    moved = True
            def_[k, 0] = px
            def_[k, 1] = py
        if not moved:
            break
    return v, nr


_M = None
FGX, FGY = disc_grid(0.1, RAD)
L1X, L1Y = lattice(0.01, 0.1)
L2X, L2Y = lattice(0.001, 0.01)
OX, OY = lattice(0.25, 1.0)


def _init():
    global _M
    _M = load_model()


def single_case(r, M, pid):
    """The page's S for one defender and the lowest D anywhere in its circle."""
    s = solve_single(r, M, pid)
    sc = scene_from_record(r)
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    me = int(np.where(sc.def_ids == pid)[0][0])
    cx, cy = s['center']
    F, fx, fy = fine_single(sc.att, sc.def_, *args, me, cx, cy, RAD, FGX, FGY, L1X, L1Y, L2X, L2Y)
    return dict(match=r['match'], event_id=r['event_id'], defender=int(pid), D0=s['D0'], S=s['S'][0], S_xy=s['S'][1:], fine=F,
                fine_xy=[fx, fy], gap_pp=(s['S'][0] - F) * 100, moved_m=float(np.hypot(fx - s['S'][1], fy - s['S'][2])))


def six_pass(r, M, row):
    """The engine's S and R of one pass, each refined locally, with D and D after the reply for every set-up."""
    st = setup(r, M)
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = st
    att, de = sc.att, sc.def_
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in row['defs']]
    agx, agy = disc_grid(CFG.att_step, CFG.rad)
    att_args = (rec, rcx, rcy, agx, agy, CFG.att_rounds)
    tmp = np.empty((len(rec), 2))
    act = de[dfn, :2].copy()
    out = dict(match=r['match'], event_id=r['event_id'], BR0=row['BR0'], D_S=row['D_S'], BR_S=row['BR_S'], BR_R=row['BR_R'])
    for key, robust in (('S', False), ('R', True)):
        de[dfn, :2] = np.array([d[key] for d in row['defs']])
        D, BR = danger(att, de, *args), best_response(att, de, *args, *att_args, tmp)
        assert BR == row['BR_' + key] and (robust or D == row['D_S'])
        v, nr = refine(att, de, *args, dfn, dcx, dcy, RAD, OX, OY, 10, robust, *att_args)
        out[key + 'f_xy'] = de[dfn, :2].tolist()
        out['D_' + key + 'f'] = danger(att, de, *args)
        out['BR_' + key + 'f'] = best_response(att, de, *args, *att_args, tmp)
        out['rounds_' + key] = int(nr)
        out['moved_' + key + '_m'] = float(np.hypot(*(de[dfn, :2] - np.array([d[key] for d in row['defs']])).T).max())
        de[dfn, :2] = act
    return out


REPLY_STEPS = (2.0, 1.0, 0.5)


def reply_pass(r, M, row, q):
    """Danger after the attack's best reply on a 2, 1 and 0.5 m grid (inside the same circles, same receivers, same two
    rounds) for staying put, the engine's S and R, and the refined S and R. A plan tuned against the 2 m reply grid could
    sit where the grid gives the attack no good point, so a finer reply grid shows whether the gain is real."""
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = setup(r, M)
    att, de = sc.att, sc.def_
    tmp = np.empty((len(rec), 2))
    act = de[dfn, :2].copy()
    plans = dict(stay=act, S=np.array([d['S'] for d in row['defs']]), R=np.array([d['R'] for d in row['defs']]),
                 Sf=np.array(q['Sf_xy']), Rf=np.array(q['Rf_xy']))
    grids = [disc_grid(st, CFG.rad) for st in REPLY_STEPS]
    out = dict(match=r['match'], event_id=r['event_id'])
    for name, pos in plans.items():
        de[dfn, :2] = pos
        out[name] = [best_response(att, de, *args, rec, rcx, rcy, gx, gy, CFG.att_rounds, tmp) for gx, gy in grids]
    de[dfn, :2] = act
    assert out['stay'][0] == row['BR0'] and out['S'][0] == row['BR_S'] and out['R'][0] == row['BR_R']
    assert out['Sf'][0] == q['BR_Sf'] and out['Rf'][0] == q['BR_Rf']
    return out


def summarize_reply(rows):
    out = dict(n_passes=len(rows), reply_steps_m=list(REPLY_STEPS), steps={})
    X = {n: np.array([q[n] for q in rows]) for n in ('stay', 'S', 'R', 'Sf', 'Rf')}
    for j, st in enumerate(REPLY_STEPS):
        e = dict(mean={n: float(v[:, j].mean()) for n, v in X.items()})
        for name, s, rr in (('grid', 'S', 'R'), ('refined', 'Sf', 'Rf')):
            f = lambda ix, s=s, rr=rr: float((X['stay'][ix, j] - X[rr][ix, j]).mean() / (X['stay'][ix, j] - X[s][ix, j]).mean() - 1)
            e['robust_over_static_' + name] = f(np.arange(len(rows)))
            e['robust_over_static_' + name + '_ci'] = _boot(rows, f)
        for n in ('S', 'Sf', 'R', 'Rf'):
            e['worse_than_stay_' + n] = float(np.mean(X[n][:, j] - X['stay'][:, j] > TOL))
        out['steps'][str(st)] = e
    return out


def _work(job):
    kind, items = job
    if kind == 'single':
        return [single_case(r, _M, pid) for r, ids in items for pid in ids]
    if kind == 'reply':
        return [reply_pass(r, _M, row, q) for r, row, q in items]
    return [six_pass(r, _M, row) for r, row in items]


def _boot(rows, stat, n_boot=2000, seed=7):
    mt = np.array([q['match'] for q in rows]); ms = sorted(set(mt.tolist())); idx = [np.where(mt == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    v = [stat(np.concatenate([idx[k] for k in rng.integers(0, len(ms), len(ms))])) for _ in range(n_boot)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def n_offside(att, de, sc):
    """Attackers other than the passer standing offside."""
    m = np.empty(att.shape[0], dtype=np.bool_)
    offside_mask(att, de, sc.def_gk, sc.bx, sc.by, m)
    return int(sum(m[k] for k in range(att.shape[0]) if k != sc.passer))


def post_single(rows, passes, M):
    """Adds to each case the best point a visitor can reach (the fine point, or the actual spot when that is lower; the
    actual spot can lie outside the circle, and S stays there when no grid point beats it), whether the actual spot is
    outside the circle, and how many attackers stand offside at S and at the fine point."""
    for q in rows:
        sc = scene_from_record(passes[(q['match'], q['event_id'])])
        me = int(np.where(sc.def_ids == q['defender'])[0][0])
        cx, cy = solve_single_centre(sc, me)
        de = sc.def_.copy()
        q['actual_outside'] = bool(np.hypot(de[me, 0] - cx, de[me, 1] - cy) > RAD + 1e-9)
        q['best'] = min(q['fine'], q['D0'])
        q['gap_best_pp'] = (q['S'] - q['best']) * 100
        de[me, :2] = q['S_xy']; q['offside_S'] = n_offside(sc.att, de, sc)
        de[me, :2] = q['fine_xy']; q['offside_fine'] = n_offside(sc.att, de, sc)
    return rows


def solve_single_centre(sc, me):
    """Centre of the reach circle of defender me, as in acup.engine.solve_single."""
    cx, cy = centres(sc.def_ids[[me]], sc.def_[[me]], sc.prev, CFG.T)
    return float(cx[0]), float(cy[0])


def summarize_single(rows):
    g = np.array([q['gap_best_pp'] for q in rows])
    trap = np.array([q['offside_fine'] > q['offside_S'] for q in rows])
    k = int(np.argmax(g))

    def part(gg):
        return dict(n=int(len(gg)), share_lower_by_0_1pp=float(np.mean(gg >= 0.1)), n_lower_by_0_1pp=int(np.sum(gg >= 0.1)),
                    share_lower_by_0_5pp=float(np.mean(gg >= 0.5)), share_lower_by_1pp=float(np.mean(gg >= 1.0)),
                    mean_pp=float(gg.mean()), median_pp=float(np.median(gg)), p90_pp=float(np.percentile(gg, 90)),
                    p99_pp=float(np.percentile(gg, 99)), max_pp=float(gg.max()))
    return dict(n_cases=len(rows), grid_step_m=1.0, fine_lattice_m=[0.1, 0.01, 0.001],
                note='gap = S minus the lowest D a visitor can reach (inside the circle, or the actual spot), in percentage points',
                all=part(g), fine_point_adds_offside=part(g[trap]), no_new_offside=part(g[~trap]),
                n_actual_outside=int(sum(q['actual_outside'] for q in rows)), min_gap_pp=float(g.min()),
                max_case={x: rows[k][x] for x in ('match', 'event_id', 'defender', 'S', 'fine', 'moved_m', 'offside_S', 'offside_fine')})


def post_six(rows, passes, M, eng):
    """Adds the mean shift of the defenders' points under the refinement and the offside count at each set-up."""
    for q in rows:
        row = eng[(q['match'], q['event_id'])]
        sc = scene_from_record(passes[(q['match'], q['event_id'])])
        dfn = [int(np.where(sc.def_ids == d['id'])[0][0]) for d in row['defs']]
        for key in ('S', 'R'):
            a = np.array([d[key] for d in row['defs']]); b = np.array(q[key + 'f_xy'])
            q['shift_' + key + '_m'] = np.hypot(*(b - a).T).tolist()
            de = sc.def_.copy(); de[dfn, :2] = a; q['offside_' + key] = n_offside(sc.att, de, sc)
            de[dfn, :2] = b; q['offside_' + key + 'f'] = n_offside(sc.att, de, sc)
    return rows


def summarize_six(rows):
    A = {k: np.array([q[k] for q in rows]) for k in ('BR0', 'D_S', 'BR_S', 'BR_R', 'D_Sf', 'BR_Sf', 'BR_Rf')}

    def ros(s_key, r_key):
        return lambda ix: float((A['BR0'][ix] - A[r_key][ix]).mean() / (A['BR0'][ix] - A[s_key][ix]).mean() - 1)
    allx = np.arange(len(rows))
    out = dict(n_passes=len(rows), refine_lattice_m=0.25, refine_window_m=1.0,
               mean={k: float(v.mean()) for k, v in A.items()},
               rounds_S=np.bincount([q['rounds_S'] for q in rows]).tolist(), rounds_R=np.bincount([q['rounds_R'] for q in rows]).tolist(),
               share_S_moved=float(np.mean([q['moved_S_m'] > 0 for q in rows])), share_R_moved=float(np.mean([q['moved_R_m'] > 0 for q in rows])))
    for name, s_key, r_key in (('grid', 'BR_S', 'BR_R'), ('refined', 'BR_Sf', 'BR_Rf'), ('refined_S_only', 'BR_Sf', 'BR_R'), ('refined_R_only', 'BR_S', 'BR_Rf')):
        f = ros(s_key, r_key)
        out['robust_over_static_' + name] = f(allx)
        out['robust_over_static_' + name + '_ci'] = _boot(rows, f)
    for name, s_key in (('grid', 'BR_S'), ('refined', 'BR_Sf')):
        bf = A[s_key] - A['BR0']
        out['backfire_' + name] = float(np.mean(bf > TOL)); out['n_backfire_' + name] = int(np.sum(bf > TOL))
        out['backfire_1pp_' + name] = float(np.mean(bf >= 0.01))
        out['backfire_' + name + '_ci'] = _boot(rows, lambda ix: float(np.mean(bf[ix] > TOL)))
    for name, r_key in (('grid', 'BR_R'), ('refined', 'BR_Rf')):
        out['robust_backfire_' + name] = float(np.mean(A[r_key] - A['BR0'] > TOL))
    out['refined_S_lower_D_pp_mean'] = float((A['D_S'] - A['D_Sf']).mean() * 100)
    out['refined_S_reply_change_pp_mean'] = float((A['BR_Sf'] - A['BR_S']).mean() * 100)
    out['refined_R_lower_BR_pp_mean'] = float((A['BR_R'] - A['BR_Rf']).mean() * 100)
    for key in ('S', 'R'):
        sh = np.concatenate([q['shift_' + key + '_m'] for q in rows])
        out['shift_' + key] = dict(mean_m=float(sh.mean()), median_m=float(np.median(sh)), max_m=float(sh.max()),
                                   share_defenders_moved=float(np.mean(sh > 1e-9)), n_defenders=int(len(sh)))
        more = np.array([q['offside_' + key + 'f'] > q['offside_' + key] for q in rows])
        out['passes_refined_' + key + '_adds_offside'] = int(more.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('single', 'six', 'reply'))
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/robust/grid_refine')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--post', action='store_true', help='skip the search, reread the per-case file and rewrite the summary')
    a = ap.parse_args()
    mode = os.environ.get('ACUP_FPMATH', 'v8')
    if (a.kind == 'single') != (mode == 'pure'):
        raise SystemExit('single runs in ACUP_FPMATH=pure (the page), six in the default mode (the main run)')
    R, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    src = R / ('web_engine' if a.kind == 'single' else 'engine') / 'engine_passes.jsonl'
    rows = [json.loads(l) for l in open(src)][::a.step]
    if a.kind == 'single':
        items = [(passes[(q['match'], q['event_id'])], [d['id'] for d in q['defs']]) for q in rows]
    elif a.kind == 'reply':
        six = {(q['match'], q['event_id']): q for q in map(json.loads, open(out / 'six_passes.jsonl'))}
        items = [(passes[(q['match'], q['event_id'])], q, six[(q['match'], q['event_id'])]) for q in rows]
    else:
        items = [(passes[(q['match'], q['event_id'])], q) for q in rows]
    path = out / f'{a.kind}_{"cases" if a.kind == "single" else "passes"}.jsonl'
    _init()
    t0 = time.time()
    if a.post:
        res = [json.loads(l) for l in open(path)]
        seconds = json.loads((out / f'{a.kind}_summary.json').read_text()).get('seconds')
    else:
        check_compiled(_M, items[0][0]); _work((a.kind, items[:1]))   # stop if reply's compiled danger is stale (acup.cachecheck)
        jobs = [(a.kind, items[k:k + 16]) for k in range(0, len(items), 16)]
        res = []
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            for k, part in enumerate(ex.map(_work, jobs), 1):
                res += part
                if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                    el = time.time() - t0
                    print(f'  {k * 16 if k < len(jobs) else len(items)}/{len(items)} passes  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
        seconds = round(time.time() - t0, 1)
    if a.kind == 'single':
        res = post_single(res, passes, _M)
    elif a.kind == 'six':
        res = post_six(res, passes, _M, {(q['match'], q['event_id']): q for q in rows})
    with open(path, 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    s = dict(single=summarize_single, six=summarize_six, reply=summarize_reply)[a.kind](res)
    s.update(seconds=seconds, step=a.step, fpmath=mode)
    (out / f'{a.kind}_summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
