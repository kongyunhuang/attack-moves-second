"""
reach_uncertain.py, a defensive plan for when the attackers' reach is not known, and how every plan fares against each true reach
============================
The robust plan R of acup.engine assumes the attackers can reply within a 3.5 m disc (one second, 7 m/s^2). Here the
defence plans without knowing that radius. The search is the same as R (the same defenders, centres, 2 m grid and two
rounds of coordinate descent from the actual positions; the same receivers, centres and two rounds of the attack's best
reply), only the objective changes. It is taken over four assumed attacker radii, 0 (the attack stands still, the danger
D itself), 0.875, 1.75 and 3.5 m (each reply grid has the engine's shape, step = radius / 1.75, as in the reach-mismatch
check of acup.danger_models).
  Ua (mean)    minimise the mean over the four radii of the danger after the reply.
  Ub (regret)  minimise the largest, over the four radii, of (danger after the reply to the plan) minus (danger after the
               reply to staying put) at that radius, so that in the worst case the plan is as little worse than staying
               put as possible.
Every plan (staying put, the engine's S and R, Ua, Ub) is then judged against true attacker radii 0, 0.875, 1.75, 2.5,
3.5 and 5.25 m (2.5 and 5.25 are not among the planning radii). For radius 0 the attack does not move, so the value is D.
For the other radii the reply circles keep the engine's centres (the position one second before release plus the
velocity times one second), as in acup.danger_models.true_reply.
A check run keeps only the 3.5 m radius (no standing-still term) in the objective; the plan must then equal the engine's R
pass by pass, positions and value bit for bit.

Input  <results>/passes.jsonl, <results>/engine/engine_passes.jsonl (S and R), the package model
Output <out>/judged.jsonl (per pass the Ua and Ub positions and objectives, and every plan at every true radius), <out>/summary.json;
       with --check, <out>/check.json

Usage
  PYTHONPATH=src python -u -m acup.reach_uncertain --results results --out results/robust/reach_uncertainty --workers 6
  PYTHONPATH=src python -u -m acup.reach_uncertain --results results --out results/robust/reach_uncertainty_check --check --step 5 --workers 6
  (add --step 5 for one pass in five)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from .cachecheck import check_compiled
from .danger import danger, load_model, top_receivers
from .data import final_third, load_passes
from .engine import Config
from .fpmath import js_hypot
from .reach import centres, disc_grid
from .reply import best_response
from .scene import scene_from_record

EPS = 1e-12
PLAN_RADII = (0.875, 1.75, 3.5)      # with the standing-still term, the four planning radii 0, 0.875, 1.75 and 3.5 m
TRUE_RADII = (0.0, 0.875, 1.75, 2.5, 3.5, 5.25)
CFG = Config()


def grids(radii):
    """Reply grid offsets per radius, step radius / 1.75 (the engine's 2 m grid at 3.5 m), stacked into equal-length arrays plus counts."""
    gs = [disc_grid(r / 1.75, r) for r in radii]
    n = max(len(g[0]) for g in gs)
    GX = np.zeros((len(gs), n)); GY = np.zeros((len(gs), n)); GN = np.zeros(len(gs), dtype=np.int64)
    for k, (gx, gy) in enumerate(gs):
        GX[k, :len(gx)] = gx; GY[k, :len(gy)] = gy; GN[k] = len(gx)
    return GX, GY, GN


@njit(cache=True)
def multi_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, arounds, frozen, mode, stay, tmp):
    """The plan's objective over several attacker radii. mode 0, the mean of the dangers (D when frozen, then the reply at each
    radius of GX, GY); mode 1, the largest of (danger minus stay at the same level). stay holds the staying-put values in the same
    order (frozen first when frozen is true)."""
    acc = 0.0
    n = 0
    if frozen:
        v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
        if mode == 0:
            acc = v
        else:
            acc = v - stay[0]
        n = 1
    for k in range(GX.shape[0]):
        b = best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX[k, :GN[k]], GY[k, :GN[k]], arounds, tmp)
        if mode == 0:
            acc += b
        else:
            d = b - stay[n]
            if n == 0 or d > acc:
                acc = d
        n += 1
    if mode == 0:
        acc = acc / n
    return acc


@njit(cache=True)
def descend_multi(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V,
                  dfn, dcx, dcy, dgx, dgy, rounds, rec, rcx, rcy, GX, GY, GN, arounds, frozen, mode, stay, pos_out):
    """acup.reply.descend with the objective multi_obj; the same moving order, grid, rounds and strict-improvement rule."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    v = multi_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, arounds, frozen, mode, stay, tmp)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                val = multi_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, arounds, frozen, mode, stay, tmp)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            def_[k, 0] = px
            def_[k, 1] = py
    for q in range(nd):
        pos_out[q, 0] = def_[dfn[q], 0]
        pos_out[q, 1] = def_[dfn[q], 1]
    return v


def setup(r, M):
    """The engine's movers for one pass (acup.engine.solve_pass, default settings): scene, model arguments, defenders, receivers, centres."""
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    cand = [(k, js_hypot(de[k, 0] - sc.bx, de[k, 1] - sc.by)) for k in range(de.shape[0]) if not sc.def_gk[k] and int(sc.def_ids[k]) in sc.prev]
    cand = sorted([c for c in cand if c[1] <= CFG.max_def_dist], key=lambda c: c[1])[:CFG.n_def]
    top = set(int(k) for k in top_receivers(att, de, *args, CFG.n_att))
    rec = np.array([k for k in range(att.shape[0]) if k in top and int(sc.att_ids[k]) in sc.prev], dtype=np.int64)
    dfn = np.array([c[0] for c in cand], dtype=np.int64)
    if not len(dfn) or not len(rec):
        return None
    dcx, dcy = centres(sc.def_ids[dfn], de[dfn], sc.prev, CFG.T)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, CFG.T)
    return sc, args, dfn, rec, dcx, dcy, rcx, rcy


def value_at(att, de, args, rec, rcx, rcy, rad, tmp):
    """Danger once the attack replies within rad metres (rad 0, the attack stands still)."""
    if rad == 0:
        return danger(att, de, *args)
    gx, gy = disc_grid(rad / 1.75, rad)
    return best_response(att, de, *args, rec, rcx, rcy, gx, gy, CFG.att_rounds, tmp)


def plan_u(r, M, radii, frozen, mode):
    """The plan for unknown reach (Ua when mode 0, Ub when mode 1) for one pass. Returns (objective, {defender id: [x, y]}) or None."""
    s = setup(r, M)
    if s is None:
        return None
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = s
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    GX, GY, GN = grids(radii)
    tmp = np.empty((len(rec), 2))
    stay = np.array(([danger(att, de, *args)] if frozen else []) + [value_at(att, de, args, rec, rcx, rcy, rr, tmp) for rr in radii])
    dgx, dgy = disc_grid(CFG.def_step, CFG.rad)
    pos = np.empty((len(dfn), 2))
    v = descend_multi(att, de, *args, dfn, dcx, dcy, dgx, dgy, CFG.rounds, rec, rcx, rcy, GX, GY, GN, CFG.att_rounds, frozen, mode, stay, pos)
    de[dfn, :2] = act
    return float(v), {int(sc.def_ids[k]): [float(pos[q, 0]), float(pos[q, 1])] for q, k in enumerate(dfn)}


def judge(r, M, plans):
    """Every plan ({name: {defender id: [x, y]}}, staying put is the actual positions) at every true radius."""
    s = setup(r, M)
    if s is None:
        return None
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = s
    att, de = sc.att, sc.def_
    did = {int(i): k for k, i in enumerate(sc.def_ids)}
    act = de[:, :2].copy()
    tmp = np.empty((len(rec), 2))
    out = {}
    for name, pl in plans.items():
        for pid, xy in pl.items():
            de[did[pid], :2] = xy
        out[name] = [float(value_at(att, de, args, rec, rcx, rcy, rr, tmp)) for rr in TRUE_RADII]
        de[:, :2] = act
    return out


_M = None


def _init():
    global _M
    _M = load_model()


def _work(job):
    """One chunk of passes: plans Ua and Ub (or the check plan), then every plan judged at every true radius."""
    mode, items = job
    out = []
    for r, row in items:
        key = dict(match=r['match'], event_id=r['event_id'])
        if mode == 'check':
            p = plan_u(r, _M, (3.5,), False, 0)
            out.append(dict(key, R_check=p[1] if p else None, BR_check=p[0] if p else None))
            continue
        ua, ub = plan_u(r, _M, PLAN_RADII, True, 0), plan_u(r, _M, PLAN_RADII, True, 1)
        if ua is None or ub is None:
            continue
        plans = {'stay': {}, 'S': {d['id']: d['S'] for d in row['defs']}, 'R': {d['id']: d['R'] for d in row['defs']}, 'Ua': ua[1], 'Ub': ub[1]}
        out.append(dict(key, obj_Ua=ua[0], obj_Ub=ub[0], Ua=ua[1], Ub=ub[1], judged=judge(r, _M, plans)))
    return out


def summarize(rows, n_boot=2000, seed=7):
    """Per true radius, the mean danger of each plan, the share of passes where a plan is worse than staying put, and how much
    more each plan removes than S (ratio of the mean reductions against staying put, minus one), with a 95% interval from
    resampling matches."""
    names = ('stay', 'S', 'R', 'Ua', 'Ub')
    X = {n: np.array([q['judged'][n] for q in rows]) for n in names}          # passes x radii
    mt = np.array([q['match'] for q in rows]); ms = sorted(set(mt.tolist())); idx = [np.where(mt == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([idx[k] for k in rng.integers(0, len(ms), len(ms))]) for _ in range(n_boot)]
    out = dict(n_passes=len(rows), n_matches=len(ms), true_radii=list(TRUE_RADII), plan_radii=[0.0] + list(PLAN_RADII), radii={})
    for j, rad in enumerate(TRUE_RADII):
        st = X['stay'][:, j]
        e = dict(mean={n: float(X[n][:, j].mean()) for n in names},
                 worse_than_stay={n: float(np.mean(X[n][:, j] > st + 1e-9)) for n in names if n != 'stay'})
        gS = st - X['S'][:, j]
        for n in ('R', 'Ua', 'Ub'):
            g = st - X[n][:, j]
            ratio = lambda ii: float(g[ii].sum() / gS[ii].sum() - 1) if gS[ii].sum() != 0 else float('nan')
            b = np.array([ratio(ii) for ii in boot])
            e[f'{n}_over_S'] = ratio(np.arange(len(rows)))
            e[f'{n}_over_S_ci'] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
            d = X['S'][:, j] - X[n][:, j]                                     # mean danger the plan saves over S, in probability
            bd = np.array([d[ii].mean() for ii in boot])
            e[f'{n}_minus_S_pp'] = float(-d.mean() * 100)                     # negative means lower danger than S
            e[f'{n}_minus_S_pp_ci'] = [float(-np.percentile(bd, 97.5) * 100), float(-np.percentile(bd, 2.5) * 100)]
        out['radii'][f'{rad:g}'] = e
    j35 = TRUE_RADII.index(3.5)
    for n in ('Ua', 'Ub'):
        d = X[n][:, j35] - X['R'][:, j35]
        bd = np.array([d[ii].mean() for ii in boot])
        out[f'{n}_minus_R_at_3.5_pp'] = float(d.mean() * 100)
        out[f'{n}_minus_R_at_3.5_pp_ci'] = [float(np.percentile(bd, 2.5) * 100), float(np.percentile(bd, 97.5) * 100)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Defensive plans for an unknown attacker reach, judged against true reaches')
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='results/robust/reach_uncertainty')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--step', type=int, default=1, help='take one pass in every step passes')
    ap.add_argument('--check', action='store_true', help='plan with the 3.5 m radius only and compare with the engine R')
    a = ap.parse_args(argv)
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::a.step]
    items = [(passes[(q['match'], q['event_id'])], q) for q in rows]
    mode = 'check' if a.check else 'plan'
    jobs = [(mode, items[k:k + 8]) for k in range(0, len(items), 8)]
    _init(); check_compiled(_M, items[0][0])                    # stop if reply's compiled danger is stale (acup.cachecheck)
    _work((mode, items[:1]))                                     # compile in the main process first
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for k, part in enumerate(ex.map(_work, jobs), 1):
            res += part
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                el = time.time() - t0
                print(f'  {len(res)}/{len(items)} passes  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
    if a.check:
        eng = {(q['match'], q['event_id']): q for q in rows}
        n = same = 0; worst = 0.0
        for q in res:
            e = eng[(q['match'], q['event_id'])]
            if q['R_check'] is None:
                continue
            n += 1
            pos_ok = all(q['R_check'][d['id']] == d['R'] for d in e['defs'])
            same += pos_ok and q['BR_check'] == e['BR_R']
            worst = max(worst, abs(q['BR_check'] - e['BR_R']))
        rep = dict(n_passes=n, identical=same, largest_value_difference=worst, seconds=round(time.time() - t0, 1))
        (out / 'check.json').write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1), flush=True)
        return
    with open(out / 'judged.jsonl', 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    s = summarize(res)
    s['seconds'] = round(time.time() - t0, 1); s['step'] = a.step
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == '__main__':
    main()
