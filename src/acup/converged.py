"""
converged.py, the what-if engine at the converged search resolution, and the unknown-reach plan Ua at the same resolution
============================
The resolution chosen with acup.grid_converge (cell d2r x a05r). The defence searches its reach circle on the engine's grid
(2 m, two rounds of coordinate descent), then refines locally (each defender in turn tries every offset of a 0.25 m
lattice within 1 m, inside its circle, strict improvement, until a round moves nobody, at most 30 rounds). The attack's
best reply searches a 0.5 m grid (two rounds of coordinate ascent), then refines the same way around the landing points.
The robust plan R is solved against this reply and every plan is judged with it. Everything else follows acup.engine
(defenders, receivers, centres, rounds, the options of Config). For another reach radius every step scales with the
radius (defence grid rad / 1.75, attack grid rad / 7, refinement lattice rad / 14 within rad / 3.5), so the 3.5 m
default gives the steps above.
  engine  one row per attacking-third pass with the fields of acup.engine.solve_pass (D0, BR0, D_S, BR_S, BR_R, D_R,
          positions of every defender and receiver), plus the rounds-cap counts, and the summary of acup.summarize.
  ua      the plan Ua (minimise the mean, over the attack standing still and replies within 0.875, 1.75 and 3.5 m, of
          the danger after the reply; same search as R), and staying put, S, R and Ua judged against true attacker
          radii 0, 0.875, 1.75, 2.5, 3.5 and 5.25 m at the same resolution (S and R are read from an engine run).
          With --weights the plain mean becomes a weighted mean (for example weights from the receivers' real deviation
          from their centre one second before release, nearest of the four assumed radii).
  judge   a finer judge for a finished run, without solving again. The plans an optimiser finds sit where its own reply
          misses a point, so judged by that reply they look better than they are. Staying put, S and R (and Ua) at their
          stored positions are judged with the best reply on a grid of step rad / 28 (two rounds, no refinement); the
          solver's own reply is recomputed first and must give back the stored values bit for bit.
          The summary reports three judges, own, fine, and max (the larger of the two for each set-up, the tighter lower
          bound on the attack's best reply, used for the figures).

Input  results/passes.jsonl, results/engine/engine_passes.jsonl (the pass list; --step k keeps every k-th of its rows),
       optionally results/prev_states.jsonl and the leave-one-match-out parameters results/fit/lomo
Output <out>/engine_passes.jsonl, run_info.json, summary.json (engine); <out>/judged.jsonl, summary.json (ua);
       <dir>/judged_fine_div<div>.jsonl and summary_fine_div<div>.json (judge)

Usage
  PYTHONPATH=src python -u -m acup.converged engine --out results/converged/engine --workers 8
  PYTHONPATH=src python -u -m acup.converged engine --out results/converged/lomo --params-root results/fit/lomo --workers 8
  PYTHONPATH=src python -u -m acup.converged engine --out results/converged/robust/T0.5_a7 --reach 0.5,7 --step 5 --workers 8
  PYTHONPATH=src python -u -m acup.converged ua --engine results/converged/engine --out results/converged/reach_uncertainty --step 5 --workers 8
  PYTHONPATH=src python -u -m acup.converged ua --engine results/converged/engine --out results/converged/reach_uncertainty_wdata --step 5 --weights 0.227,0.530,0.223,0.020
  PYTHONPATH=src python -u -m acup.converged engine --out results/converged/robust/T1_a9_abs --reach 1,9 --abs-steps --step 10 --workers 8
  PYTHONPATH=src python -u -m acup.converged judge --dir results/converged/engine --workers 8   (--div 56 for a still finer judge)
  PYTHONPATH=src python -u -m acup.converged judge --dir results/converged/reach_uncertainty --engine results/converged/engine
  (--limit n for a few passes, --resume to keep the rows already written; --abs-steps keeps the 3.5 m attack grid and lattice
  at another radius, used where the scaled steps failed the check of acup.converged_check)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numba import njit

from .cachecheck import check_compiled
from .danger import danger, load_model, top_receivers
from .data import final_third, load_passes
from .engine import Config
from .fpmath import js_hypot
from .grid_converge import CAP, EPS, lattice, plan, reply
from .reach import centres, disc_grid
from .robust import _reach
from .scene import scene_from_record

PLAN_RADII = (0.875, 1.75, 3.5)
TRUE_RADII = (0.0, 0.875, 1.75, 2.5, 3.5, 5.25)
TOL = 1e-9


def _f(a):
    return [float(v) for v in a]


def steps(rad, abs_steps=False):
    """Attack grid and refinement lattice for a reach radius (the converged resolution scaled by rad / 3.5; with abs_steps the
    3.5 m steps unscaled, attack grid 0.5 m and lattice 0.25 m within 1 m, whatever the radius)."""
    if abs_steps:
        agx, agy = disc_grid(0.5, rad)
        ox, oy = lattice(0.25, 1.0)
        return agx, agy, ox, oy
    k = rad / 3.5
    agx, agy = disc_grid(rad / 7.0, rad)
    ox, oy = lattice(0.25 * k, 1.0 * k)
    return agx, agy, ox, oy


def movers(r, M, cfg):
    """The engine's movers for one pass, chosen as in acup.engine.solve_pass."""
    sc = scene_from_record(r)
    if cfg.prev_lag != 10:
        sc.prev = {p[0]: (p[1], p[2], p[3], p[4]) for p in r['prev_states'][str(cfg.prev_lag)]}
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    cand = [(k, js_hypot(de[k, 0] - sc.bx, de[k, 1] - sc.by)) for k in range(de.shape[0])
            if not sc.def_gk[k] and int(sc.def_ids[k]) in sc.prev and (sc.def_det[k] or not cfg.movers_detected)]
    cand = sorted([c for c in cand if c[1] <= cfg.max_def_dist], key=lambda c: c[1])[:cfg.n_def]
    top = set(int(k) for k in top_receivers(att, de, *args, cfg.n_att))
    rec = np.array([k for k in range(att.shape[0]) if k in top and int(sc.att_ids[k]) in sc.prev
                    and (sc.att_det[k] or not cfg.movers_detected)], dtype=np.int64)
    dfn = np.array([c[0] for c in cand], dtype=np.int64)
    if not len(dfn) or not len(rec):
        return None
    dcx, dcy = centres(sc.def_ids[dfn], de[dfn], sc.prev, cfg.T)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, cfg.T)
    return sc, args, dfn, rec, dcx, dcy, rcx, rcy


def solve_pass(r, M, cfg, abs_steps=False):
    """acup.engine.solve_pass at the converged resolution. Returns None when there is no defender or receiver to move."""
    m = movers(r, M, cfg)
    if m is None:
        return None
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = m
    att, de = sc.att, sc.def_
    rad = cfg.rad
    dgx, dgy = disc_grid(cfg.def_step, rad)
    agx, agy, ox, oy = steps(rad, abs_steps)
    act = de[dfn, :2].copy()
    br = {k: np.empty((len(rec), 2)) for k in ('0', 'S', 'R')}
    posS = np.empty((len(dfn), 2)); posR = np.empty((len(dfn), 2))
    st = np.zeros(2, dtype=np.int64); stS = np.zeros(2, dtype=np.int64); stR = np.zeros(2, dtype=np.int64)
    ar = cfg.att_rounds

    def rep(key):
        return reply(att, de, *args, rec, rcx, rcy, agx, agy, ar, True, ox, oy, rad, CAP, br[key], st)
    D0 = danger(att, de, *args)
    BR0 = rep('0')
    D_S = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, rad, CAP, rec, rcx, rcy, agx, agy, ar, True, posS, stS)
    BR_S = rep('S')
    de[dfn, :2] = act
    BR_R = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, True, True, ox, oy, rad, CAP, rec, rcx, rcy, agx, agy, ar, True, posR, stR)
    D_R = danger(att, de, *args)
    assert rep('R') == BR_R
    de[dfn, :2] = act
    extra = {}
    if cfg.robust_best_of:
        extra['R_is_S'] = bool(BR_S < BR_R)
        if BR_S < BR_R:
            BR_R, D_R = BR_S, D_S
            posR[:] = posS
            br['R'][:] = br['S']
    return dict(match=r['match'], event_id=r['event_id'], frame=r['frame'], period=r['period'], sgn=r['sgn'],
                lead_to_shot=r['lead_to_shot'], y=r['y'],
                D0=D0, BR0=BR0, D_S=D_S, BR_S=BR_S, BR_R=BR_R, D_R=D_R, n_def=len(dfn), n_att=len(rec),
                S_cap=int(stS[1]), R_cap=int(stR[1]), reply_cap=int(st[0] + stS[0] + stR[0]),
                defs=[dict(id=int(sc.def_ids[k]), det=bool(sc.def_det[k]), c=[float(dcx[q]), float(dcy[q])], act=_f(act[q]),
                           S=_f(posS[q]), R=_f(posR[q])) for q, k in enumerate(dfn)],
                recs=[dict(id=int(sc.att_ids[k]), det=bool(sc.att_det[k]), c=[float(rcx[q]), float(rcy[q])], act=_f(att[k, :2]),
                           BR0=_f(br['0'][q]), BR_S=_f(br['S'][q]), BR_R=_f(br['R'][q])) for q, k in enumerate(rec)], **extra)


# ---------- the unknown-reach plan Ua ----------
def level_arrays(radii):
    """Per assumed radius, the attack grid (padded), its length, the refinement lattice and the radius."""
    g = [steps(rd) for rd in radii]
    n = max(len(x[0]) for x in g)
    GX = np.zeros((len(g), n)); GY = np.zeros((len(g), n)); GN = np.zeros(len(g), dtype=np.int64)
    LX = np.stack([x[2] for x in g]); LY = np.stack([x[3] for x in g])
    for i, x in enumerate(g):
        GX[i, :len(x[0])] = x[0]; GY[i, :len(x[1])] = x[1]; GN[i] = len(x[0])
    return GX, GY, GN, LX, LY, np.array(radii, dtype=np.float64)


@njit(cache=True)
def mean_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, arounds, cap, tmp, stat):
    """Mean over the attack standing still and the replies at each assumed radius of the danger after the reply."""
    v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for l in range(GN.shape[0]):
        v += reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX[l, :GN[l]], GY[l, :GN[l]],
                   arounds, True, LX[l], LY[l], RADS[l], cap, tmp, stat)
    return v / (GN.shape[0] + 1)


@njit(cache=True)
def plan_mean(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap,
              rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, arounds, pos_out, stat):
    """The search of grid_converge.plan (grid descent, then local refinement until nobody moves) on mean_obj."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    v = mean_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, arounds, cap, tmp, stat)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                val = mean_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, arounds, cap, tmp, stat)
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
                val = mean_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, arounds, cap, tmp, stat)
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


@njit(cache=True)
def weighted_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, W, arounds, cap, tmp, stat):
    """Weighted mean, W[0] for the attack standing still and W[l + 1] for the reply at assumed radius l, of the danger after the reply."""
    v = W[0] * danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for l in range(GN.shape[0]):
        v += W[l + 1] * reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX[l, :GN[l]], GY[l, :GN[l]],
                              arounds, True, LX[l], LY[l], RADS[l], cap, tmp, stat)
    return v


@njit(cache=True)
def plan_weighted(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, dfn, dcx, dcy, dgx, dgy, rounds, ox, oy, rad, cap,
                  rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, W, arounds, pos_out, stat):
    """plan_mean with the weighted objective weighted_obj (same search, same order, same rules)."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    v = weighted_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, W, arounds, cap, tmp, stat)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                val = weighted_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, W, arounds, cap, tmp, stat)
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
                val = weighted_obj(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, W, arounds, cap, tmp, stat)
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


def ua_pass(r, M, row, weights=None, cfgd=None):
    """Ua for one pass, and staying put, S, R (from the engine row) and Ua judged at every true radius. weights (four numbers,
    for the attack standing still and the 0.875, 1.75 and 3.5 m replies) replaces the plain mean when given. cfgd (Config
    fields of a robustness setting) plans with that setting, the assumed radii scaled with its reach radius (0, rad / 4,
    rad / 2, rad), and judges only at radius 0 and at its own radius, so Ua sits next to that setting's S and R."""
    cfg = Config(**cfgd) if cfgd else Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in row['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    _, _, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(tuple(x * (cfg.rad / 3.5) for x in PLAN_RADII))
    radii = TRUE_RADII if not cfgd else (0.0, cfg.rad)
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
    t = time.perf_counter()
    if weights is None:
        obj = plan_mean(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, pos, st)
    else:
        W = np.array(weights, dtype=np.float64)
        obj = plan_weighted(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, W, cfg.att_rounds, pos, st)
    sec = time.perf_counter() - t
    de[dfn, :2] = act
    plans = dict(stay=act, S=np.array([d['S'] for d in row['defs']]), R=np.array([d['R'] for d in row['defs']]), Ua=pos.copy())
    tmp = np.empty((len(rec), 2)); s2 = np.zeros(2, dtype=np.int64)
    judged = {}
    for name, p in plans.items():
        de[dfn, :2] = p
        vals = []
        for rd in radii:
            if rd == 0:
                vals.append(danger(att, de, *args))
            else:
                agx, agy, lx, ly = steps(rd)
                vals.append(reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, lx, ly, rd, CAP, tmp, s2))
        judged[name] = vals
        de[dfn, :2] = act
    k35 = radii.index(cfg.rad)
    assert judged['stay'][k35] == row['BR0'] and judged['S'][k35] == row['BR_S'] and judged['R'][k35] == row['BR_R']
    assert judged['stay'][0] == row['D0'] and judged['S'][0] == row['D_S'] and judged['R'][0] == row['D_R']
    out = dict(match=r['match'], event_id=r['event_id'], obj_Ua=obj, Ua={int(sc.def_ids[k]): _f(pos[q]) for q, k in enumerate(dfn)},
               Ua_cap=int(st[1]), reply_cap=int(st[0] + s2[0]), Ua_sec=sec, judged=judged)
    if cfgd:
        out['radii'] = list(radii)
    return out


def summarize_ua(rows, n_boot=2000, seed=7):
    """Per true radius, the mean danger of each plan, the share of passes worse than staying put, and how much more each
    plan removes than S (ratio of the mean reductions against staying put, minus one) with a 95% interval from resampling
    matches; and Ua against R at 3.5 m in points."""
    names = ('stay', 'S', 'R', 'Ua')
    X = {n: np.array([q['judged'][n] for q in rows]) for n in names}
    mt = np.array([q['match'] for q in rows]); ms = sorted(set(mt.tolist())); idx = [np.where(mt == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([idx[k] for k in rng.integers(0, len(ms), len(ms))]) for _ in range(n_boot)]
    ci = lambda f: [float(np.percentile([f(b) for b in boot], 2.5)), float(np.percentile([f(b) for b in boot], 97.5))]
    radii = rows[0].get('radii', list(TRUE_RADII))
    k = radii[-1] / 3.5 if 'radii' in rows[0] else 1.0        # a robustness setting judges at 0 and its own radius; the assumed radii scale with it
    out = dict(n_passes=len(rows), n_matches=len(ms), true_radii=list(radii), plan_radii=[0.0] + [x * k for x in PLAN_RADII], radii={},
               n_Ua_cap=int(sum(q['Ua_cap'] for q in rows)), n_reply_cap=int(sum(q['reply_cap'] for q in rows)),
               Ua_sec_per_pass=float(np.mean([q['Ua_sec'] for q in rows])))
    for j, rd in enumerate(radii):
        st = X['stay'][:, j]
        e = dict(mean={n: float(X[n][:, j].mean()) for n in names},
                 worse_than_stay={n: float(np.mean(X[n][:, j] - st > TOL)) for n in names[1:]})
        for n in ('R', 'Ua'):
            f = lambda ix, n=n: float((st[ix] - X[n][ix, j]).mean() / (st[ix] - X['S'][ix, j]).mean() - 1)
            e[n + '_over_S'] = f(np.arange(len(rows))); e[n + '_over_S_ci'] = ci(f)
            g = lambda ix, n=n: float((X[n][ix, j] - X['S'][ix, j]).mean() * 100)
            e[n + '_minus_S_pp'] = g(np.arange(len(rows))); e[n + '_minus_S_pp_ci'] = ci(g)
        h = lambda ix: float((X['Ua'][ix, j] - X['R'][ix, j]).mean() * 100)
        e['Ua_minus_R_pp'] = h(np.arange(len(rows))); e['Ua_minus_R_pp_ci'] = ci(h)
        out['radii'][f'{rd:g}'] = e
    return out


# ---------- judging with a finer reply ----------
JUDGE_DIV = 28
_NO = np.zeros(1)


def fine_reply(att, de, args, rec, rcx, rcy, rad, rounds, div, tmp, st):
    """The attack's best reply on a grid of step rad / div (two rounds of coordinate ascent, no refinement), the judge."""
    gx, gy = disc_grid(rad / div, rad)
    return reply(att, de, *args, rec, rcx, rcy, gx, gy, rounds, False, _NO, _NO, rad, CAP, tmp, st)


def judge_engine_row(r, M, cfg, row, div, abs_steps=False):
    """Staying put, S and R of one engine row, at their stored positions, judged with the finer reply. Checks first that the
    solver's own reply at those positions gives back the stored BR0, BR_S and BR_R bit for bit."""
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in row['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    agx, agy, ox, oy = steps(cfg.rad, abs_steps)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=r['match'], event_id=r['event_id'])
    for key, pos in (('BR0', act), ('BR_S', np.array([d['S'] for d in row['defs']])), ('BR_R', np.array([d['R'] for d in row['defs']]))):
        de[dfn, :2] = pos
        assert reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st) == row[key]
        out[key + '_f'] = fine_reply(att, de, args, rec, rcx, rcy, cfg.rad, cfg.att_rounds, div, tmp, st)
        de[dfn, :2] = act
    return out


def judge_ua_row(r, M, row, eng_row, div, cfgd=None):
    """Staying put, S, R and Ua of one row of a ua run judged at every true radius with the finer reply (radius 0, D)."""
    cfg = Config(**cfgd) if cfgd else Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    ids = [int(sc.def_ids[k]) for k in dfn]
    plans = dict(stay=act, S=np.array([d['S'] for d in eng_row['defs']]), R=np.array([d['R'] for d in eng_row['defs']]),
                 Ua=np.array([row['Ua'][str(i)] for i in ids]))
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    judged = {}
    for name, p in plans.items():
        de[dfn, :2] = p
        judged[name] = [danger(att, de, *args) if rd == 0 else fine_reply(att, de, args, rec, rcx, rcy, rd, cfg.att_rounds, div, tmp, st)
                        for rd in row.get('radii', TRUE_RADII)]
        assert judged[name][0] == row['judged'][name][0]
        de[dfn, :2] = act
    out = dict(match=r['match'], event_id=r['event_id'], Ua_cap=row['Ua_cap'], reply_cap=row['reply_cap'], Ua_sec=row['Ua_sec'], judged=judged)
    if 'radii' in row:
        out['radii'] = row['radii']
    return out


def summarize_fine(rows, fine):
    """The engine summary (acup.summarize) under three judges. own is the solver's reply, fine the finer reply, and max the
    larger of the two for each set-up (both are local searches, so the larger is the tighter lower bound on the attack's best
    reply; this is the judge the figures use). Plus the means, the shares of passes where S and R end worse than staying put,
    and how often the finer reply finds less than the solver's."""
    from .summarize import summarize
    F = {(q['match'], q['event_id']): q for q in fine}
    keys = ('BR0', 'BR_S', 'BR_R')
    sub = [dict(q, **{k: F[(q['match'], q['event_id'])][k + '_f'] for k in keys}) for q in rows]
    top = [dict(q, **{k: max(q[k], F[(q['match'], q['event_id'])][k + '_f']) for k in keys}) for q in rows]
    s = dict(max=summarize(top), fine=summarize(sub), own=summarize(rows))
    for name, R in (('max', top), ('fine', sub), ('own', rows)):
        B0 = np.array([q['BR0'] for q in R]); BS = np.array([q['BR_S'] for q in R]); BR = np.array([q['BR_R'] for q in R])
        s[name].update(BR_S=float(BS.mean()), BR_R=float(BR.mean()), S_worse_than_stay=float(np.mean(BS - B0 > TOL)),
                       R_worse_than_stay=float(np.mean(BR - B0 > TOL)), n_S_worse=int(np.sum(BS - B0 > TOL)), n_R_worse=int(np.sum(BR - B0 > TOL)))
    s['fine_below_own'] = {k: float(np.mean([F[(q['match'], q['event_id'])][k + '_f'] < q[k] - 1e-12 for q in rows])) for k in keys}
    return s


def combine_ua(own_rows, fine_rows):
    """Rows of a ua run with every judged value the larger of the solver's reply and the finer reply."""
    O = {(q['match'], q['event_id']): q for q in own_rows}
    out = []
    for q in fine_rows:
        o = O[(q['match'], q['event_id'])]['judged']
        out.append(dict(q, judged={n: [max(a, b) for a, b in zip(v, o[n])] for n, v in q['judged'].items()}))
    return out


# ---------- runner ----------
_M = None


def _init(params_root=None):
    global _M
    _M = load_model() if params_root is None else {int(d.name): load_model(d) for d in Path(params_root).iterdir() if d.is_dir()}


def _model(r):
    return _M[r['match']] if isinstance(_M, dict) else _M


def _work(job):
    kind, r, x = job
    if kind == 'engine':
        x = dict(x)
        ab = x.pop('_abs', False)
        return solve_pass(r, _model(r), Config(**x), ab)
    if kind == 'judge_engine':
        cfgd, row, div, ab = x
        return judge_engine_row(r, _model(r), Config(**cfgd), row, div, ab)
    if kind == 'judge_ua':
        row, eng_row, div, cfgd = x
        return judge_ua_row(r, _model(r), row, eng_row, div, cfgd)
    if isinstance(x, tuple):
        return ua_pass(r, _model(r), *x)
    return ua_pass(r, _model(r), x)


def judge_main(a, R):
    """judge subcommand: the finer reply on the stored plans of an engine or ua run directory, as a post-processing step."""
    d = Path(a.dir)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    if (d / 'engine_passes.jsonl').exists():
        info = json.loads((d / 'run_info.json').read_text())
        cfgd, params_root, ab = info['config'], info.get('params_root'), info.get('abs_steps', False)
        if Config(**cfgd).prev_lag != 10:
            for q in load_passes(R / 'prev_states.jsonl'):
                if (q['match'], q['event_id']) in passes:
                    passes[(q['match'], q['event_id'])]['prev_states'] = q
        rows = [json.loads(l) for l in open(d / 'engine_passes.jsonl')]
        jobs = [('judge_engine', passes[(q['match'], q['event_id'])], (cfgd, q, a.div, ab)) for q in rows]
    else:
        info = json.loads((d / 'run_info.json').read_text()) if (d / 'run_info.json').exists() else {}
        params_root, cfgd = info.get('params_root'), info.get('config_overrides') or None
        if cfgd and Config(**cfgd).prev_lag != 10:
            for q in load_passes(R / 'prev_states.jsonl'):
                if (q['match'], q['event_id']) in passes:
                    passes[(q['match'], q['event_id'])]['prev_states'] = q
        eng = {(q['match'], q['event_id']): q for q in map(json.loads, open(Path(a.engine) / 'engine_passes.jsonl'))}
        rows = [json.loads(l) for l in open(d / 'judged.jsonl')]
        jobs = [('judge_ua', passes[(q['match'], q['event_id'])], (q, eng[(q['match'], q['event_id'])], a.div, cfgd)) for q in rows]
    t0 = time.time()
    tag = f'fine_div{a.div}'
    if a.resummarize:
        res = [json.loads(l) for l in open(d / f'judged_{tag}.jsonl')]
    else:
        _init(params_root)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(params_root,)) as ex:
            res = list(ex.map(_work, jobs, chunksize=8))
        with open(d / f'judged_{tag}.jsonl', 'w') as f:
            for q in res:
                f.write(json.dumps(q) + '\n')
    if jobs[0][0] == 'judge_engine':
        s = summarize_fine(rows, res)
    else:
        s = dict(max=summarize_ua(combine_ua(rows, res)), fine=summarize_ua(res), own=summarize_ua(rows))
        (d / 'summary.json').write_text(json.dumps(s['own'], indent=1, ensure_ascii=False, default=float))   # the run's own summary, rewritten with the same code
    s.update(judge=f'reply grid rad / {a.div}, two rounds, no refinement', seconds=round(time.time() - t0, 1))
    (d / f'summary_{tag}.json').write_text(json.dumps(s, indent=1, ensure_ascii=False, default=float))
    print(f'{d} judged with rad / {a.div} in {time.time() - t0:.0f} s, written {d / f"summary_{tag}.json"}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('engine', 'ua', 'judge'))
    ap.add_argument('--dir', default=None, help='judge: the run directory whose stored plans are judged')
    ap.add_argument('--div', type=int, default=JUDGE_DIV, help='judge: reply grid step rad / div')
    ap.add_argument('--resummarize', action='store_true', help='judge: reread judged_fine_div<div>.jsonl and only rewrite the summary')
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default=None)
    ap.add_argument('--engine', default='results/converged/engine', help='engine run whose S and R ua judges')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--step', type=int, default=1); ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--params-root', default=None); ap.add_argument('--config', default='{}', help='Config overrides as JSON')
    ap.add_argument('--reach', default=None, help='T,a for a reach variant (steps scale with the radius)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--abs-steps', action='store_true', help='engine only: the 3.5 m attack grid and lattice unscaled at any radius')
    ap.add_argument('--weights', default=None, help='ua only: weights of the attack standing still and the 0.875, 1.75, 3.5 m replies (sum 1)')
    a = ap.parse_args()
    if a.what == 'judge':
        return judge_main(a, Path(a.results))
    R, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config)
    if a.reach:
        T, acc = (float(x) for x in a.reach.split(','))
        cfg.update(_reach(T, acc))
    cfgo = Config(**cfg)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    if cfgo.prev_lag != 10:
        for q in load_passes(R / 'prev_states.jsonl'):
            if (q['match'], q['event_id']) in passes:
                passes[(q['match'], q['event_id'])]['prev_states'] = q
    ef = R / 'engine' / 'engine_passes.jsonl'   # the order of results/engine when it is there (the samples of one pass in five follow it)
    if ef.exists():
        keys = [(q['match'], q['event_id']) for q in map(json.loads, open(ef))]
    elif a.what == 'ua':   # a fresh run before acup.promote, the passes of the engine run given
        keys = [(q['match'], q['event_id']) for q in map(json.loads, open(Path(a.engine) / 'engine_passes.jsonl'))]
    else:   # a fresh run, every attacking-third pass of passes.jsonl
        keys = list(passes)
    keys = keys[::a.step][:a.limit]
    if a.what == 'ua':
        eng = {(q['match'], q['event_id']): q for q in map(json.loads, open(Path(a.engine) / 'engine_passes.jsonl'))}
        keys = [k for k in keys if k in eng]
    path = out / ('engine_passes.jsonl' if a.what == 'engine' else 'judged.jsonl')
    done = set()
    if a.resume and path.exists():
        done = {(q['match'], q['event_id']) for q in map(json.loads, open(path))}
    todo = [k for k in keys if k not in done]
    weights = [float(x) for x in a.weights.split(',')] if a.weights else None
    if weights:
        assert len(weights) == len(PLAN_RADII) + 1 and abs(sum(weights) - 1) < 1e-6
    ua_cfg = cfg or None
    jobs = [(a.what, passes[k], dict(cfg, _abs=a.abs_steps) if a.what == 'engine' else
             (eng[k] if weights is None and ua_cfg is None else (eng[k], weights, ua_cfg))) for k in todo]
    print(f'{a.what}: {len(keys)} passes, {len(done)} already written, {len(jobs)} to run; settings {asdict(cfgo)}; '
          f'{a.workers} processes; parameters {a.params_root or "in package"}', flush=True)
    _init(a.params_root)
    if jobs:
        check_compiled(_model(jobs[0][1]), jobs[0][1])
    t0 = time.time()
    with open(path, 'a' if a.resume else 'w') as f, ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.params_root,)) as ex:
        fut = [ex.submit(_work, j) for j in jobs]
        for n, x in enumerate(as_completed(fut), 1):
            q = x.result()
            if q is not None:
                f.write(json.dumps(q) + '\n'); f.flush()
            if n % max(1, len(jobs) // 50) == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    rows = [json.loads(l) for l in open(path)]
    if a.what == 'engine':
        from .summarize import summarize
        s = summarize(rows)
        s.update(n_S_cap=int(sum(q['S_cap'] for q in rows)), n_R_cap=int(sum(q['R_cap'] for q in rows)), n_reply_cap=int(sum(q['reply_cap'] for q in rows)))
        (out / 'run_info.json').write_text(json.dumps(dict(config=asdict(cfgo), abs_steps=a.abs_steps, step=a.step, limit=a.limit, params_root=a.params_root, workers=a.workers,
                                                           n_rows=len(rows), seconds_this_run=round(time.time() - t0, 1),
                                                           resolution=dict(defence='grid def_step, then lattice rad/14 within rad/3.5',
                                                                           attack='grid rad/7, then lattice rad/14 within rad/3.5'),
                                                           finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))
    else:
        s = summarize_ua(rows)
        (out / 'run_info.json').write_text(json.dumps(dict(config=asdict(cfgo), config_overrides=cfg or None, weights=weights, step=a.step,
                                                           limit=a.limit, params_root=a.params_root, engine=a.engine, workers=a.workers,
                                                           n_rows=len(rows), seconds_this_run=round(time.time() - t0, 1),
                                                           finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))
    (out / 'summary.json').write_text(json.dumps(s, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(s, indent=1, default=float)[:3000], flush=True)


if __name__ == '__main__':
    main()
