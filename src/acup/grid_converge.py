"""
grid_converge.py, how the static plan S and the robust plan R change with the resolution of the defence's and the attack's search
============================
A resolution table for the main result. Each cell pairs one defensive search with one attacking reply.
  defence  d2   the engine's search (2 m grid inside the reach circle, two rounds of coordinate descent)
           d2r  the same, then each defender in turn tries its point plus every offset of a 0.25 m lattice within 1 m in x
                and y, inside its circle, moving only on a strict improvement, round after round until nobody moves (at
                most 30 rounds)
  attack   a2   the engine's best reply (2 m grid, two rounds of coordinate ascent)
           a1, a05, a025  the same on a 1, 0.5 or 0.25 m grid
           a2r  the 2 m reply, then the same local refinement for each receiver around its landing point (until nobody
                moves, at most 30 rounds); a05r the same from the 0.5 m reply
In every cell the plan and the judging use the same reply. S minimises D with the attack standing still (it depends only
on the defence's search); R minimises D after that cell's reply; staying put, S and R are then judged with that reply.
The engine's other settings are unchanged (same six defenders, four receivers, centres, 3.5 m circles). Cell d2 x a2 must
equal results/engine pass by pass, bit for bit; the run stops if it does not.
Two side checks. attack judges staying put and the refined S with the attack's reply alone under eleven settings (grid
2 to 0.125 m, four rounds instead of two, grid plus local refinement), to see where the reply stops rising. defence starts
from the refined S and R of att_a05.jsonl and refines again on a 0.1 m lattice within 0.2 m (S also 0.025 m within 0.05 m),
to see whether the 0.25 m refinement has settled. cross judges every cell's R (and both S) with the 0.25 and the 0.125 m
reply on the passes all cells share, because a plan made against a weaker reply can sit where that reply misses a point.

Input  results/passes.jsonl, results/engine/engine_passes.jsonl, the package model
Output <out>/att_<key>.jsonl (per pass, both defensive searches against that reply), <out>/summary.json (all cells found),
       <out>/attack_only.jsonl and attack_summary.json, <out>/defence_check.jsonl and defence_summary.json

Usage
  PYTHONPATH=src python -u -m acup.grid_converge run --att a2,a1,a05,a2r --step 5 --workers 8 --out results/robust/grid_converge
  PYTHONPATH=src python -u -m acup.grid_converge run --att a025 --step 5 --workers 8 --out results/robust/grid_converge
  PYTHONPATH=src python -u -m acup.grid_converge summary --out results/robust/grid_converge
  PYTHONPATH=src python -u -m acup.grid_converge attack --out results/robust/grid_converge --workers 8    (after a2)
  PYTHONPATH=src python -u -m acup.grid_converge defence --out results/robust/grid_converge --workers 8   (after a05)
  PYTHONPATH=src python -u -m acup.grid_converge cross --out results/robust/grid_converge --workers 8     (after all cells)
  (run --limit 16 times a few passes first)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numba import njit

from .cachecheck import check_compiled
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .reach import disc_grid
from .reach_uncertain import setup
from .reply import best_response

EPS = 1e-12
TOL = 1e-9
CFG = Config()
RAD = CFG.rad
CAP = 30
ATT = {'a2': (2.0, False), 'a1': (1.0, False), 'a05': (0.5, False), 'a025': (0.25, False), 'a2r': (2.0, True), 'a05r': (0.5, True)}
DEF = {'d2': False, 'd2r': True}


def lattice(step, half):
    """Offsets of a square lattice with step step from -half to +half in x and y, without the origin."""
    n = int(round(half / step))
    pts = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1) if i or j]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


OX, OY = lattice(0.25, 1.0)


@njit(cache=True)
def reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V,
          rec, rcx, rcy, gx, gy, arounds, refine, ox, oy, rad, cap, tmp, stat):
    """D after the attack's best reply. The grid reply of acup.reply.best_response, then, when refine is true, local
    coordinate ascent of the receivers around their landing points (offsets ox, oy inside each circle, strict improvement,
    until a round moves nobody or cap rounds; stat[0] counts replies that hit the cap). tmp receives the reply positions,
    att is restored."""
    v = best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, gx, gy, arounds, tmp)
    if not refine:
        return v
    nr = rec.shape[0]
    saved = np.empty((nr, 2))
    for q in range(nr):
        k = rec[q]
        saved[q, 0] = att[k, 0]
        saved[q, 1] = att[k, 1]
        att[k, 0] = tmp[q, 0]
        att[k, 1] = tmp[q, 1]
    n = 0
    moved = True
    while moved and n < cap:
        moved = False
        n += 1
        for q in range(nr):
            k = rec[q]
            x0 = att[k, 0]
            y0 = att[k, 1]
            px = x0
            py = y0
            for g in range(ox.shape[0]):
                x = x0 + ox[g]
                y = y0 + oy[g]
                if (x - rcx[q]) * (x - rcx[q]) + (y - rcy[q]) * (y - rcy[q]) > rad * rad + 1e-9:
                    continue
                att[k, 0] = x
                att[k, 1] = y
                val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val > v + EPS:
                    v = val
                    px = x
                    py = y
                    moved = True
            att[k, 0] = px
            att[k, 1] = py
    if moved:
        stat[0] += 1
    for q in range(nr):
        k = rec[q]
        tmp[q, 0] = att[k, 0]
        tmp[q, 1] = att[k, 1]
        att[k, 0] = saved[q, 0]
        att[k, 1] = saved[q, 1]
    return v


@njit(cache=True)
def plan(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V,
         dfn, dcx, dcy, dgx, dgy, rounds, robust, refine, ox, oy, rad, cap,
         rec, rcx, rcy, agx, agy, arounds, arefine, pos_out, stat):
    """Joint plan of the defence. The grid descent of acup.reply.descend (objective D, or D after reply when robust),
    then, when refine is true, local coordinate descent around the current points (offsets ox, oy inside each circle,
    strict improvement, until a round moves nobody or cap rounds; stat[1] is 1 when the cap was hit). Returns the
    objective, writes the positions to pos_out; def_ keeps the plan, the caller restores it."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    if robust:
        v = reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, arefine, ox, oy, rad, cap, tmp, stat)
    else:
        v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                if robust:
                    val = reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, arefine, ox, oy, rad, cap, tmp, stat)
                else:
                    val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            def_[k, 0] = px
            def_[k, 1] = py
    if refine:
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
                    if robust:
                        val = reply(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, arefine, ox, oy, rad, cap, tmp, stat)
                    else:
                        val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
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


def converge_pass(r, M, row, att_keys):
    """Both defensive searches against each reply in att_keys for one pass."""
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = setup(r, M)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(CFG.def_step, RAD)
    g2x, g2y = disc_grid(CFG.att_step, RAD)
    tmp = np.empty((len(rec), 2))
    out = dict(match=r['match'], event_id=r['event_id'], S={})
    Spos = {}
    for dk, dref in DEF.items():
        pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
        t = time.perf_counter()
        DS = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, CFG.rounds, False, dref, OX, OY, RAD, CAP,
                  rec, rcx, rcy, g2x, g2y, CFG.att_rounds, False, pos, st)
        out['S'][dk] = dict(D_S=DS, cap=int(st[1]), sec=time.perf_counter() - t, pos=pos.tolist())
        Spos[dk] = pos.copy()
        de[dfn, :2] = act
    for ak in att_keys:
        step, aref = ATT[ak]
        agx, agy = disc_grid(step, RAD)

        def judge(pos):
            de[dfn, :2] = pos
            st = np.zeros(2, dtype=np.int64)
            v = reply(att, de, *args, rec, rcx, rcy, agx, agy, CFG.att_rounds, aref, OX, OY, RAD, CAP, tmp, st)
            de[dfn, :2] = act
            return v, int(st[0])
        BR0, c0 = judge(act)
        cell = dict(BR0=BR0)
        for dk, dref in DEF.items():
            BS, cs = judge(Spos[dk])
            pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
            t = time.perf_counter()
            BR = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, CFG.rounds, True, dref, OX, OY, RAD, CAP,
                      rec, rcx, rcy, agx, agy, CFG.att_rounds, aref, pos, st)
            sec = time.perf_counter() - t
            de[dfn, :2] = act
            BRc, cr = judge(pos)
            assert BRc == BR
            cell[dk] = dict(BR_S=BS, BR_R=BR, R_sec=sec, R_cap=int(st[1]), reply_cap=c0 + cs + cr, R=pos.tolist())
        out[ak] = cell
    if 'a2' in att_keys:
        c = out['a2']
        assert c['BR0'] == row['BR0'] and c['d2']['BR_S'] == row['BR_S'] and c['d2']['BR_R'] == row['BR_R'] and out['S']['d2']['D_S'] == row['D_S']
    return out


ATTACK_ONLY = {   # key: (grid step, local refinement, rounds of the grid ascent)
    'a2': (2.0, False, 2), 'a1': (1.0, False, 2), 'a05': (0.5, False, 2), 'a025': (0.25, False, 2), 'a0125': (0.125, False, 2),
    'a05x4': (0.5, False, 4), 'a025x4': (0.25, False, 4),
    'a2r': (2.0, True, 2), 'a1r': (1.0, True, 2), 'a05r': (0.5, True, 2), 'a025r': (0.25, True, 2)}


def attack_pass(r, M, Spos):
    """The attack's reply alone, for staying put and for the refined static plan S (positions from att_a2.jsonl), under
    every setting of ATTACK_ONLY. Shows where the reply stops rising as its search gets finer."""
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = setup(r, M)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    tmp = np.empty((len(rec), 2))
    out = dict(match=r['match'], event_id=r['event_id'])
    for name, pos in (('stay', act), ('S_d2r', np.array(Spos))):
        de[dfn, :2] = pos
        for k, (step, ref, rounds) in ATTACK_ONLY.items():
            gx, gy = disc_grid(step, RAD)
            st = np.zeros(2, dtype=np.int64)
            out[f'{name}_{k}'] = reply(att, de, *args, rec, rcx, rcy, gx, gy, rounds, ref, OX, OY, RAD, CAP, tmp, st)
            out[f'{name}_{k}_cap'] = int(st[0])
        de[dfn, :2] = act
    return out


FX1, FY1 = lattice(0.1, 0.2)
FX2, FY2 = lattice(0.025, 0.05)


def defence_pass(r, M, q):
    """Whether the defence's 0.25 m refinement has settled. From the d2r plans of att_a05.jsonl (S, and R against the 0.5 m
    reply), a further local descent on a 0.1 m lattice within 0.2 m (S also on a 0.025 m lattice within 0.05 m), with the same
    rules; S on D with the attack still, R on D after the 0.5 m reply. Returns the values before and after."""
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = setup(r, M)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    agx, agy = disc_grid(0.5, RAD)
    tmp = np.empty((len(rec), 2))
    pos = np.empty((len(dfn), 2))
    st = np.zeros(2, dtype=np.int64)

    def br(p):
        de[dfn, :2] = p
        v = reply(att, de, *args, rec, rcx, rcy, agx, agy, CFG.att_rounds, False, OX, OY, RAD, CAP, tmp, st)
        de[dfn, :2] = act
        return v
    S0, R0 = np.array(q['S']['d2r']['pos']), np.array(q['a05']['d2r']['R'])
    out = dict(match=r['match'], event_id=r['event_id'], BR0=q['a05']['BR0'], D_S=q['S']['d2r']['D_S'], BR_S=q['a05']['d2r']['BR_S'], BR_R=q['a05']['d2r']['BR_R'])
    assert br(S0) == out['BR_S'] and br(R0) == out['BR_R']
    de[dfn, :2] = S0
    for lx, ly in ((FX1, FY1), (FX2, FY2)):
        Df = plan(att, de, *args, dfn, dcx, dcy, OX, OY, 0, False, True, lx, ly, RAD, CAP, rec, rcx, rcy, agx, agy, CFG.att_rounds, False, pos, st)
    out['D_Sf'] = Df; out['S_cap'] = int(st[1]); Sf = pos.copy(); de[dfn, :2] = act
    out['BR_Sf'] = br(Sf); out['S_shift_m'] = float(np.hypot(*(Sf - S0).T).max())
    st[:] = 0
    de[dfn, :2] = R0
    t = time.perf_counter()
    out['BR_Rf'] = plan(att, de, *args, dfn, dcx, dcy, OX, OY, 0, True, True, FX1, FY1, RAD, CAP, rec, rcx, rcy, agx, agy, CFG.att_rounds, False, pos, st)
    out['R_sec'] = time.perf_counter() - t; out['R_cap'] = int(st[1]); de[dfn, :2] = act
    out['R_shift_m'] = float(np.hypot(*(pos - R0).T).max())
    return out


CROSS_JUDGES = {'a025': (0.25, False, 2), 'a0125': (0.125, False, 2)}


def cross_pass(r, M, plans):
    """Every plan of one pass (staying put, S of each defensive search, R of every cell) judged with the 0.25 and 0.125 m
    replies, so a plan made against a weak reply is scored against a strong one."""
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = setup(r, M)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    tmp = np.empty((len(rec), 2))
    st = np.zeros(2, dtype=np.int64)
    grids = {k: disc_grid(v[0], RAD) for k, v in CROSS_JUDGES.items()}
    out = dict(match=r['match'], event_id=r['event_id'])
    for name, pos in [('stay', act)] + list(plans.items()):
        de[dfn, :2] = np.array(pos)
        for k, (step, ref, rounds) in CROSS_JUDGES.items():
            out[f'{name}|{k}'] = reply(att, de, *args, rec, rcx, rcy, *grids[k], rounds, ref, OX, OY, RAD, CAP, tmp, st)
        de[dfn, :2] = act
    return out


_M = None


def _init():
    global _M
    _M = load_model()


def _work(job):
    r, row, keys = job
    if keys == 'attack':
        return attack_pass(r, _M, row)
    if keys == 'defence':
        return defence_pass(r, _M, row)
    if keys == 'cross':
        return cross_pass(r, _M, row)
    return converge_pass(r, _M, row, keys)


def _boot(match, stat, n_boot=2000, seed=7):
    ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    v = [stat(np.concatenate([idx[k] for k in rng.integers(0, len(ms), len(ms))])) for _ in range(n_boot)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summarize(out):
    """Every cell found under out: means of staying put, S and R after that cell's reply, how much more R removes than S
    (ratio of the mean reductions minus one, 95% interval from resampling matches), the shares of passes where S and R end
    worse than staying put, and the seconds per pass to find R."""
    rows = {}
    for f in sorted(Path(out).glob('att_*.jsonl')):
        ak = f.stem[4:]
        rows[ak] = {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}
    common = sorted(set.intersection(*[set(v) for v in rows.values()])) if rows else []
    s = dict(n_passes_common=len(common), cells={}, own={})
    for ak, R in rows.items():
        cells_of(R, ak, common, s['cells'])
        s['own'][ak] = dict(n_passes=len(R), cells={})
        cells_of(R, ak, sorted(R), s['own'][ak]['cells'])
    return s


def cells_of(R, ak, keys, dst):
    """Statistics of both defensive searches against reply ak over the passes keys."""
    Q = [R[k] for k in keys]
    match = np.array([k[0] for k in keys])
    for dk in DEF:
        B0 = np.array([q[ak]['BR0'] for q in Q]); BS = np.array([q[ak][dk]['BR_S'] for q in Q]); BR = np.array([q[ak][dk]['BR_R'] for q in Q])
        f = lambda ix, B0=B0, BS=BS, BR=BR: float((B0[ix] - BR[ix]).mean() / (B0[ix] - BS[ix]).mean() - 1)
        sec = np.array([q[ak][dk]['R_sec'] for q in Q])
        dst[f'{dk}_{ak}'] = dict(
            stay=float(B0.mean()), S=float(BS.mean()), R=float(BR.mean()), D_S=float(np.mean([q['S'][dk]['D_S'] for q in Q])),
            robust_over_static=f(np.arange(len(Q))), robust_over_static_ci=_boot(match, f),
            S_worse_than_stay=float(np.mean(BS - B0 > TOL)), R_worse_than_stay=float(np.mean(BR - B0 > TOL)),
            R_sec_per_pass=float(sec.mean()), R_sec_total=float(sec.sum()),
            n_R_cap=int(sum(q[ak][dk]['R_cap'] for q in Q)), n_S_cap=int(sum(q['S'][dk]['cap'] for q in Q)),
            n_reply_cap=int(sum(q[ak][dk]['reply_cap'] for q in Q)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('run', 'summary', 'attack', 'defence', 'cross'))
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/robust/grid_converge')
    ap.add_argument('--att', default='a2'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--step', type=int, default=5); ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.what == 'attack':
        R = Path(a.results)
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        S = {(q['match'], q['event_id']): q['S']['d2r']['pos'] for q in map(json.loads, open(out / 'att_a2.jsonl'))}
        jobs = [(passes[k], S[k], 'attack') for k in sorted(S)]
        _init(); check_compiled(_M, jobs[0][0])
        res, t0 = [], time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            for n, q in enumerate(ex.map(_work, jobs, chunksize=4), 1):
                res.append(q)
                if n % 68 == 0 or n == len(jobs):
                    print(f'  {n}/{len(jobs)} passes  {time.time() - t0:.0f} s', flush=True)
        with open(out / 'attack_only.jsonl', 'w') as f:
            for q in res:
                f.write(json.dumps(q) + '\n')
        s = dict(n_passes=len(res), settings={k: dict(step=v[0], refine=v[1], rounds=v[2]) for k, v in ATTACK_ONLY.items()},
                 mean={f'{n}_{k}': float(np.mean([q[f'{n}_{k}'] for q in res])) for n in ('stay', 'S_d2r') for k in ATTACK_ONLY},
                 caps={f'{n}_{k}': int(sum(q[f'{n}_{k}_cap'] for q in res)) for n in ('stay', 'S_d2r') for k in ATTACK_ONLY},
                 seconds=round(time.time() - t0, 1))
        (out / 'attack_summary.json').write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return
    if a.what == 'cross':
        R = Path(a.results)
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        files = {f.stem[4:]: {(q['match'], q['event_id']): q for q in map(json.loads, open(f))} for f in sorted(out.glob('att_*.jsonl'))}
        common = sorted(set.intersection(*[set(v) for v in files.values()]))
        jobs = []
        for k in common:
            any_q = next(iter(files.values()))[k]
            plans = {f'S_{dk}': any_q['S'][dk]['pos'] for dk in DEF}
            for ak, F in files.items():
                for dk in DEF:
                    plans[f'R_{dk}_{ak}'] = F[k][ak][dk]['R']
            jobs.append((passes[k], plans, 'cross'))
        _init(); check_compiled(_M, jobs[0][0])
        res, t0 = [], time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            for n, q in enumerate(ex.map(_work, jobs, chunksize=2), 1):
                res.append(q)
                if n % 34 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
        with open(out / 'cross.jsonl', 'w') as f:
            for q in res:
                f.write(json.dumps(q) + '\n')
        match = np.array([q['match'] for q in res])
        s = dict(n_passes=len(res), judges=list(CROSS_JUDGES), cells={})
        for j in CROSS_JUDGES:
            B0 = np.array([q[f'stay|{j}'] for q in res])
            for ak in files:
                for dk in DEF:
                    BS = np.array([q[f'S_{dk}|{j}'] for q in res]); BR = np.array([q[f'R_{dk}_{ak}|{j}'] for q in res])
                    f = lambda ix, B0=B0, BS=BS, BR=BR: float((B0[ix] - BR[ix]).mean() / (B0[ix] - BS[ix]).mean() - 1)
                    s['cells'][f'{dk}_{ak}|{j}'] = dict(stay=float(B0.mean()), S=float(BS.mean()), R=float(BR.mean()),
                                                         robust_over_static=f(np.arange(len(res))), robust_over_static_ci=_boot(match, f),
                                                         S_worse_than_stay=float(np.mean(BS - B0 > TOL)), R_worse_than_stay=float(np.mean(BR - B0 > TOL)))
        s['seconds'] = round(time.time() - t0, 1)
        (out / 'cross_summary.json').write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return
    if a.what == 'defence':
        R = Path(a.results)
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        Q = sorted(map(json.loads, open(out / 'att_a05.jsonl')), key=lambda q: (q['match'], q['event_id']))
        jobs = [(passes[(q['match'], q['event_id'])], q, 'defence') for q in Q]
        _init(); check_compiled(_M, jobs[0][0])
        res, t0 = [], time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            for n, q in enumerate(ex.map(_work, jobs, chunksize=2), 1):
                res.append(q)
                if n % 34 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
        with open(out / 'defence_check.jsonl', 'w') as f:
            for q in res:
                f.write(json.dumps(q) + '\n')
        A = {k: np.array([q[k] for q in res]) for k in ('BR0', 'D_S', 'BR_S', 'BR_R', 'D_Sf', 'BR_Sf', 'BR_Rf')}
        match = np.array([q['match'] for q in res])
        ros = lambda s_, r_: (lambda ix: float((A['BR0'][ix] - A[r_][ix]).mean() / (A['BR0'][ix] - A[s_][ix]).mean() - 1))
        s = dict(n_passes=len(res), reply='a05', mean={k: float(v.mean()) for k, v in A.items()},
                 robust_over_static_d2r=ros('BR_S', 'BR_R')(np.arange(len(res))), robust_over_static_d2r_ci=_boot(match, ros('BR_S', 'BR_R')),
                 robust_over_static_finer=ros('BR_Sf', 'BR_Rf')(np.arange(len(res))), robust_over_static_finer_ci=_boot(match, ros('BR_Sf', 'BR_Rf')),
                 n_S_cap=int(sum(q['S_cap'] for q in res)), n_R_cap=int(sum(q['R_cap'] for q in res)),
                 share_S_moved=float(np.mean([q['S_shift_m'] > 0 for q in res])), share_R_moved=float(np.mean([q['R_shift_m'] > 0 for q in res])),
                 R_sec_per_pass=float(np.mean([q['R_sec'] for q in res])), seconds=round(time.time() - t0, 1))
        (out / 'defence_summary.json').write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return
    if a.what == 'run':
        keys = a.att.split(',')
        assert all(k in ATT for k in keys)
        R = Path(a.results)
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::a.step][:a.limit]
        jobs = [(passes[(q['match'], q['event_id'])], q, keys) for q in rows]
        _init(); check_compiled(_M, jobs[0][0]); _work((jobs[0][0], jobs[0][1], ['a2']))   # stale cache check and compile
        t0 = time.time()
        files = {ak: open(out / f'att_{ak}.jsonl', 'w') for ak in keys}     # one line per pass as it finishes, so a stopped run keeps what it did
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            fut = [ex.submit(_work, j) for j in jobs]
            for n, f in enumerate(as_completed(fut), 1):
                q = f.result()
                for ak in keys:
                    files[ak].write(json.dumps(dict(match=q['match'], event_id=q['event_id'], S=q['S'], **{ak: q[ak]})) + '\n')
                    files[ak].flush()
                if n % max(1, len(jobs) // 40) == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
        for f in files.values():
            f.close()
        print(f'wall {time.time() - t0:.0f} s', flush=True)
    s = summarize(out)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
