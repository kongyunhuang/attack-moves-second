"""
naive_setups.py, two defensive set-ups that this package did not search, judged like the plans
============================
An answer to "the model only grades its own plans": two simple rules for the same defenders the plans move, judged by the same
rule as everything else (acup.api.stress_test: the danger with the attack still, and after the reply within 0.875 m and 3.5 m,
each the larger of the solver's reply and the reply on a grid of step rad / 28).
  carry_on   every moved defender stands at the centre of his reachable disc, where his run was taking him (no decision)
  mark       every moved defender moves 2 m from where he stood straight towards the nearest of the reacting receivers, kept inside
             his reachable disc (radius 3.5 m round that centre), a close-marking rule
  drop<d>    every moved defender goes from the centre of his reachable disc d m straight towards the centre of the goal his team
             defends, kept inside his disc; d = 1.5 m is the main rule, 0.75 m and 3 m the sensitivity (--drop, rule fixed in
             results/robust/naive_setups/drop_preregistered.txt before the run)
Staying put, the static plan and the robust plan are read from results/engine for the same passes. With --drop the drop set-ups
are also judged on the real-movement test draws of acup.expected_plan (each reacting receiver at the centre of his run plus a real
deviation from the other passes of the same match, 20 draws, the same seeds), next to staying put, S and Ua on the same draws.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, the match files (pitch length) under ACUP_DATA for --drop
Output  results/robust/naive_setups/judged.jsonl and summary.json; with --drop, drop.jsonl and drop_summary.json

Usage
  PYTHONPATH=src python -u -m acup.naive_setups --workers 6
  PYTHONPATH=src python -u -m acup.naive_setups --drop --workers 11
  PYTHONPATH=src python -m acup.naive_setups --drop --summary
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, TRUE_RADII, fine_reply, movers, steps
from .danger import danger, load_model
from .data import final_third, load_match, load_passes
from .engine import Config
from .expected_plan import mean_draws
from .grid_converge import CAP, reply
from .multistart import read_done
from .real_moves import SEED0, draw_positions, places, pools

RADII = (0.875, 3.5)
MARK_M = 2.0
DROPS = (0.75, 1.5, 3.0)   # metres towards the goal from the centre of the run; 1.5 is the main rule
DROP_NAMES = tuple(f'drop{d:g}' for d in DROPS)
_M = None


def _init():
    global _M
    _M = load_model()


def judge(att, de, args, rec, rcx, rcy, cfg, tmp, st):
    v = dict(D=float(danger(att, de, *args)))
    for rad in RADII:
        agx, agy, ox, oy = steps(rad)
        own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, tmp, st)
        fine = fine_reply(att, de, args, rec, rcx, rcy, rad, cfg.att_rounds, JUDGE_DIV, tmp, st)
        v[f'{rad:g}'] = float(max(own, fine))
    return v


def clamp(x, y, cx, cy, r):
    dx, dy = x - cx, y - cy; d = math.hypot(dx, dy)
    return (x, y) if d <= r else (cx + dx / d * r, cy + dy / d * r)


def judge_row(pair):
    r, e = pair
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    carry = np.column_stack([dcx, dcy])
    mark = np.empty_like(act)
    for q in range(len(dfn)):
        x, y = act[q]
        dd = [math.hypot(att[k, 0] - x, att[k, 1] - y) for k in rec]
        k = rec[int(np.argmin(dd))]; d = min(dd)
        step = min(MARK_M, d)
        tx, ty = (x, y) if d == 0 else (x + (att[k, 0] - x) / d * step, y + (att[k, 1] - y) / d * step)
        mark[q] = clamp(tx, ty, dcx[q], dcy[q], cfg.rad)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=e['match'], event_id=e['event_id'])
    for name, pos in (('carry_on', carry), ('mark', mark)):
        de[dfn, :2] = pos
        out[name] = judge(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        de[dfn, :2] = act
    out['stay'] = dict(D=e['D0'], **{f'{rad:g}': e['by_radius']['stay'][e['true_radii'].index(rad)] for rad in RADII})
    for n in ('S', 'Ua'):
        out[n] = dict(D=e['D_S' if n == 'S' else 'D_Ua'], **{f'{rad:g}': e['by_radius'][n][e['true_radii'].index(rad)] for rad in RADII})
    out['move_m'] = dict(carry_on=float(np.mean(np.hypot(*(carry - act).T))), mark=float(np.mean(np.hypot(*(mark - act).T))))
    return out


def goal_drop(dcx, dcy, gx, d, rad):
    """Each centre (dcx, dcy) moved d m straight towards (gx, 0), the centre of the goal the defence protects, kept inside the
    disc of radius rad round that centre. Also returns how many centres lie nearer than d to that point (they pass it)."""
    pos = np.empty((len(dcx), 2)); near = 0
    for q in range(len(dcx)):
        vx, vy = gx - dcx[q], -dcy[q]; L = math.hypot(vx, vy)
        near += int(L < d)
        tx, ty = (dcx[q], dcy[q]) if L == 0 else (dcx[q] + vx / L * d, dcy[q] + vy / L * d)
        pos[q] = clamp(tx, ty, dcx[q], dcy[q], rad)
    return pos, near


def drop_row(arg):
    r, e, pool, i, half = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    gx = sc.sgn * half   # the attack goes towards +x when sgn is 1, so the defence protects the goal at x = sgn * half the pitch length
    spots = dict(stay=act, **{k: np.array([d[k] for d in e['defs']]) for k in ('S', 'Ua')})
    out = dict(match=e['match'], event_id=e['event_id'], index=i, goal_x=gx, near_goal={})
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    for d, name in zip(DROPS, DROP_NAMES):
        spots[name], out['near_goal'][name] = goal_drop(dcx, dcy, gx, d, cfg.rad)
        de[dfn, :2] = spots[name]
        out[name] = judge(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        de[dfn, :2] = act
    P = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)   # the test draws of acup.real_moves and acup.expected_plan
    real = {}
    for p, pos in spots.items():
        de[dfn, :2] = pos; real[p] = float(mean_draws(att, de, *args, rec, P)); de[dfn, :2] = act
    out['real'] = real
    out['move_m'] = {n: float(np.mean(np.hypot(*(spots[n] - act).T))) for n in DROP_NAMES}
    out['goalward_m'] = {n: float(np.mean(sc.sgn * (spots[n][:, 0] - act[:, 0]))) for n in DROP_NAMES}   # how far nearer his goal line than where he stood
    return out


def drop_summary(R):
    out = R / 'robust' / 'naive_setups'
    rows = list(read_done(out / 'drop.jsonl').values())
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    s = dict(n_passes=len(rows), complete=len(rows) == len(eng), drop_m=dict(zip(DROP_NAMES, DROPS)), main='drop1.5',
             move_m={n: float(np.mean([q['move_m'][n] for q in rows])) for n in DROP_NAMES},
             goalward_m={n: float(np.mean([q['goalward_m'][n] for q in rows])) for n in DROP_NAMES},
             near_goal={n: int(sum(q['near_goal'][n] for q in rows)) for n in DROP_NAMES})
    bf = R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'   # the robust plan (acup.blend_plan, lam 0.5), judged and drawn there for the same passes
    B = {(q['match'], q['event_id']): q for q in map(json.loads, open(bf))} if bf.exists() else {}
    B = B if all((q['match'], q['event_id']) in B for q in rows) else {}
    for rad in ('D',) + tuple(f'{x:g}' for x in RADII):
        e = [eng[(q['match'], q['event_id'])] for q in rows]
        stay = np.array([x['D0'] if rad == 'D' else x['by_radius']['stay'][x['true_radii'].index(float(rad))] for x in e])
        b = {}
        for n in DROP_NAMES:
            X = np.array([q[n][rad] for q in rows])
            b[n] = float(X.mean()); b[n + '_worse'] = float(np.mean(X > stay + 1e-9))
        if B:
            j = TRUE_RADII.index(0.0 if rad == 'D' else float(rad))
            X = np.array([B[(q['match'], q['event_id'])]['by_radius'][j] for q in rows])
            b['robust'] = float(X.mean()); b['robust_worse'] = float(np.mean(X > stay + 1e-9))
        s[rad] = b
    X = {p: np.array([q['real'][p] for q in rows]) for p in ('stay', 'S', 'Ua') + DROP_NAMES}
    if B:
        X['robust'] = np.array([B[(q['match'], q['event_id'])]['test'] for q in rows])
    b = {p: float(X[p].mean()) for p in X}
    for p in [p for p in X if p != 'stay']:
        b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
    s['real'] = b
    ep = R / 'robust' / 'expected_plan' / 'per_pass.jsonl'
    if ep.exists():   # the same draws as acup.expected_plan, so staying put, S and Ua must agree with its test values pass by pass
        t = {k: q['test'] for k, q in read_done(ep).items()}
        both = [q for q in rows if (q['match'], q['event_id']) in t]
        s['real_checked_passes'] = len(both)
        s['real_max_gap_to_expected_plan'] = max((abs(q['real'][p] - t[(q['match'], q['event_id'])][p]) for q in both for p in ('stay', 'S', 'Ua')), default=None)
    (out / 'drop_summary.json').write_text(json.dumps(s, indent=1))
    return s


def run_drop(a, R, out):
    if not a.summary:
        passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
        eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        PO = pools(eng)
        half = {m: load_match(m)['pitch_length'] / 2 for m in sorted({e['match'] for e in eng})}
        fout = out / 'drop.jsonl'; done = set(read_done(fout))
        jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], i, half[e['match']])
                for i, e in zip(places(eng), eng) if (e['match'], e['event_id']) not in done]
        if a.limit:   # a sample spread over the passes, to time the run
            jobs = jobs[::max(1, len(jobs) // a.limit)][:a.limit]
        print(f'{len(eng)} passes ({len(done)} already done, {len(jobs)} to run), drops {DROPS} m, {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
            futs = [ex.submit(drop_row, j) for j in jobs]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                if n % 50 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, {el / n * a.workers:.2f} process-s a pass, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    s = drop_summary(R)
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--drop', action='store_true', help='judge the drop set-ups (drop.jsonl, drop_summary.json) instead of carry_on and mark')
    ap.add_argument('--summary', action='store_true', help='with --drop, only rebuild drop_summary.json from the passes written so far')
    ap.add_argument('--limit', type=int, default=0, help='with --drop, run only this many passes spread over the set (to time the run)')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'naive_setups'; out.mkdir(parents=True, exist_ok=True)
    if a.drop:
        return run_drop(a, R, out)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    print(f'{len(eng)} passes, {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, row in enumerate(ex.map(judge_row, [(passes[(e['match'], e['event_id'])], e) for e in eng], chunksize=8)):
            rows.append(row)
            if (i + 1) % 200 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    with open(out / 'judged.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    summ = dict(n_passes=len(rows), mark_m=MARK_M, move_m={k: float(np.mean([r['move_m'][k] for r in rows])) for k in ('carry_on', 'mark')})
    for rad in ('D', '0.875', '3.5'):
        s = {k: float(np.mean([r[k][rad] for r in rows])) for k in ('stay', 'carry_on', 'mark', 'S', 'Ua')}
        for k in ('carry_on', 'mark', 'S', 'Ua'):
            s[f'{k}_worse'] = float(np.mean([r[k][rad] > r['stay'][rad] + 1e-9 for r in rows]))
        summ[rad] = s
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
