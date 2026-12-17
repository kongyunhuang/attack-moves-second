"""
lane_block.py, a coach's rule judged like the plans, block the pass to the most dangerous receiver
============================
A control a coach would teach. At the actual positions, the most dangerous receiver is the one with the largest share of the
danger (chance the passer picks him, times the chance the pass arrives, times the threat from his spot). Of the defenders the
plans may move, the one nearest to the line from the ball to that receiver steps onto it, at the point of the line nearest to him;
the line is the stretch the model's lane term counts (without the first and last 2 m). He stays inside his reachable disc (radius
3.5 m round the centre of his run), as the plans do, so when the point is out of reach he goes to the point of the disc nearest to
it. The others stay where they stood.
  lane_block   the most dangerous receiver's line, one defender
  lane_block2  the two most dangerous receivers' lines, one defender each (the nearest to the first line takes it, the nearest of
               the others to the second line takes that one)
Both are judged as everywhere (acup.api.stress_test): the danger with the attack still, and after the larger of the two replies
within 0.875, 1.75, 2.5, 3.5 and 5.25 m. Staying put and the three plans are read from results/engine for the same passes.
Written pass by pass; a run started again skips the passes already written.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/naive_setups/lane_block.jsonl and lane_block_summary.json

Usage
  PYTHONPATH=src python -u -m acup.lane_block --workers 4
  PYTHONPATH=src python -m acup.lane_block --summary
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import TRUE_RADII, movers
from .danger import LANE_TRIM, MAXP, load_model, options, utility
from .data import final_third, load_passes
from .engine import Config
from .multistart import judge_all, read_done

SETUPS = ('lane_block', 'lane_block2')
_M = None


def _init():
    global _M
    _M = load_model()


def shares(att, de, args):
    """Index in att and share of the danger of every candidate receiver, largest first."""
    def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V = args
    o_idx = np.empty(MAXP, dtype=np.int64); o_lp = np.empty(MAXP); o_p = np.empty(MAXP); o_V = np.empty(MAXP); o_d = np.empty(MAXP); o_fwd = np.empty(MAXP)
    n = options(att, de, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, o_idx, o_lp, o_p, o_V, o_d, o_fwd)
    if n == 0:
        return []
    u = np.array([utility(cf, o_lp[k], o_V[k], o_d[k], o_fwd[k]) for k in range(n)])
    w = np.exp(u - u.max()); w /= w.sum()
    c = w * o_p[:n] * o_V[:n]
    order = np.argsort(-c, kind='mergesort')
    return [(int(o_idx[k]), float(c[k])) for k in order]


def lane_point(bx, by, tx, ty, px, py):
    """The point of the counted stretch of the pass line nearest to (px, py), and the distance to it (the whole line when the pass
    is too short for the trimmed stretch)."""
    L = math.hypot(tx - bx, ty - by)
    if L == 0:
        return bx, by, math.hypot(px - bx, py - by)
    ux, uy = (tx - bx) / L, (ty - by) / L
    lo, hi = (LANE_TRIM, L - LANE_TRIM) if L - LANE_TRIM > LANE_TRIM else (0.0, L)
    s = min(max((px - bx) * ux + (py - by) * uy, lo), hi)
    qx, qy = bx + ux * s, by + uy * s
    return qx, qy, math.hypot(px - qx, py - qy)


def clamp(x, y, cx, cy, r):
    dx, dy = x - cx, y - cy; d = math.hypot(dx, dy)
    return (x, y) if d <= r else (cx + dx / d * r, cy + dy / d * r)


def one(arg):
    r, e = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    bx, by = sc.bx, sc.by
    act = de[dfn, :2].copy()
    top = shares(att, de, args)
    assert abs(sum(c for _, c in top) - e['D0']) < 1e-9   # the shares add up to the danger with the attack still
    out = dict(match=e['match'], event_id=e['event_id'], top=[[int(sc.att_ids[k]), c] for k, c in top[:2]])
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    for name, n_lanes in (('lane_block', 1), ('lane_block2', 2)):
        pos, used, moves = act.copy(), set(), []
        for k, _ in top[:n_lanes]:
            tx, ty = att[k, 0], att[k, 1]
            best = None
            for q in range(len(dfn)):
                if q in used:
                    continue
                qx, qy, d = lane_point(bx, by, tx, ty, act[q, 0], act[q, 1])
                if best is None or d < best[3]:
                    best = (q, qx, qy, d)
            if best is None:
                break
            q, qx, qy, d0 = best
            used.add(q)
            pos[q] = clamp(qx, qy, dcx[q], dcy[q], cfg.rad)
            moves.append(dict(defender=int(sc.def_ids[dfn[q]]), receiver=int(sc.att_ids[k]), lane_gap_m=d0,
                              lane_gap_after_m=lane_point(bx, by, tx, ty, pos[q][0], pos[q][1])[2], move_m=float(math.hypot(*(pos[q] - act[q])))))
        de[dfn, :2] = pos
        out[name] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        de[dfn, :2] = act
        out[name + '_moves'] = moves
    return out


def summary(R):
    rows = list(read_done(R / 'robust' / 'naive_setups' / 'lane_block.jsonl').values())
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    keys = ['D' if r == 0 else f'{r:g}' for r in TRUE_RADII]
    s = dict(n_passes=len(rows), complete=len(rows) == len(eng),
             move_m={n: float(np.mean([m['move_m'] for q in rows for m in q[n + '_moves']])) for n in SETUPS},
             lane_gap_m={n: float(np.mean([m['lane_gap_m'] for q in rows for m in q[n + '_moves']])) for n in SETUPS},
             lane_gap_after_m={n: float(np.mean([m['lane_gap_after_m'] for q in rows for m in q[n + '_moves']])) for n in SETUPS},
             on_lane_share={n: float(np.mean([m['lane_gap_after_m'] < 0.05 for q in rows for m in q[n + '_moves']])) for n in SETUPS})
    for j, key in enumerate(keys):
        X = {p: np.array([eng[(q['match'], q['event_id'])]['by_radius'][p][j] for q in rows]) for p in ('stay', 'S', 'R', 'Ua')}
        for n in SETUPS:
            X[n] = np.array([q[n][j] for q in rows])
        b = {p: float(X[p].mean()) for p in X}
        for p in ('S', 'R', 'Ua') + SETUPS:
            b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
            b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        s[key] = b
    (R / 'robust' / 'naive_setups' / 'lane_block_summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--summary', action='store_true', help='only rebuild the summary from the passes written so far')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'naive_setups'; out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
        eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        fout = out / 'lane_block.jsonl'; done = set(read_done(fout))
        left = [e for e in eng if (e['match'], e['event_id']) not in done]
        print(f'{len(eng)} passes ({len(eng) - len(left)} already done), {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, (passes[(e['match'], e['event_id'])], e)) for e in left]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                if n % 100 == 0 or n == len(left):
                    el = time.time() - t0
                    print(f'  {n}/{len(left)} passes  {el:.0f} s, about {el / n * (len(left) - n):.0f} s left', flush=True)
    s = summary(R)
    print(json.dumps({k: v for k, v in s.items() if k in ('n_passes', 'complete', 'move_m', 'on_lane_share', '3.5', '0.875')}, indent=1))


if __name__ == '__main__':
    main()
