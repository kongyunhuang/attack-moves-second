"""
real_lane.py, in the real matches, is a pass followed by a shot more often when the main threat's lane is open at the release
============================
A check on what happened, defined before looking at the outcome and run as
defined. For every analysed pass (results/engine), the main threat is the receiver acup.mechanisms names (the largest share of
the danger after the reaction to staying put, results/mechanisms/features.jsonl, main). His run is where his last second of movement
was taking him (acup.reach.centres, his position one second before release plus his velocity then). The exposure is how far the
nearest outfield defender stands from the line from the ball to that point, with the defence where it stood at the release, measured
by the model's own lane function (acup.danger.lane_dist_mid, 2 m left out at each end, capped at 4 m) given the outfield defenders
only, and again with no end left out (the plain distance to the segment, the same cap). A pass is exposed at a threshold when the
exposure is at least 1, 2 or 3 m. The outcome is lead_to_shot (the possession ended in a shot), as in acup.shotcheck and
acup.real_linebreak. The comparison is the other passes in the same of nine cells of the ball's place (acup.real_linebreak.cell),
weighted to the exposed passes' cells, with an interval from resampling the 20 matches 2,000 times (seed 7, as acup.real_linebreak).
Two logistic models of lead_to_shot, the nine cells alone and the nine cells plus the exposure (continuous, the trimmed one), each
fitted with every match left out in turn (acup.shotcheck.lomo), give an AUC each. The rule fixed beforehand: the exposure is borne out
only if the three thresholds point the same way and none of their intervals holds 0.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/mechanisms/features.jsonl
Output  results/robust/real_lane/summary.json, which acup.evidence reads into numbers.json (keys real_lane.*)

Usage
  PYTHONPATH=src python -m acup.real_lane --results results
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .danger import LANE_CAP, lane_dist_mid
from .reach import centres
from .real_linebreak import cell, estimate
from .scene import scene_from_record
from .shotcheck import auc, lomo

THRESHOLDS = (1.0, 2.0, 3.0)
N_BOOT = 2000


def seg_dist_capped(bx, by, tx, ty, de, cap=LANE_CAP):
    """The nearest of the defenders to the segment from the ball to (tx, ty), no end left out, capped."""
    dx, dy = tx - bx, ty - by
    L2 = dx * dx + dy * dy
    best = cap
    for px, py in de:
        t = 0.0 if L2 == 0 else min(max(((px - bx) * dx + (py - by) * dy) / L2, 0.0), 1.0)
        best = min(best, math.hypot(px - bx - t * dx, py - by - t * dy))
    return best


def collect(R):
    passes = {(r['match'], r['event_id']): r for r in map(json.loads, open(R / 'passes.jsonl'))}
    main = {(q['match'], q['event_id']): q['main'] for q in map(json.loads, open(R / 'mechanisms' / 'features.jsonl'))}
    rows, left = [], defaultdict(int)
    for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl')):
        k = (e['match'], e['event_id']); r = passes[k]; m = main.get(k)
        if m is None:
            left['no_main_threat'] += 1; continue
        sc = scene_from_record(r)
        ia = [j for j, i in enumerate(sc.att_ids) if int(i) == int(m)]
        if not ia or int(m) not in sc.prev:
            left['no_state_a_second_before'] += 1; continue
        cx, cy = centres(sc.att_ids[ia], sc.att[ia], sc.prev, 1.0)
        out_de = sc.def_[~sc.def_gk]
        trim = float(lane_dist_mid(sc.bx, sc.by, float(cx[0]), float(cy[0]), out_de))
        full = seg_dist_capped(sc.bx, sc.by, float(cx[0]), float(cy[0]), [(d[0], d[1]) for d in out_de])
        rows.append(dict(m=e['match'], c=cell(r), shot=int(r['lead_to_shot']), trim=trim, full=full))
    return rows, dict(left)


def compare(rows, key, t):
    xs = [dict(x, f=x[key] >= t) for x in rows]
    ms = sorted({x['m'] for x in xs}); bym = defaultdict(list)
    for x in xs:
        bym[x['m']].append(x)
    d, rate, n = estimate(xs)
    rng = random.Random(7); bs = []
    for _ in range(N_BOOT):
        v = estimate([x for m in (rng.choice(ms) for _ in ms) for x in bym[m]])[0]
        if v is not None:
            bs.append(v)
    bs.sort()
    other = [x for x in xs if not x['f']]
    return dict(threshold_m=t, n_exposed=int(sum(x['f'] for x in xs)), n_other=len(other), shot_rate_exposed=rate,
                shot_rate_other=float(np.mean([x['shot'] for x in other])) if other else None, diff=d,
                diff_ci=[bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]] if bs else None, n_cells_weighted=n)


def models(rows):
    y = np.array([x['shot'] for x in rows], float); m = np.array([x['m'] for x in rows], float)
    C = np.zeros((len(rows), 8))
    for i, x in enumerate(rows):
        if x['c'] > 0:
            C[i, x['c'] - 1] = 1.0
    out = dict(auc_cells=auc(lomo(C, y, m), y))
    for key in ('trim', 'full'):
        X = np.column_stack([C, [x[key] for x in rows]])
        out[f'auc_cells_plus_{key}'] = auc(lomo(X, y, m), y)
    return out


def summarise(rows, left):
    s = dict(n_passes=len(rows), left_out=left, thresholds_m=list(THRESHOLDS), shot_rate_all=float(np.mean([x['shot'] for x in rows])),
             exposure_median_m=dict(trim=float(np.median([x['trim'] for x in rows])), full=float(np.median([x['full'] for x in rows]))))
    for key in ('trim', 'full'):
        res = {f'{t:g}': compare(rows, key, t) for t in THRESHOLDS}
        signs = {np.sign(v['diff']) for v in res.values() if v['diff'] is not None}
        excl0 = all(v['diff_ci'] is not None and (v['diff_ci'][0] > 0 or v['diff_ci'][1] < 0) for v in res.values())
        s[key] = dict(by_threshold=res, same_direction=len(signs) == 1, intervals_exclude_0=excl0, borne_out=bool(len(signs) == 1 and excl0))
    s['models'] = models(rows)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'real_lane'
    if not (R / 'mechanisms' / 'features.jsonl').exists():
        print('real_lane left out, no results/mechanisms/features.jsonl'); return
    out.mkdir(parents=True, exist_ok=True)
    rows, left = collect(R)
    s = summarise(rows, left)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
