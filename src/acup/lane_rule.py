"""
lane_rule.py, the pass success model's lane term in the real passes, in numbers a coach can read
============================
For every attacking-third pass (acup.data.final_third, 3,418 passes), the nearest defender's distance to the line of the pass, with
2 m left out at each end and capped at 4 m (acup.fit.lane_mid_features, the model's own lane feature). Two readings, each with every
match left out in turn (fitted on 19 matches, predicting the 20th) and the control grid fixed at the set the full fit chose
(results/fit/full/calibration_metrics.json).
  model  the success model with the lane term (acup.fit.calibrate_lane); every pass predicted with the lane set to 0.5 m and to
         4 m (open), the mean difference in points, and the lane coefficient over the 20 fits
  data   the real success of passes with a defender within 1 m of the line against passes whose line is open (at the 4 m cap),
         inside tenths of the prediction of the model without the lane term (acup.fit.calibrate, also left out by match), weighted
         by the on-the-line passes of each tenth, with an interval from resampling the 20 matches 2,000 times (seed 7). Two
         sensitivities, the line taken at 0.5 m and at 1.5 m (against the same open passes), and each tenth weighted by the
         harmonic mean of its two counts. Every reading uses the same resampled matches.
Defenders do not stand at random, so the data reading is an association, not the effect of moving a defender onto the line.

Input   results/passes.jsonl, results/fit/scores_target.f32, results/fit/full/calibration_metrics.json
Output  results/robust/lane_rule/summary.json, which acup.evidence reads into numbers.json (keys lane_rule.*)

Usage
  PYTHONPATH=src python -m acup.lane_rule --results results
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .data import final_third, load_passes
from .fit import GRID, calibrate, calibrate_lane, lane_mid_features, success_predict

OPEN = 4.0               # the lane feature's cap, a line with no defender within 4 m
LANE_ON = 0.5            # the model reading's "defender on the line"
MAIN_T = 1.0             # the data reading's line, a defender within 1 m
SENS_T = (0.5, 1.5)      # the two other lines of the data reading
SEED, N_BOOT, TENTHS = 7, 2000, 10


def tenths(p, mask):
    """Tenth (0 to 9) of every pass's prediction, the edges taken over the passes in mask."""
    edges = np.quantile(p[mask], np.linspace(0, 1, TENTHS + 1)); edges[-1] += 1e-9
    return np.clip(np.searchsorted(edges, p, side='right') - 1, 0, TENTHS - 1)


def counts(y, grp, dec, mt, ids):
    """Passes and successes of a group, per match (rows, in the order of ids) and per tenth (columns)."""
    n = np.zeros((len(ids), TENTHS)); s = np.zeros((len(ids), TENTHS)); row = {m: k for k, m in enumerate(ids)}
    for i in np.where(grp)[0]:
        n[row[mt[i]], dec[i]] += 1; s[row[mt[i]], dec[i]] += y[i]
    return n, s


def strat_diff(n_on, s_on, n_op, s_op, w, harmonic=False):
    """Open minus on-the-line success in points, over the tenths that hold both groups, for matches taken w times each."""
    No, So, Np, Sp = w @ n_on, w @ s_on, w @ n_op, w @ s_op
    ok = (No > 0) & (Np > 0)
    if not ok.any():
        return float('nan')
    wt = (No * Np / (No + Np))[ok] if harmonic else No[ok]   # the harmonic mean of the two counts, up to a factor of 2
    return float(np.sum(wt * (Sp[ok] / Np[ok] - So[ok] / No[ok])) / np.sum(wt) * 100)


def main(argv=None):
    ap = argparse.ArgumentParser(description='The pass success model\'s lane term in the real passes')
    ap.add_argument('--results', default='results')
    a = ap.parse_args(argv)
    R = Path(a.results); t0 = time.time()
    recs = load_passes(R / 'passes.jsonl')
    S = np.fromfile(R / 'fit' / 'scores_target.f32', dtype=np.float32).reshape(len(GRID), len(recs)).astype(float)
    g_full = json.loads((R / 'fit' / 'full' / 'calibration_metrics.json').read_text())['grid_index']
    y = np.array([r['y'] for r in recs], dtype=float); dist = np.array([r['dist'] for r in recs], dtype=float)
    mt = np.array([r['match'] for r in recs]); ft = {(r['match'], r['event_id']) for r in final_third(recs)}
    F = np.array([(r['match'], r['event_id']) in ft for r in recs])
    lane = lane_mid_features(recs)
    print(f'{len(recs)} passes, {F.sum()} in the attacking third, lane distances in {time.time() - t0:.0f} s', flush=True)
    ids = sorted(set(mt.tolist()))
    p_on, p_open, p_nolane = (np.full(len(recs), np.nan) for _ in range(3)); coefs = []
    for k, m in enumerate(ids):   # each match predicted by the fits on the other 19, the control grid fixed at the full fit's set
        tr = np.where(mt != m)[0]; te = np.where(mt == m)[0]
        c1, g1 = calibrate_lane(S, y, dist, lane, tr, g=g_full)
        c0, g0 = calibrate(S, y, dist, tr, g=g_full)
        coefs.append(c1['lane_coef'])
        p_on[te] = success_predict(c1, S[g1, te], dist[te], np.full(len(te), LANE_ON))
        p_open[te] = success_predict(c1, S[g1, te], dist[te], np.full(len(te), OPEN))
        p_nolane[te] = success_predict(c0, S[g0, te], dist[te])
    print(f'20 fits done, {time.time() - t0:.0f} s', flush=True)
    model = dict(lane_on_m=LANE_ON, lane_open_m=OPEN, lane_coef_mean=float(np.mean(coefs)), lane_coef_min=float(np.min(coefs)), lane_coef_max=float(np.max(coefs)),
                 p_on_mean=float(p_on[F].mean()), p_open_mean=float(p_open[F].mean()), diff_pp=float((p_open[F] - p_on[F]).mean() * 100))

    dec = tenths(p_nolane, F)
    op = F & (lane >= OPEN - 1e-9)
    n_op, s_op = counts(y, op, dec, mt, ids)
    # the resampled matches, drawn once and shared by every reading (the same draws as the first script: random.Random(7), 20 choices each time)
    rng = random.Random(SEED); W = np.zeros((N_BOOT, len(ids))); col = {m: k for k, m in enumerate(ids)}
    for b in range(N_BOOT):
        for m in (rng.choice(ids) for _ in ids):
            W[b, col[m]] += 1
    one = np.ones(len(ids))
    readings = {'main': (MAIN_T, False), 'threshold_0_5': (SENS_T[0], False), 'threshold_1_5': (SENS_T[1], False), 'harmonic': (MAIN_T, True)}
    data = dict(seed=SEED, n_boot=N_BOOT, n_open=int(op.sum()), raw_open=float(y[op].mean()))
    for key, (t, harm) in readings.items():
        on = F & (lane < t)
        n_on, s_on = counts(y, on, dec, mt, ids)
        boots = np.array([strat_diff(n_on, s_on, n_op, s_op, W[b], harm) for b in range(N_BOOT)])
        No, Np = n_on.sum(0), n_op.sum(0)
        rate_on = np.where(No > 0, s_on.sum(0) / np.maximum(No, 1), np.nan); rate_op = np.where(Np > 0, s_op.sum(0) / np.maximum(Np, 1), np.nan)
        both = (No > 0) & (Np > 0)
        data[key] = dict(threshold_m=t, weights='harmonic mean of the two counts' if harm else 'on-the-line passes', n_on=int(on.sum()), raw_on=float(y[on].mean()),
                         diff_pp=strat_diff(n_on, s_on, n_op, s_op, one, harm), ci95_pp=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                         tenths_with_both=int(both.sum()), tenths_on_lower=int(np.sum(rate_on[both] < rate_op[both])),
                         by_tenth={str(d): dict(n_on=int(No[d]), n_open=int(Np[d]), rate_on=None if No[d] == 0 else float(rate_on[d]),
                                                rate_open=None if Np[d] == 0 else float(rate_op[d])) for d in range(TENTHS)})
        print(f"{key:14s} line within {t} m, {data[key]['n_on']} on the line against {data['n_open']} open, open minus on the line {data[key]['diff_pp']:.1f} points "
              f"[{data[key]['ci95_pp'][0]:.1f}, {data[key]['ci95_pp'][1]:.1f}], on the line lower in {data[key]['tenths_on_lower']} of {data[key]['tenths_with_both']} tenths", flush=True)
    res = dict(grid_index=g_full, n_attacking_third=int(F.sum()), model=model, data=data)
    out = R / 'robust' / 'lane_rule'; out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(f"model, lane at {LANE_ON} m against {OPEN} m, {100 * model['p_on_mean']:.1f}% against {100 * model['p_open_mean']:.1f}%, {model['diff_pp']:.1f} points; "
          f"coefficient {model['lane_coef_min']:.3f} to {model['lane_coef_max']:.3f}")
    print(f'written {out / "summary.json"}, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
