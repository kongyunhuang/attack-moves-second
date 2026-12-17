"""
seed_check.py, the robust plan searched again with every draw of real movement changed, against the published draws
============================
The planning and test draws of each pass are fixed by its place in params/draw_order.json (seeds 101000 and 1000 plus the place).
ACUP_SEED_OFFSET adds the same number to both seeds. Here the plan made for real movement and the robust plan (lam 0.5) were searched
again from scratch with ACUP_SEED_OFFSET=500000 on the one-in-five sample (682 passes, place divisible by 5), in a copy of the results
folder that holds passes.jsonl and engine/, and judged as everywhere. This module compares the two sets of draws on the same passes:
the mean danger under each set's own test draws (staying put, S, the static plan with the receivers at the centres of their runs
S_c, the reaction-only plan, the plan made for real movement E and the robust plan), the robust plan's gap to S_c and the matches
where it is below S_c, its gain over S after the reaction at the six radii and its share worse than staying put, where its search
started, and on how many passes the two sets of draws give the same robust spots.

Input   <new>/robust/expected_plan/per_pass.jsonl and <new>/robust/blend_plan/per_pass_lam0.5.jsonl (new draws), the same files and
        engine/engine_passes.jsonl in <published>
Output  <new>/summary.json; prints the table

Usage
  (in a copy C of results with passes.jsonl and engine/)
  ACUP_SEED_OFFSET=500000 PYTHONPATH=src python -u -m acup.expected_plan --results C --workers 11
  ACUP_SEED_OFFSET=500000 PYTHONPATH=src python -u -m acup.blend_plan --results C --lam 0.5 --workers 11
  PYTHONPATH=src python -m acup.seed_check --new results/robust/seed_check --published results
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .converged import TRUE_RADII


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', default='results/robust/seed_check'); ap.add_argument('--published', default='results')
    a = ap.parse_args()
    NEW, OLD = Path(a.new), Path(a.published)
    key = lambda q: (q['match'], q['event_id'])   # noqa: E731
    load = lambda p: {key(q): q for q in map(json.loads, open(p))}   # noqa: E731
    eng = load(OLD / 'engine' / 'engine_passes.jsonl')
    bn, en = load(NEW / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'), load(NEW / 'robust' / 'expected_plan' / 'per_pass.jsonl')
    bo, eo = load(OLD / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'), load(OLD / 'robust' / 'expected_plan' / 'per_pass.jsonl')
    ks = sorted(bn, key=lambda k: bn[k]['index'])
    assert all(bn[k]['index'] == bo[k]['index'] and bn[k]['index'] % 5 == 0 and k in en for k in ks), 'not the one-in-five sample of the published run'
    match = np.array([k[0] for k in ks]); ms = sorted(set(match.tolist()))
    out = dict(n_passes=len(ks), seed_offset=500000, radii=list(TRUE_RADII))
    for lab, B, E in (('published', bo, eo), ('new_draws', bn, en)):
        T = {p: np.array([E[k]['test'][p] for k in ks]) for p in ('stay', 'S', 'S_c', 'Ua', 'E')}
        T['robust'] = np.array([B[k]['test'] for k in ks])
        st = np.array([eng[k]['by_radius']['stay'] for k in ks]); S = np.array([eng[k]['by_radius']['S'] for k in ks]); X = np.array([B[k]['by_radius'] for k in ks])
        out[lab] = dict(test={p: float(v.mean()) for p, v in T.items()}, robust_minus_S_c_pp=float((T['robust'] - T['S_c']).mean() * 100),
                        matches_robust_below_S_c=int(sum(T['robust'][match == m].mean() < T['S_c'][match == m].mean() for m in ms)), n_matches=len(ms),
                        robust_over_S={f'{r:g}': float((st[:, j] - X[:, j]).mean() / (st[:, j] - S[:, j]).mean() - 1) for j, r in enumerate(TRUE_RADII)},
                        robust_worse={f'{r:g}': float(np.mean(X[:, j] - st[:, j] > 1e-9)) for j, r in enumerate(TRUE_RADII)},
                        robust_worse_1pp={f'{r:g}': float(np.mean(X[:, j] - st[:, j] >= 0.01 - 1e-12)) for j, r in enumerate(TRUE_RADII)},
                        start={w: sum(B[k]['start'] == w for k in ks) for w in ('stay', 'Ua', 'E')})
    out['same_robust_spots'] = int(sum(np.allclose(bn[k]['spots'], bo[k]['spots'], atol=1e-9) for k in ks))
    p, n = out['published'], out['new_draws']
    print(f"{len(ks)} passes (one in five), published draws against new draws (ACUP_SEED_OFFSET=500000)")
    print('mean danger under the test draws (%)  ' + '  '.join(f"{q} {100 * p['test'][q]:.2f} / {100 * n['test'][q]:.2f}" for q in p['test']))
    print(f"robust minus S_c under the test draws  {p['robust_minus_S_c_pp']:+.3f} / {n['robust_minus_S_c_pp']:+.3f} points; matches below S_c "
          f"{p['matches_robust_below_S_c']} / {n['matches_robust_below_S_c']} of {len(ms)}")
    for r in ('0.875', '1.75', '3.5', '5.25'):
        print(f"{r} m  robust over S {100 * p['robust_over_S'][r]:.1f}% / {100 * n['robust_over_S'][r]:.1f}%;  worse than staying put "
              f"{100 * p['robust_worse'][r]:.2f}% / {100 * n['robust_worse'][r]:.2f}% (by a point {100 * p['robust_worse_1pp'][r]:.2f}% / {100 * n['robust_worse_1pp'][r]:.2f}%)")
    print(f"starts {p['start']} / {n['start']}; passes whose robust spots are the same under both draws {out['same_robust_spots']}")
    (NEW / 'summary.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
