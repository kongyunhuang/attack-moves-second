"""
test_databallpy_summary.py, the summary of acup.databallpy_run on drawn numbers, with no match data and without DataBallPy
============================
summarize takes, per set-up, the chance of a shot at the six radii and under the test draws for each pass, and gives the means, the
share of passes ending worse than staying put (more than 1e-9, and by a point or more) and the mean gap in points, with match
bootstrap intervals. On a small drawn table with known answers it checks those shares and gaps, that a gap of exactly one point
counts as a point, that a set-up equal to staying put is never worse, that the intervals hold the value, and that the result does not
depend on the order of the passes beyond summation order (acup.verify recomputes it from its table in that table's order).

Input  none
Output prints each check, exits non-zero on a failure

Usage
  python -u tests/test_databallpy_summary.py      (seconds; also collected by pytest)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from acup.databallpy_run import KEYS, summarize   # noqa: E402


def table():
    rng = np.random.default_rng(3)
    n = 12
    stay = rng.uniform(0.1, 0.5, size=(n, len(KEYS)))
    S = stay + 0.02                       # always worse, by two points
    B = stay.copy()                       # equal to staying put, never worse
    dbp = stay.copy()
    dbp[:4] += 0.01                       # exactly one point worse on four passes
    dbp[4:6] += 0.001                     # a tenth of a point worse on two
    dbp[6:] -= 0.005                      # better on the rest
    match = np.repeat([1, 2, 3], 4)
    return match, dict(stay=stay, S=S, B=B, dbp=dbp)


def test_summary():
    match, X = table()
    out = summarize(match, X)
    assert out['n_passes'] == 12 and out['n_matches'] == 3
    for key in [k[1:] for k in KEYS if k != 'test']:
        e = out['radii'][key]
        assert e['S_worse'] == 1.0 and e['S_worse_1pp'] == 1.0 and abs(e['S_minus_stay_pp'] - 2.0) < 1e-9
        assert e['B_worse'] == 0.0 and e['B_worse_1pp'] == 0.0 and e['B_minus_stay_pp'] == 0.0
        assert abs(e['dbp_worse'] - 6 / 12) < 1e-12 and abs(e['dbp_worse_1pp'] - 4 / 12) < 1e-12
        for p in ('S', 'B', 'dbp'):
            lo, hi = e[p + '_worse_ci']
            assert lo - 1e-12 <= e[p + '_worse'] <= hi + 1e-12 or lo == hi
    assert abs(out['real_movement']['dbp_worse_1pp'] - 4 / 12) < 1e-12
    print('summary shares, gaps and intervals as drawn')


def test_order():
    match, X = table()
    perm = np.random.default_rng(5).permutation(len(match))
    a = summarize(match, X)
    b = summarize(match[perm], {k: v[perm] for k, v in X.items()})
    for key in a['radii']:
        for k, v in a['radii'][key].items():
            w = b['radii'][key][k]
            assert np.allclose(v, w, atol=1e-12), (key, k, v, w)
    print('the same summary in another order of the passes')


if __name__ == '__main__':
    test_summary()
    test_order()
    print('all passed')
