"""
test_lane.py, tests for the lane term of the pass success probability; no match data needed
============================
  geometry   acup.danger.lane_dist on hand-made cases: a defender on the line, one beside it, one beyond the trimmed end, a pass
             shorter than the trim, and the cap
  zero       with lane coefficient 0 the danger of every synthetic scene equals the model without the term, bit for bit
  parity     with a lane coefficient, the danger and every option of the synthetic scenes from web/js/engine.js (node, native math)
             equal the Python ones bit for bit (skipped when node is not installed)
Runs under pytest, or directly with python if pytest is not installed.

  *_mid      the same three for the lane distance with 2 m left out at each end (danger.lane_dist_mid, cf[9])
Input  tests/fixtures/synthetic.json, tests/fixtures/params_prelane/
Output  assertions

Usage
  PYTHONPATH=src python tests/test_lane.py
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from acup.danger import LANE_CAP, LANE_TRIM, MAXP, danger, lane_dist, load_model, options
from acup.scene import scene_from_record

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FX = json.loads((HERE / 'fixtures' / 'synthetic.json').read_text())
PRE = HERE / 'fixtures' / 'params_prelane'
KL = 0.55


def _de(*pts):
    return np.array([[x, y, 0.0, 0.0] for x, y in pts], dtype=np.float64)


def test_geometry():
    assert lane_dist(0.0, 0.0, 10.0, 0.0, _de((5.0, 0.0))) == 0.0                    # on the line
    assert lane_dist(0.0, 0.0, 10.0, 0.0, _de((5.0, 1.5))) == 1.5                    # beside it
    assert abs(lane_dist(0.0, 0.0, 10.0, 0.0, _de((9.0, 0.0))) - 1.0) < 1e-12        # beyond the trimmed end, distance to x = 8
    assert lane_dist(0.0, 0.0, 1.5, 0.0, _de((0.5, 0.0))) == LANE_CAP                # shorter than the trim, no segment
    assert lane_dist(0.0, 0.0, 10.0, 0.0, _de((5.0, 9.0))) == LANE_CAP               # far away, capped
    assert lane_dist(0.0, 0.0, 10.0, 0.0, _de((5.0, 9.0), (4.0, -0.5))) == 0.5       # the nearest defender counts
    assert LANE_TRIM == 2.0 and LANE_CAP == 4.0


def _model(kl):
    M = load_model(PRE)
    cf = M.cf.copy(); cf[8] = kl
    return M._replace(cf=cf)


def test_zero():
    M0, Mz = load_model(PRE), _model(0.0)
    for r in FX['passes']:
        sc = scene_from_record(r)
        a = (sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn)
        assert danger(*a, M0.prm, M0.cf, M0.xe, M0.ye, M0.V) == danger(*a, Mz.prm, Mz.cf, Mz.xe, Mz.ye, Mz.V)


def _py_options(M, r):
    sc = scene_from_record(r)
    a = (sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    o = [np.empty(MAXP, dtype=np.int64)] + [np.empty(MAXP) for _ in range(5)]
    n = options(*a, *o)
    return danger(*a), [[int(sc.att_ids[o[0][k]])] + [float(o[c][k]) for c in range(1, 6)] for k in range(n)]


def test_parity():
    if shutil.which('node') is None:
        print('  parity skipped, node not found')
        return
    M = _model(KL)
    cal = json.loads((PRE / 'calibration_metrics.json').read_text())['final_params']['target']
    model = dict(cal=dict(cal, lane_coef=KL), threat=json.loads((PRE / 'threat_surface.json').read_text()),
                 choice=json.loads((PRE / 'choice_model.json').read_text()))
    js = f"""
const ENGINE = require({json.dumps(str(ROOT / 'web' / 'js' / 'engine.js'))});
const model = {json.dumps(model)}, passes = {json.dumps(FX['passes'])};
const E = ENGINE.create(model, {{ math: 'native' }});
const out = passes.map(r => {{ const sc = E.scene(r), n = E.options(sc), o = [];
  for (let k = 0; k < n; k++) {{ const q = E.read(k); o.push([sc.aid[q[0]], q[1], q[2], q[3], q[4], q[5]]); }}
  return [E.danger(E.scene(r)), o]; }});
process.stdout.write(JSON.stringify(out));
"""
    res = json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True, check=True).stdout)
    n_lane = 0
    for r, (d_js, o_js) in zip(FX['passes'], res):
        d_py, o_py = _py_options(M, r)
        assert d_py == d_js, r['event_id']
        assert o_py == o_js, r['event_id']
        n_lane += sum(1 for q in o_py if q[1] != 0)
    assert n_lane > 0


def test_compiled_paths():
    """The danger computed through reply's compiled paths equals danger() for a model with the lane term (acup.cachecheck)."""
    from acup.cachecheck import check_compiled
    M = _model(KL)
    for r in FX['passes'][:5]:
        check_compiled(M, r)


# ---------- the lane distance with 2 m left out at each end (danger.lane_dist_mid, cf[9]) ----------
def test_geometry_mid():
    from acup.danger import lane_dist_mid
    assert lane_dist_mid(0.0, 0.0, 10.0, 0.0, _de((5.0, 0.0))) == 0.0                # on the line
    assert lane_dist_mid(0.0, 0.0, 10.0, 0.0, _de((5.0, 1.5))) == 1.5                # beside it
    assert abs(lane_dist_mid(0.0, 0.0, 10.0, 0.0, _de((0.5, 0.0))) - 1.5) < 1e-12    # pressing the passer, distance to x = 2
    assert abs(lane_dist_mid(0.0, 0.0, 10.0, 0.0, _de((9.0, 0.0))) - 1.0) < 1e-12    # beyond the trimmed end, distance to x = 8
    assert lane_dist_mid(0.0, 0.0, 3.9, 0.0, _de((2.0, 0.0))) == LANE_CAP            # shorter than both trims, no segment
    assert lane_dist_mid(0.0, 0.0, 10.0, 0.0, _de((5.0, 9.0), (4.0, -0.5))) == 0.5   # the nearest defender counts


def _model_mid(km):
    M = load_model(PRE)
    cf = M.cf.copy(); cf[9] = km
    return M._replace(cf=cf)


def test_parity_mid():
    if shutil.which('node') is None:
        print('  parity skipped, node not found')
        return
    M = _model_mid(KL)
    cal = json.loads((PRE / 'calibration_metrics.json').read_text())['final_params']['target']
    model = dict(cal=dict(cal, lane_mid_coef=KL), threat=json.loads((PRE / 'threat_surface.json').read_text()),
                 choice=json.loads((PRE / 'choice_model.json').read_text()))
    js = f"""
const ENGINE = require({json.dumps(str(ROOT / 'web' / 'js' / 'engine.js'))});
const model = {json.dumps(model)}, passes = {json.dumps(FX['passes'])};
const E = ENGINE.create(model, {{ math: 'native' }});
const out = passes.map(r => {{ const sc = E.scene(r), n = E.options(sc), o = [];
  for (let k = 0; k < n; k++) {{ const q = E.read(k); o.push([sc.aid[q[0]], q[1], q[2], q[3], q[4], q[5]]); }}
  return [E.danger(E.scene(r)), o]; }});
process.stdout.write(JSON.stringify(out));
"""
    res = json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True, check=True).stdout)
    M0 = load_model(PRE)
    n_diff = 0
    for r, (d_js, o_js) in zip(FX['passes'], res):
        d_py, o_py = _py_options(M, r)
        assert d_py == d_js, r['event_id']
        assert o_py == o_js, r['event_id']
        n_diff += d_py != _py_options(M0, r)[0]
    assert n_diff > 0


def test_compiled_paths_mid():
    from acup.cachecheck import check_compiled
    M = _model_mid(KL)
    for r in FX['passes'][:5]:
        check_compiled(M, r)


if __name__ == '__main__':
    for f in (test_geometry, test_zero, test_parity, test_compiled_paths):
        f()
        print(f'  {f.__name__} ok')
    for f in (test_geometry_mid, test_parity_mid, test_compiled_paths_mid):
        f()
        print(f'  {f.__name__} ok')
    print('test_lane all passed')
