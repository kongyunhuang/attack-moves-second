"""
test_engine.py, regression tests that need no match data; the engine must match the original JavaScript bit for bit
============================
Uses the 30 synthetic scenes in tests/fixtures/synthetic.json and the reference values computed by JavaScript at the time.
  fpmath    inputs where the system libm differs from V8 in the last digit; acup.fpmath must return the V8 value
  options   expected danger D for each scene, and success rate, threat etc. of each candidate receiver
  c1c       joint rollout for six scenes: D0, BR0, D_S, BR_S, BR_R, plus S, R and the reaction positions
Runs under pytest, or directly with python if pytest is not installed.

Input  tests/fixtures/synthetic.json
Output  assertions

Usage
  PYTHONPATH=src python tests/test_engine.py
"""
import json
from pathlib import Path

import numpy as np

from acup.danger import MAXP, danger, load_model, options
from acup.engine import solve_pass
from acup.fpmath import js_exp, js_hypot, js_log
from acup.scene import scene_from_record

FX = json.loads((Path(__file__).resolve().parent / 'fixtures' / 'synthetic.json').read_text())
M = load_model()
M = load_model(Path(__file__).resolve().parent / 'fixtures' / 'params_prelane')   # the references were computed with the parameters before the lane term


def test_fpmath():
    # (input, V8 result); the system libm differs in the last digit for these
    assert js_exp(-12.134031057357788) == 5.373500189724398e-06
    assert js_exp(-26.784188747406006) == 2.332247438406359e-12
    assert js_log(0.7824546670667921) == -0.2453192917070051
    assert js_log(2.2778910947070687) == 0.8232500564664942
    assert js_hypot(3.0, 4.0) == 5.0


def test_options():
    for r, j in zip(FX['passes'], FX['js_options']):
        sc = scene_from_record(r)
        o = [np.empty(MAXP, dtype=np.int64)] + [np.empty(MAXP) for _ in range(5)]
        args = (sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
        n = options(*args, *o)
        assert danger(*args) == j['D'], r['event_id']
        assert n == len(j['o'])
        for k, q in enumerate(j['o']):
            assert int(sc.att_ids[o[0][k]]) == q[0]
            assert [float(o[c][k]) for c in range(1, 6)] == q[1:], (r['event_id'], q[0])


def test_c1c():
    for j in FX['js_c1c']:
        p = solve_pass(FX['passes'][j['idx']], M)
        if j.get('skipped'):
            assert p is None
            continue
        for k in ('D0', 'BR0', 'D_S', 'BR_S', 'BR_R'):
            assert p[k] == j[k], (j['idx'], k)
        assert [d['id'] for d in p['defs']] == j['def_ids']
        assert [d['id'] for d in p['recs']] == j['att_ids']
        for k in ('c', 'act', 'S', 'R'):
            assert [d[k] for d in p['defs']] == [[float(v) for v in a] for a in j[k]], (j['idx'], k)
        assert [d['BR0'] for d in p['recs']] == [[float(v) for v in a] for a in j['BR0_pos']]


if __name__ == '__main__':
    for f in (test_fpmath, test_options, test_c1c):
        f()
        print(f.__name__, 'passed')
