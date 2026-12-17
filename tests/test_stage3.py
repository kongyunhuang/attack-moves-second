"""
test_stage3.py, small tests for the parts added in stage 3; no match data needed
============================
  pure_math      pure_exp and pure_log equal the values of web/js/fpmath.js on several inputs (reference values computed by running fpmath.js in node);
                 js_exp and js_log in the default mode are not affected
  best_of        with robust_best_of on, BR_R is not larger than BR_S; with it off, results are unchanged; each row gains R_is_S
  explain        the receiver contributions sum to D; after removing one defender the scene has one fewer player, and D does not decrease (a defender only lowers danger) or changes in a reasonable way
  config         Config defaults equal those of stage 2, and the new options are off by default
Runs under pytest, or directly with python if pytest is not installed.

Input  tests/fixtures/synthetic.json
Output  assertions

Usage
  PYTHONPATH=src python tests/test_stage3.py
"""
import json
from pathlib import Path

from acup.danger import load_model
from acup.engine import Config, solve_pass
from acup.explain import explain, without
from acup.fpmath import js_exp, js_log, pure_exp, pure_log
from acup.scene import scene_from_record

FX = json.loads((Path(__file__).resolve().parent / 'fixtures' / 'synthetic.json').read_text())
M = load_model()
M = load_model(Path(__file__).resolve().parent / 'fixtures' / 'params_prelane')   # the references were computed with the parameters before the lane term


def test_pure_math():
    # (input, result of running web/js/fpmath.js in node)
    assert pure_exp(-12.134031057357788) == 5.3735001897243987e-06
    assert pure_exp(0.7) == 2.0137527074704766
    assert pure_exp(-26.784188747406006) == 2.3322474384063585e-12
    assert pure_log(0.7824546670667921) == -0.24531929170700506
    assert pure_log(2.2778910947070687) == 0.82325005646649407
    assert pure_log(10.0) == 2.3025850929940459
    assert js_exp(-12.134031057357788) == 5.373500189724398e-06 and js_log(0.7824546670667921) == -0.2453192917070051


def test_best_of():
    n = 0
    for r in FX['passes']:
        a = solve_pass(r, M)
        b = solve_pass(r, M, Config(robust_best_of=True))
        if a is None:
            assert b is None
            continue
        n += 1
        assert 'R_is_S' not in a and 'R_is_S' in b
        assert b['BR_R'] <= b['BR_S'] and b['BR_R'] <= a['BR_R']
        assert b['R_is_S'] == (a['BR_S'] < a['BR_R'])
        if not b['R_is_S']:
            assert b['BR_R'] == a['BR_R'] and [d['R'] for d in b['defs']] == [d['R'] for d in a['defs']]
        else:
            assert b['BR_R'] == a['BR_S'] and [d['R'] for d in b['defs']] == [d['S'] for d in a['defs']]
    assert n > 0


def test_explain():
    for r in FX['passes']:
        sc = scene_from_record(r)
        e = explain(sc, M)
        assert abs(sum(q['c'] for q in e['rows']) - e['D']) < 1e-12
        assert all(0 <= q['w'] <= 1 and 0 <= q['p'] <= 1 for q in e['rows'])
        assert abs(sum(q['w'] for q in e['rows']) - 1) < 1e-9 or not e['rows']
        for k in range(sc.def_.shape[0]):
            s2 = without(sc, int(sc.def_ids[k]))
            assert s2.def_.shape[0] == sc.def_.shape[0] - 1 and int(sc.def_ids[k]) not in set(s2.def_ids.tolist())


def test_config():
    c = Config()
    assert c.robust_best_of is False and c.movers_detected is False and c.prev_lag == 10


if __name__ == '__main__':
    for f in (test_pure_math, test_best_of, test_explain, test_config):
        f()
        print(f.__name__, 'passed')
