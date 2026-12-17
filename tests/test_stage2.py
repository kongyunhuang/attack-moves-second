"""
test_stage2.py, small tests for the parts added in stage 2; no match data needed
============================
  fixed      acup.fit._fixed rounds like JavaScript toFixed (reference values computed with node v25.3.0)
  disc       acup.movement.disc_share_R: boundaries, symmetry, and agreement with a Monte Carlo estimate
  closer     counts 0.5 when the distances to R and to S are equal; a last-digit difference does not matter; tie_tol=0 goes back to strict less-than
  defaults   engine.Config defaults equal those of stage 1, and the new options are off by default
  variants   the reachable-disc settings in acup.robust; T = 1, a = 7 give back the default radius and step
Runs under pytest, or directly with python if pytest is not installed.

Input  none
Output  assertions

Usage
  PYTHONPATH=src python tests/test_stage2.py
"""
import numpy as np

from acup.engine import Config
from acup.fit import _fixed
from acup.movement import disc_share_R
from acup.robust import VARIANTS, _reach
from acup.summarize import closer


def test_fixed():
    # (x, digits, result of +x.toFixed(digits) in node)
    for x, d, ref in [(1.005, 2, 1.0), (12.125, 2, 12.13), (-12.125, 2, -12.13), (0.5, 0, 1.0), (2.5, 0, 3.0), (-2.5, 0, -3.0),
                      (0.12345, 4, 0.1235), (-0.00005, 4, -0.0001), (3.14159265, 4, 3.1416)]:
        assert _fixed(x, d) == ref, (x, d, _fixed(x, d), ref)


def test_disc():
    S, R = np.array([0.0, 0.0]), np.array([2.0, 0.0])
    assert disc_share_R(np.array([1.0, 0.0]), 3.5, S, R) == 0.5
    assert disc_share_R(np.array([5.0, 0.0]), 3.5, S, R) == 1.0
    assert disc_share_R(np.array([-3.0, 0.0]), 3.5, S, R) == 0.0
    c = np.array([0.3, 1.0])
    assert abs(disc_share_R(c, 3.5, S, R) + disc_share_R(c, 3.5, R, S) - 1) < 1e-12
    rng = np.random.default_rng(0)
    p = rng.uniform(-3.5, 3.5, (400000, 2)); p = p[(p ** 2).sum(1) <= 3.5 ** 2] + c
    mc = np.mean(np.linalg.norm(p - R, axis=1) < np.linalg.norm(p - S, axis=1))
    assert abs(mc - disc_share_R(c, 3.5, S, R)) < 0.003


def test_closer():
    assert closer(1.0, 2.0) == 1.0 and closer(2.0, 1.0) == 0.0
    d = 2.5
    assert closer(d, d + 4e-16) == 0.5 and closer(d + 4e-16, d) == 0.5
    assert closer(d, d + 4e-16, tie_tol=0) == 1.0 and closer(d, d, tie_tol=0) == 0.0


def test_defaults():
    c = Config()
    assert (c.T, c.rad, c.def_step, c.att_step, c.n_def, c.n_att, c.rounds, c.att_rounds, c.max_def_dist) == \
        (1.0, 3.5, 2.0, 2.0, 6, 4, 2, 2, 30.0)
    assert c.prev_lag == 10 and c.movers_detected is False and c.robust_best_of is False


def test_variants():
    r = _reach(1.0, 7)
    assert r == dict(T=1.0, rad=3.5, def_step=2.0, att_step=2.0, prev_lag=10)
    assert VARIANTS['base'] == {} and 'T1_a7' not in VARIANTS
    for n, v in VARIANTS.items():
        Config(**v.get('cfg', {}))


if __name__ == '__main__':
    for f in (test_fixed, test_disc, test_closer, test_defaults, test_variants):
        f()
        print(f.__name__, 'passed')
