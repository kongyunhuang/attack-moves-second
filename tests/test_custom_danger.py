"""
test_custom_danger.py, stress_test with a danger function of the user's, on drawn scenes with no match data
============================
On the synthetic records of tests/fixtures/synthetic.json: a danger that does not look at the players gives the same value for the
set-up as for staying put at every radius; the package's own danger passed as a function gives, with the attack still, the package's
value bit for bit, and after a reply never more than the package's judge (the same grid without the refinement and the finer search);
a danger that only counts how close the nearest defender is to each receiver drops when a defender is put on the likeliest receiver;
real is refused with a danger function. Runs on the parameters shipped in src/acup/params.

Input  tests/fixtures/synthetic.json
Output prints each check, exits non-zero on a failure

Usage
  pip install -e .
  python -u tests/test_custom_danger.py      (under a minute; also collected by pytest)
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from acup.api import stress_test   # noqa: E402
from acup.danger import danger as pkg_danger, load_model   # noqa: E402
import numpy as np   # noqa: E402

SCENES = json.loads((ROOT / 'tests' / 'fixtures' / 'synthetic.json').read_text())['passes'][:2]
M = load_model()


def ours_as_function(view):
    """The package's danger, called through the same dict a user's function gets."""
    a_ids = list(view['attackers']); d_ids = list(view['defenders'])
    att = np.array([[*view['attackers'][i], *view['attacker_velocity'][i]] for i in a_ids])
    de = np.array([[*view['defenders'][i], *view['defender_velocity'][i]] for i in d_ids])
    return float(pkg_danger(att, de, np.array([i == view['goalkeeper'] for i in d_ids]), view['ball'][0], view['ball'][1],
                            a_ids.index(view['passer']) if view['passer'] in a_ids else -1, view['attack_sign'], M.prm, M.cf, M.xe, M.ye, M.V))


def open_receivers(view):
    """A toy danger: the mean over attackers (not the passer) of how far the nearest outfield defender is, capped at 10 m."""
    de = [xy for i, xy in view['defenders'].items() if i != view['goalkeeper']]
    gaps = [min(10.0, min(math.hypot(x - u, y - v) for u, v in de)) for i, (x, y) in view['attackers'].items() if i != view['passer']]
    return sum(gaps) / len(gaps)


def run():
    fails = 0

    def check(name, ok, detail=''):
        nonlocal fails
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ('' if ok else f'  {detail}'), flush=True)
        fails += not ok
    for r in SCENES:
        de = [p for p in r['players'] if not p[5] and not p[6] and any(q[0] == p[0] for q in r['players_prev'])]
        spots = {de[0][0]: [de[0][1] + 1.0, de[0][2]]}
        c = stress_test(r, spots, danger=lambda v: 0.25)
        check(f"{r['event_id']} a danger that ignores the players gives the set-up the value of staying put", c['set_up'] == c['staying_put'] == [0.25] * len(c['radii']), c)
        a, b = stress_test(r, spots), stress_test(r, spots, danger=ours_as_function)
        check(f"{r['event_id']} the package's danger as a function, attack still, equals the package bit for bit", b['staying_put'][0] == a['staying_put'][0] and b['set_up'][0] == a['set_up'][0], (a, b))
        check(f"{r['event_id']} its replies never exceed the package's judge", all(y <= x + 1e-12 for x, y in zip(a['staying_put'] + a['set_up'], b['staying_put'] + b['set_up'])), (a, b))
        att = [p for p in r['players'] if p[5] and p[0] != r['passer']]
        tgt = min(att, key=lambda p: math.hypot(p[1] - r['ball'][0], p[2] - r['ball'][1]))
        t = stress_test(r, {de[0][0]: [tgt[1], tgt[2]]}, radii=[0.0], danger=open_receivers)
        check(f"{r['event_id']} a defender put on the nearest receiver lowers the toy danger", t['set_up'][0] < t['staying_put'][0], t)
    try:
        stress_test(SCENES[0], {}, danger=open_receivers, real=True)
        check('real is refused with a danger function', False)
    except ValueError:
        check('real is refused with a danger function', True)
    print(f'{fails} failures')
    return fails


def test_custom_danger():
    assert run() == 0


if __name__ == '__main__':
    sys.exit(1 if run() else 0)
