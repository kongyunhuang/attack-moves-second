"""
test_synthetic_api.py, the public API on drawn scenes, with no match data
============================
record_from_arrays must rebuild the synthetic records of tests/fixtures/synthetic.json from their arrays (same players, same states
one second earlier), and stress_test on the rebuilt record must give the same values bit for bit as on the original; stress_test
with every defender at his actual spot must equal staying put; a config with another radius judges at rad / 4, rad / 2 and rad.
Runs on the parameters shipped in src/acup/params, in about a minute the first time (numba compiles the model), seconds later.

Input  tests/fixtures/synthetic.json
Output prints each check, exits non-zero on a failure

Usage
  pip install -e .
  python -u tests/test_synthetic_api.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from acup.api import record_from_arrays, stress_test   # noqa: E402
from synthetic_example import arrays   # noqa: E402


def main():
    scenes = json.loads((ROOT / 'tests' / 'fixtures' / 'synthetic.json').read_text())['passes'][:3]
    fails = 0

    def check(name, ok, detail=''):
        nonlocal fails
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ('' if ok else f'  {detail}'), flush=True)
        fails += not ok
    for r in scenes:
        b = record_from_arrays(**arrays(r))
        same_players = sorted(map(tuple, b['players'])) == sorted(tuple(map(float, p[:5])) + tuple(int(x) for x in p[5:]) for p in r['players'])
        same_prev = sorted(map(tuple, b['players_prev'])) == sorted(tuple(p) for p in r['players_prev'])
        check(f"{r['event_id']} rebuilt record has the same players and earlier states", same_players and same_prev)
        de = [p for p in r['players'] if not p[5] and not p[6] and any(q[0] == p[0] for q in r['players_prev'])]
        spots = {de[0][0]: [de[0][1] + 1.0, de[0][2]]}
        a1, a2 = stress_test(r, spots), stress_test(b, spots)
        check(f"{r['event_id']} stress_test on the rebuilt record equals the original, bit for bit", a1['staying_put'] == a2['staying_put'] and a1['set_up'] == a2['set_up'], (a1, a2))
        z = stress_test(b, {p[0]: [p[1], p[2]] for p in de})
        check(f"{r['event_id']} every defender at his own spot equals staying put", z['set_up'] == z['staying_put'], z)
    c = stress_test(record_from_arrays(**arrays(scenes[0])), {}, config=dict(rad=2.0))
    check('config rad = 2 judges at 0, 0.5, 1 and 2 m', c['radii'] == [0.0, 0.5, 1.0, 2.0], c['radii'])
    print(f'{fails} failures')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
