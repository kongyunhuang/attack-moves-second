"""
synthetic_example.py, stress-test a defensive set-up on a drawn scene, no match data needed
============================
Builds a pass record from plain arrays with acup.api.record_from_arrays (the scene is the first synthetic scene of
tests/fixtures/synthetic.json, taken apart into arrays the way another data provider would hand them over), moves the defender
nearest to the ball two metres towards the ball, and prints acup.api.stress_test for that set-up next to staying put: the chance of
a shot with the attack standing still and after the attack's best reply within 0.875, 1.75 and 3.5 m. Runs on the model parameters
shipped in src/acup/params; the first run compiles the model (numba), later runs take seconds.

Input   tests/fixtures/synthetic.json
Output  printed json

Usage
  pip install -r requirements.txt -e .
  python scripts/synthetic_example.py
"""
import json
import math
from pathlib import Path

import numpy as np

from acup.api import record_from_arrays, stress_test

ROOT = Path(__file__).resolve().parents[1]


def arrays(r):
    """The record taken apart into the arrays record_from_arrays takes."""
    att = [p for p in r['players'] if p[5]]; de = [p for p in r['players'] if not p[5]]
    prev = {p[0]: p[1:5] for p in r['players_prev']}
    keep = lambda P: [prev.get(p[0], [np.nan] * 4) for p in P]   # NaN where the record has no earlier state (that player does not move)
    return dict(attackers=np.array([p[1:5] for p in att]), defenders=np.array([p[1:5] for p in de]), ball=r['ball'],
                passer=[p[0] for p in att].index(r['passer']), attack_direction=r['sgn'],
                attackers_prev=np.array(keep(att)), defenders_prev=np.array(keep(de)),
                attacking_keeper=next((i for i, p in enumerate(att) if p[6]), None), defending_keeper=next((i for i, p in enumerate(de) if p[6]), None),
                attacker_ids=[p[0] for p in att], defender_ids=[p[0] for p in de], detected=[bool(p[7]) for p in att + de])


def main():
    scene = json.loads((ROOT / 'tests' / 'fixtures' / 'synthetic.json').read_text())['passes'][0]
    record = record_from_arrays(**arrays(scene))
    bx, by = record['ball']
    outfield = [p for p in record['players'] if not p[5] and not p[6]]
    d = min(outfield, key=lambda p: math.hypot(p[1] - bx, p[2] - by))
    dist = math.hypot(d[1] - bx, d[2] - by)
    step = min(2.0, dist)
    spot = [d[1] + (bx - d[1]) / dist * step, d[2] + (by - d[2]) / dist * step]
    out = stress_test(record, {d[0]: spot})
    print(json.dumps(dict(moved_defender=d[0], from_xy=[d[1], d[2]], to_xy=spot, **out), indent=1))


if __name__ == '__main__':
    main()
