"""
make_synthetic.py, build synthetic scenes and store them with JavaScript reference values as a test fixture
============================
The public repository cannot ship match data, so the tests use synthetic scenes. It draws 30 random
11 vs 11 pass moments (the ball is always in the attacking third; half of the scenes attack towards +x,
half towards -x) in the same format as passes.jsonl, writes them as jsonl for js_reference.js to compute
the reference values, then merges scenes and reference values into tests/fixtures/synthetic.json.
Run it only when the fixture is updated. It needs node and the original JavaScript.

Input  random seed 2026, the directory that holds model_common.js
Output  tests/fixtures/synthetic.json

Usage
  python tests/fixtures/make_synthetic.py <avoidable dir> <temp dir>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AV, TMP = Path(sys.argv[1]), Path(sys.argv[2])
TMP.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
recs = []
for s in range(30):
    sgn = 1.0 if s % 2 == 0 else -1.0
    ball = np.array([rng.uniform(20, 45), rng.uniform(-25, 25)])
    att = np.c_[rng.uniform(5, 50, 10), rng.uniform(-30, 30, 10)]
    att = np.vstack([[-45, rng.uniform(-3, 3)], att])                    # attacking goalkeeper
    dfn = np.c_[rng.uniform(15, 48, 10), rng.uniform(-28, 28, 10)]
    dfn = np.vstack([[51, rng.uniform(-3, 3)], dfn])                     # defending goalkeeper
    att[1] = ball + rng.normal(0, 0.5, 2)                                 # the passer is next to the ball
    pos = np.vstack([att, dfn]) * sgn
    vel = rng.normal(0, 2.0, (22, 2))
    ids = list(range(100, 111)) + list(range(200, 211))
    players, prev = [], []
    for k in range(22):
        isatt = int(k < 11); gk = int(k in (0, 11))
        players.append([ids[k], round(float(pos[k, 0]), 2), round(float(pos[k, 1]), 2), round(float(vel[k, 0]), 2),
                        round(float(vel[k, 1]), 2), isatt, gk, int(rng.random() < 0.6)])
        if rng.random() < 0.9:                                            # a few players have no record 1 s before the pass
            p0 = pos[k] - vel[k] + rng.normal(0, 0.8, 2)
            prev.append([ids[k], round(float(p0[0]), 2), round(float(p0[1]), 2), round(float(vel[k, 0] + rng.normal(0, 0.5)), 2),
                         round(float(vel[k, 1] + rng.normal(0, 0.5)), 2)])
    recs.append(dict(match=900000 + s % 3, event_id=f'syn_{s}', frame=1000 + s, period=1, sgn=sgn,
                     ball=[round(float(ball[0] * sgn), 2), round(float(ball[1] * sgn), 2)], passer=101, target=102, y=1,
                     players=players, players_prev=prev, lead_to_shot=bool(s % 5 == 0)))
pp = TMP / 'synthetic_passes.jsonl'
pp.write_text(''.join(json.dumps(r) + '\n' for r in recs))
js = HERE.parent / 'parity' / 'js_reference.js'
subprocess.run(['node', str(js), 'options', str(pp), str(AV), str(TMP / 'opt.jsonl')], check=True)
subprocess.run(['node', str(js), 'c1c', str(pp), str(AV), str(TMP / 'c1c.jsonl'), '5', '0', '-'], check=True)
load = lambda p: [json.loads(l) for l in open(p)]
fx = dict(note='synthetic scenes and the reference values computed by the original JavaScript implementation; tests/test_engine.py requires them to be bit-identical',
          passes=recs, js_options=load(TMP / 'opt.jsonl'), js_c1c=load(TMP / 'c1c.jsonl'))
(HERE / 'synthetic.json').write_text(json.dumps(fx))
print('wrote', HERE / 'synthetic.json', len(recs), 'scenes, c1c', len(fx['js_c1c']))
