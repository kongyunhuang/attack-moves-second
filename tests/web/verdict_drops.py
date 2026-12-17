"""
verdict_drops.py, the page's judged value of many visitor drops in each play moment, for the test of how stable the verdicts are
============================
For each moment of acup.webdata.ROUNDS, in pure fpmath mode (the page's numbers bit for bit): first the stored values are recomputed
(staying put, the tool's spot S, the plan's spot B) and compared with the stored ones; then drops are sampled inside his reach disc
(uniform over the disc, and uniform within 1.5 m of S, of B and of where he stood), each paired with a neighbour 0.3 m away in a random
direction (clamped into the disc as the page clamps a drag). Every point is rounded to 0.01 m (the page's stored drop). For each point
the frozen danger (attack still) and the judged value after the reply within 3.5 m (the larger of the solver's reply and the rad / 28
grid reply, as acup.single_blend judges a spot) are written.

Input   <repo> <out.json> [n_uniform] [n_ring]
Output  <out.json>, one entry per moment with the references and the list of pairs (about 30 minutes for 80 and 40 on one core); a moment
        already in an existing <out.json> is kept as it is, so a changed round list only samples its new moments (acup.webdata
        checks every moment against this file)

Usage
  ACUP_FPMATH=pure python -u tests/web/verdict_drops.py . results/web/verdict_drops.json 80 40
  python3 tests/web/verdict_pairs.py results/web/verdict_drops.json 1.0
  node tests/web/verdict_mirror.js . results/web/verdict_drops.json      (the page's own playVerdict on the same drops)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NU = int(sys.argv[3]) if len(sys.argv) > 3 else 60
NR = int(sys.argv[4]) if len(sys.argv) > 4 else 30
assert os.environ.get('ACUP_FPMATH') == 'pure'
sys.path.insert(0, str(REPO / 'src'))
from acup.converged import JUDGE_DIV, _NO, steps   # noqa: E402
from acup.danger import danger, load_model, top_receivers   # noqa: E402
from acup.data import final_third, load_passes   # noqa: E402
from acup.engine import Config   # noqa: E402
from acup.grid_converge import CAP, reply   # noqa: E402
from acup.reach import centres, disc_grid   # noqa: E402
from acup.scene import scene_from_record   # noqa: E402
from acup.webdata import ROUNDS   # noqa: E402

R = REPO / 'results'
passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
SC = {(q['match'], q['event_id'], q['defender']): q for q in map(json.loads, open(R / 'converged' / 'single' / 'single_cases.jsonl'))}
SB = {(q['match'], q['event_id'], q['defender']): q for q in map(json.loads, open(R / 'converged' / 'single_blend' / 'single_blend.jsonl'))}
M, cfg = load_model(), Config()
rng = np.random.default_rng(20261202)
out = []
t0 = time.time()
moments = [(rnd, j, *x) for rnd, pair in enumerate(ROUNDS, 1) for j, x in enumerate(pair, 1)]
old = {(q['match'], q['ev'], q['defender']): q for q in json.loads(OUT.read_text())} if OUT.exists() else {}
for n_m, (rnd, j, match, ev, did, kind) in enumerate(moments, 1):
    k = (match, ev, did)
    if k in old:   # sampled before: kept, with its place in the current rounds
        out.append(dict(old[k], round=rnd, m=j, kind=kind)); continue
    q, b, r = SC[k], SB[k], passes[(match, ev)]
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    sg = sc.sgn
    rec = top_receivers(att, de, *args, cfg.n_att)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, cfg.T)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    agx, agy, jx, jy = (sg * g for g in steps(cfg.rad))
    fgx, fgy = (sg * g for g in disc_grid(cfg.rad / JUDGE_DIV, cfg.rad))
    me = int(np.where(sc.def_ids == did)[0][0])
    act = de[me, :2].copy()

    def at(x, y):
        de[me, 0], de[me, 1] = x, y
        own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, jx, jy, cfg.rad, CAP, tmp, st)
        fine = reply(att, de, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, _NO, _NO, cfg.rad, CAP, tmp, st)
        fz = float(danger(att, de, *args))
        de[me, :2] = act
        return fz, max(float(own), float(fine))
    cx, cy = q['center']
    rad = cfg.rad

    def clamp(x, y):
        dx, dy = x - cx, y - cy; d = np.hypot(dx, dy)
        return (x, y) if d <= rad else (cx + dx / d * rad, cy + dy / d * rad)
    chk = dict(stay=(at(*act), q['stay_D'], q['stay_max']), S=(at(*q['S']), q['S_D'], q['S_max']), B=(at(*b['B']), b['B_D'], b['B_max']))
    parity = {n: (v[0][0] == v[1], v[0][1] == v[2]) for n, v in chk.items()}

    def pt_in(cx0, cy0, rmax):
        while True:
            a, u = rng.uniform(0, 2 * np.pi), rng.uniform(0, 1)
            x, y = cx0 + rmax * np.sqrt(u) * np.cos(a), cy0 + rmax * np.sqrt(u) * np.sin(a)
            if np.hypot(x - cx, y - cy) <= rad:
                return round(x, 2), round(y, 2)
    pairs = []
    for zone, (zx, zy), n, rmax in (('disc', (cx, cy), NU, rad), ('S', q['S'], NR, 1.5), ('B', b['B'], NR // 2, 1.5), ('stay', act, NR // 2, 1.5)):
        for _ in range(n):
            x, y = pt_in(zx, zy, rmax)
            a = rng.uniform(0, 2 * np.pi)
            x2, y2 = clamp(x + 0.3 * np.cos(a), y + 0.3 * np.sin(a))
            x2, y2 = round(x2, 2), round(y2, 2)
            pairs.append(dict(zone=zone, p=[x, y, *at(x, y)], q=[x2, y2, *at(x2, y2)]))
    out.append(dict(round=rnd, m=j, match=match, ev=ev, defender=did, kind=kind, center=[cx, cy], act=[float(act[0]), float(act[1])],
                    S=q['S'], B=b['B'], D0=q['stay_D'], stay=q['stay_max'], S_D=q['S_D'], s=q['S_max'], r=b['B_max'], parity=parity, pairs=pairs))
    el = time.time() - t0
    print(f'[{n_m}/{len(moments)}] r{rnd}m{j} {match} {ev} {kind}  parity {parity}  {el:.0f} s, about {el / n_m * (len(moments) - n_m):.0f} s left', flush=True)
    OUT.write_text(json.dumps(out))
OUT.write_text(json.dumps(out))   # also when the last moments were kept from the earlier file
print('done', OUT, flush=True)
