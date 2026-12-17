"""
judge_parity.py, the judge of the attack's reply in Python (pure fpmath mode) against the page's JavaScript, bit for bit
============================
The page shows values judged by the larger of the solver reply (grid rad / 7 plus local refinement) and the reply on a grid of
step rad / 28 (acup.converged). For one pass in every --step of results/engine, staying put, S, the reaction-only plan Ua and the
robust plan (results/robust/blend_plan/per_pass_lam0.5.jsonl, the recommended plan) are judged in Python with
the default movers, at radius 3.5 m and 1.75 m, unmirrored and mirrored by the attacking direction (as the single-defender
analysis walks), then the same cases go through web/js/engine.js judgeReply on node. Every solver value, finer value and
judged value must be equal as float64.

Input  results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl, node on the path
Output prints the count of cases and of differences, exits non-zero on any difference

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u tests/parity/judge_parity.py --step 50
  ACUP_FPMATH=pure PYTHONPATH=src python -u tests/parity/judge_parity.py --step 50 --blend 0.25   (another lam in place of the robust plan's 0.5)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from acup.converged import JUDGE_DIV, movers, steps          # noqa: E402
from acup.danger import load_model                            # noqa: E402
from acup.data import final_third, load_passes                # noqa: E402
from acup.engine import Config                                # noqa: E402
from acup.grid_converge import CAP, reply                     # noqa: E402
from acup.reach import disc_grid                              # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--step', type=int, default=50)
    ap.add_argument('--blend', type=float, default=0.5, help='the blend plan of this lam (results/robust/blend_plan/per_pass_lam<lam>.jsonl); 0.5 is the robust plan')
    a = ap.parse_args()
    B = {}
    if a.blend is not None:
        for l in open(ROOT / 'results' / 'robust' / 'blend_plan' / f'per_pass_lam{a.blend:g}.jsonl'):
            b = json.loads(l); B[(b['match'], b['event_id'])] = b['spots']
    if os.environ.get('ACUP_FPMATH') != 'pure':
        raise SystemExit('run with ACUP_FPMATH=pure, the mode of the page')
    M, cfg = load_model(), Config()
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(ROOT / 'results' / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(ROOT / 'results' / 'engine' / 'engine_passes.jsonl')][::a.step]
    cases, py = [], {}
    for q in rows:
        r = passes[(q['match'], q['event_id'])]
        sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
        act = sc.def_[dfn, :2].copy()
        for plan in ('stay', 'S', 'Ua') + (('B',) if B else ()):
            pos = act if plan == 'stay' else np.array(B[(q['match'], q['event_id'])]) if plan == 'B' else np.array([d[plan] for d in q['defs']])
            for rad in (3.5, 1.75):
                for mirror in (False, True):
                    s = sc.sgn if mirror else 1.0
                    agx, agy, ox, oy = (s * g for g in steps(rad))
                    fgx, fgy = (s * g for g in disc_grid(rad / JUDGE_DIV, rad))
                    sc.def_[dfn, :2] = pos
                    tmp, st = np.empty((len(rec), 2)), np.zeros(2, dtype=np.int64)
                    own = reply(sc.att, sc.def_, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, tmp, st)
                    fine = reply(sc.att, sc.def_, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, np.zeros(1), np.zeros(1), rad, CAP, tmp, st)
                    sc.def_[dfn, :2] = act
                    key = f"{q['match']} {q['event_id']} {plan} {rad} {mirror}"
                    py[key] = (own, fine, max(own, fine))
                    cases.append(dict(key=key, match=q['match'], event_id=q['event_id'], rec=[int(sc.att_ids[k]) for k in rec],
                                      spots=[[int(sc.def_ids[k]), float(pos[i, 0]), float(pos[i, 1])] for i, k in enumerate(dfn)], rad=rad, mirror=mirror))
    with tempfile.TemporaryDirectory() as t:
        cp, op = Path(t) / 'cases.jsonl', Path(t) / 'out.jsonl'
        cp.write_text('\n'.join(json.dumps(c) for c in cases) + '\n')
        subprocess.run(['node', str(ROOT / 'tests' / 'parity' / 'js_judge.js'), str(cp), str(op)], check=True)
        js = {o['key']: (o['own'], o['fine'], o['value']) for o in map(json.loads, open(op))}
    bad = [k for k in py if py[k] != js[k]]
    print(f'{len(py)} cases ({len(rows)} passes, staying put, S and Ua{(" and the robust plan" if a.blend == 0.5 else f" and the blend plan lam {a.blend:g}") if B else ""}, radius 3.5 and 1.75 m, unmirrored and mirrored); {len(bad)} differ')
    for k in bad[:5]:
        print('  ', k, py[k], js[k])
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
