"""
robust_restart.py, does the robust plan move when its own search starts again from its own spots
============================
A check on the blend plan of acup.blend_plan, which mostly starts from the robust spots and searches once more. If the robust plan's
search (acup.converged.plan_mean, its own objective) started again from the stored robust spots moved nobody, the blend plan's small
edge under the adversarial replies comes from its objective, not from searching again. On 30 passes of the one-in-five sample
(every 22nd pass of it), the robust search starts from the stored robust spots; the result reports how many passes moved, by how
much the objective fell, and, where it moved, the judged values at the six radii (as everywhere, the larger of the two replies).

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/robust_restart/per_pass.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.robust_restart --workers 10
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import PLAN_RADII, TRUE_RADII, level_arrays, mean_obj, movers, plan_mean, steps
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP
from .multistart import judge_all
from .reach import disc_grid

EVERY, STRIDE, N = 5, 22, 30
_M = None


def _init():
    global _M
    _M = load_model()


def one(arg):
    r, e = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    Ua = np.array([d['Ua'] for d in e['defs']])
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    _, _, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    de[dfn, :2] = Ua
    obj0 = float(mean_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, CAP, tmp, st))
    pos = np.empty((len(dfn), 2)); s2 = np.zeros(2, dtype=np.int64)
    obj1 = float(plan_mean(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, pos, s2))
    moved = bool(np.hypot(*(pos - Ua).T).max() > 1e-9)
    out = dict(match=e['match'], event_id=e['event_id'], obj_stored=obj0, obj_restart=obj1, moved=moved, cap_hit=int(s2[1]),
               max_move_m=float(np.hypot(*(pos - Ua).T).max()))
    if moved:
        de[dfn, :2] = pos
        out['by_radius'] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
    de[dfn, :2] = act
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'robust_restart'; out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    pick = eng[::EVERY][::STRIDE][:N]
    print(f'{len(pick)} passes (every {STRIDE}th of one pass in {EVERY}), {a.workers} processes', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        rows = list(ex.map(one, [(passes[(e['match'], e['event_id'])], e) for e in pick]))
    with open(out / 'per_pass.jsonl', 'w') as f:
        for q in rows:
            f.write(json.dumps(q) + '\n')
    mv = [q for q in rows if q['moved']]
    k35 = TRUE_RADII.index(3.5)
    eng_k = {(e['match'], e['event_id']): e for e in pick}
    s = dict(n_passes=len(rows), n_moved=len(mv), mean_obj_drop_pp=100 * float(np.mean([q['obj_stored'] - q['obj_restart'] for q in rows])),
             max_obj_drop_pp=100 * float(max(q['obj_stored'] - q['obj_restart'] for q in rows)), cap_hit=int(sum(q['cap_hit'] for q in rows)),
             moved_change_35_pp=[100 * (q['by_radius'][k35] - eng_k[(q['match'], q['event_id'])]['by_radius']['Ua'][k35]) for q in mv])
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
