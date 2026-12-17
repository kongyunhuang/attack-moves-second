"""
offside_tol.py, the stored set-ups judged again with another offside tolerance
============================
The model counts an attacker offside only when he is more than 0.2 m beyond the line (acup.pitch_control.OFFSIDE_TOL). Replies
land on that edge often, so this run takes the stored spots of staying put, the static plan (S), the fixed-reach plan (R) and the
robust plan (Ua) from results/engine, does not search them again, and judges each with the tolerance in ACUP_OFFSIDE_TOL: the
danger with the attack still, and after the reply within 0.875 m and 3.5 m, each the larger of the solver's reply and the reply on
a grid of step rad / 28. The receivers who react are the model's top four under the same tolerance. With the default 0.2 m the run
gives back the stored values bit for bit (checked on every pass).

Numba freezes the tolerance into the compiled code, so a run with another tolerance needs its own NUMBA_CACHE_DIR, whose path must
contain "tol" followed by the value (for example .../numba_tol0); the script stops otherwise.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  <out>/judged.jsonl (one row per pass) and <out>/summary.json

Usage
  ACUP_OFFSIDE_TOL=0 NUMBA_CACHE_DIR=/tmp/numba_tol0 PYTHONPATH=src python -u -m acup.offside_tol --out results/robust/offside_tol0 --workers 6
  ACUP_OFFSIDE_TOL=0 NUMBA_CACHE_DIR=/tmp/numba_tol0 PYTHONPATH=src python -u -m acup.offside_tol --out results/robust/offside_tol0 --blend 0.5 --workers 11
                (the blend plan lam 0.5 judged with tolerance 0, beside the main run's staying put and S, into judged_lam0.5.jsonl)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, fine_reply, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, reply
from .pitch_control import OFFSIDE_TOL

RADII = (0.875, 3.5)
SETUPS = ('stay', 'S', 'R', 'Ua')
STORED = dict(stay=('D0', 'BR0'), S=('D_S', 'BR_S'), R=('D_R', 'BR_R'), Ua=('D_Ua', 'BR_Ua'))
_M = None


def _init():
    global _M
    _M = load_model()


def judge_row(pair):
    r, e = pair[:2]
    brec = pair[2] if len(pair) > 2 else None   # the blend plan's record (--blend): judge only its spots
    cfg = Config()
    m = movers(r, _M, cfg)
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = m
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    spots = dict(stay=act, **{k: np.array([d[k] for d in e['defs']]) for k in ('S', 'R', 'Ua')})
    if brec is not None:
        spots['B'] = np.array(brec['spots'])
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=e['match'], event_id=e['event_id'], receivers=[int(sc.att_ids[k]) for k in rec])
    for name in (('B',) if brec is not None else SETUPS):
        de[dfn, :2] = spots[name]
        v = dict(D=float(danger(att, de, *args)))
        for rad in RADII:
            agx, agy, ox, oy = steps(rad)
            own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, tmp, st)
            fine = fine_reply(att, de, args, rec, rcx, rcy, rad, cfg.att_rounds, JUDGE_DIV, tmp, st)
            v[f'{rad:g}'] = float(max(own, fine))
        de[dfn, :2] = act
        out[name] = v
        if OFFSIDE_TOL == 0.2 and name == 'B':   # the default gives back the stored blend values
            assert abs(v['D'] - brec['frozen']) < 1e-12 and abs(v['3.5'] - brec['by_radius'][4]) < 1e-12, (e['match'], e['event_id'], name)
        elif OFFSIDE_TOL == 0.2:   # the default must give back the stored values
            kD, kB = STORED[name]
            assert v['D'] == e[kD] and v['3.5'] == e[kB] and v['0.875'] == e['by_radius'][name][1], (e['match'], e['event_id'], name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--every', type=int, default=1, help='take every n-th pass (1 for all)')
    ap.add_argument('--blend', type=float, default=None, help='judge the blend plan of this lam instead, after the main run in --out; into judged_lam<lam>.jsonl')
    a = ap.parse_args()
    cache = os.environ.get('NUMBA_CACHE_DIR', '')
    if OFFSIDE_TOL != 0.2 and f'tol{OFFSIDE_TOL:g}' not in cache:
        raise SystemExit(f'offside tolerance {OFFSIDE_TOL:g}: set NUMBA_CACHE_DIR to a directory whose path contains "tol{OFFSIDE_TOL:g}"')
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::a.every]
    print(f'offside tolerance {OFFSIDE_TOL:g} m, {len(eng)} passes, {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    if a.blend is not None:
        from .multistart import read_done
        B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{a.blend:g}.jsonl')
        base = {(q['match'], q['event_id']): q for q in map(json.loads, open(out / 'judged.jsonl'))}
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            rows = list(ex.map(judge_row, [(passes[(e['match'], e['event_id'])], e, B[(e['match'], e['event_id'])]) for e in eng], chunksize=8))
        with open(out / f'judged_lam{a.blend:g}.jsonl', 'w') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')
        summ = dict(offside_tol=OFFSIDE_TOL, lam=a.blend, n_passes=len(rows), radii=list(RADII))
        for rad in ('D', '0.875', '3.5'):
            st = np.array([base[(q['match'], q['event_id'])]['stay'][rad] for q in rows]); sx = np.array([base[(q['match'], q['event_id'])]['S'][rad] for q in rows])
            bx = np.array([q['B'][rad] for q in rows])
            summ[rad] = dict(stay=float(st.mean()), S=float(sx.mean()), B=float(bx.mean()), B_over_S=float((st.mean() - bx.mean()) / (st.mean() - sx.mean()) - 1),
                             B_worse=float(np.mean(bx > st + 1e-9)))
        (out / f'summary_lam{a.blend:g}.json').write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1))
        return
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, row in enumerate(ex.map(judge_row, [(passes[(e['match'], e['event_id'])], e) for e in eng], chunksize=8)):
            rows.append(row)
            if (i + 1) % 200 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    with open(out / 'judged.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    mean = lambda k, rad: float(np.mean([row[k][rad] for row in rows]))
    summ = dict(offside_tol=OFFSIDE_TOL, n_passes=len(rows), radii=list(RADII))
    for rad in ('D', '0.875', '3.5'):
        s = {k: mean(k, rad) for k in SETUPS}
        s['Ua_over_S'] = (s['stay'] - s['Ua']) / (s['stay'] - s['S']) - 1
        s['R_over_S'] = (s['stay'] - s['R']) / (s['stay'] - s['S']) - 1
        for k in ('S', 'R', 'Ua'):
            s[f'{k}_worse'] = float(np.mean([row[k][rad] > row['stay'][rad] + 1e-9 for row in rows]))
        summ[rad] = s
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
