"""
real_moves_centre.py, a static plan that does not peek, against real movement
============================
The static plan (S) is searched with the receivers where they stood at release, which the defence could not know a second earlier.
This builds the static plan the defence could have made: the reacting receivers at the centres of their runs (where their state one
second before release was taking them), everyone else as recorded, the same search as the static plan (acup.grid_converge.plan,
objective the danger with the attack still, started from where the defenders stood). Call it S_c. It is then read like the other
plans in acup.real_moves, with the same draws (same pools and seeds, draw for draw), and with the attack still at the real positions.
Reported: S_c, S, R and Ua under the draws, how much more danger Ua removes than S_c (match bootstrap interval) and by how many points,
and the share of passes where each is worse than staying put.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/real_moves/per_pass.jsonl (to check the draws match)
Output  results/robust/real_moves_centre/per_pass.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.real_moves_centre --workers 2
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, plan
from .reach import disc_grid
from .real_moves import DRAWS, SEED0, draw_positions, places, pools

PLANS = ('stay', 'S', 'R', 'Ua', 'S_c')
_M = None


def _init():
    global _M
    _M = load_model()


def one(arg):
    r, e, pool, seed = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy(); a0 = att[rec, :2].copy()
    # the static search with the reacting receivers at the centres of their runs
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy, ox, oy = steps(cfg.rad)
    att[rec, 0] = rcx; att[rec, 1] = rcy
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
    obj_c = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, st)
    de[dfn, :2] = act; att[rec, :2] = a0
    spots = dict(stay=act, S_c=pos.copy(), **{k: np.array([d[k] for d in e['defs']]) for k in ('S', 'R', 'Ua')})

    def read(p):
        de[dfn, :2] = spots[p]
        v = float(danger(att, de, *args))
        de[dfn, :2] = act
        return v
    frozen = {p: read(p) for p in PLANS}
    draws = {p: [] for p in PLANS}
    for P in draw_positions(pool, sc.sgn, rcx, rcy, seed):
        att[rec, :2] = P
        for p in PLANS:
            draws[p].append(read(p))
    att[rec, :2] = a0
    return dict(match=e['match'], event_id=e['event_id'], obj_c=float(obj_c), cap_hit=int(st[1]), frozen=frozen, draws=draws,
                S_c={int(sc.def_ids[k]): [float(pos[q, 0]), float(pos[q, 1])] for q, k in enumerate(dfn)},
                move_c_m=float(np.mean(np.hypot(*(pos - act).T))), dist_S_c_m=float(np.mean(np.hypot(*(pos - spots['S']).T))))


def summarise(rows, seed=0, n_boot=2000):
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(seed); boot = [np.concatenate([idx[i] for i in rng.choice(len(ms), len(ms))]) for _ in range(n_boot)]
    out = dict(n_passes=len(rows), draws=DRAWS, cap_hit=int(sum(q['cap_hit'] for q in rows)),
               move_c_m=float(np.mean([q['move_c_m'] for q in rows])), dist_S_c_to_S_m=float(np.mean([q['dist_S_c_m'] for q in rows])))
    for lab, get in (('real_moves', lambda q, p: np.mean(q['draws'][p])), ('frozen', lambda q, p: q['frozen'][p])):
        X = {p: np.array([get(q, p) for q in rows]) for p in PLANS}
        b = {p: float(X[p].mean()) for p in PLANS}
        for base in ('S_c', 'S'):
            for p in ('Ua', 'R', 'S', 'S_c'):
                if p == base:
                    continue
                g = lambda ix, p=p, base=base: float((X['stay'][ix] - X[p][ix]).mean() / (X['stay'][ix] - X[base][ix]).mean() - 1)
                v = [g(ix) for ix in boot]
                b[f'{p}_over_{base}'] = g(np.arange(len(rows))); b[f'{p}_over_{base}_ci'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                d = lambda ix, p=p, base=base: 100 * float((X[p][ix] - X[base][ix]).mean())
                v = [d(ix) for ix in boot]
                b[f'{p}_minus_{base}_pp'] = d(np.arange(len(rows))); b[f'{p}_minus_{base}_pp_ci'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for p in ('S', 'R', 'Ua', 'S_c'):
            b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
            b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        if lab == 'real_moves':
            Xd = {p: np.array([q['draws'][p] for q in rows]) for p in PLANS}
            for p in ('S', 'R', 'Ua', 'S_c'):
                b[p + '_worse_draws'] = float(np.mean(Xd[p] > Xd['stay'] + 1e-9))
                b[p + '_worse_draws_1pp'] = float(np.mean(Xd[p] >= Xd['stay'] + 0.01))
            b['matches_Ua_below_S_c'] = int(sum(X['Ua'][ix].mean() < X['S_c'][ix].mean() for ix in idx))   # matches where Ua's mean is lower
        out[lab] = b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'real_moves_centre'; out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    PO = pools(eng)
    jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], SEED0 + i) for i, e in zip(places(eng), eng)]
    print(f'{len(eng)} passes, {DRAWS} draws each, {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, q in enumerate(ex.map(one, jobs, chunksize=8)):
            rows.append(q)
            if (i + 1) % 250 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f'  {i + 1}/{len(jobs)} passes  {el:.0f} s, about {el / (i + 1) * (len(jobs) - i - 1):.0f} s left', flush=True)
    ref = R / 'robust' / 'real_moves' / 'per_pass.jsonl'
    if ref.exists():   # the draws are the same as acup.real_moves, draw for draw
        m1 = {(q['match'], q['event_id']): q for q in map(json.loads, open(ref))}
        assert all(m1[(q['match'], q['event_id'])]['draws'][p] == q['draws'][p] for q in rows for p in ('stay', 'S', 'R', 'Ua'))
        print('draws identical to acup.real_moves for staying put, S, R and Ua', flush=True)
    with open(out / 'per_pass.jsonl', 'w') as f:
        for q in rows:
            f.write(json.dumps(q) + '\n')
    s = summarise(rows)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
