"""
blend_lomo.py, the blend plan with the danger model fitted without the pass's own match (leave one match out)
============================
The leave-one-match-out run (acup.converged engine with --params-root results/fit/lomo, and its Ua in results/converged/lomo_ua)
plans and judges every pass with the model parameters fitted on the other 19 matches. This module adds the blend plan of
acup.blend_plan under the same parameters: for every pass, the blend objective (lam times the mean danger over the planning draws of
real movement, plus 1 - lam times the mean danger after the solver's replies within 0.875, 1.75 and 3.5 m) is searched from the better
of where the defenders stood and the leave-one-match-out Ua spots (the plan made for real movement, the third start of acup.blend_plan,
has no leave-one-match-out run), then judged at the six radii (the larger of the two replies) with the test draws. The draws are those
of acup.blend_plan (the receivers' real deviations in the other passes of the same match; seeds by the pass's index in
results/engine/engine_passes.jsonl), so only the model differs. Written pass by pass; a run started again skips the passes written.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl (order and draws), results/converged/lomo/engine_passes.jsonl (which
        defenders move, S and R), results/converged/lomo_ua/judged.jsonl and judged_fine_div28.jsonl (Ua spots, and the values of stay,
        S, R and Ua after the solver's reply and the finer reply, the larger of the two taken as everywhere), results/fit/lomo/<match>/
        (the parameters)
Output  results/robust/blend_lomo/per_pass_lam<lam>.jsonl and summary_lam<lam>.json

Usage
  PYTHONPATH=src python -u -m acup.blend_lomo --lam 0.5 --workers 11
  PYTHONPATH=src python -m acup.blend_lomo --lam 0.5 --summary
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .blend_plan import blend_obj, plan_blend
from .converged import PLAN_RADII, TRUE_RADII, level_arrays, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .expected_plan import PLAN_SEED0, mean_draws
from .grid_converge import CAP
from .multistart import judge_all, read_done
from .reach import disc_grid
from .real_moves import SEED0, draw_positions, places, pools

_M = None


def _init(params_root):
    global _M
    _M = {int(d.name): load_model(d) for d in Path(params_root).iterdir() if d.is_dir()}


def one(arg):
    r, e, pool, i, lam, ua = arg
    cfg = Config()
    M = _M[int(r['match'])]
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    _, _, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    Pp = draw_positions(pool, sc.sgn, rcx, rcy, PLAN_SEED0 + i)
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    starts = dict(stay=act, Ua=np.array([ua[str(d['id'])] for d in e['defs']]))

    def obj(pos):
        de[dfn, :2] = pos
        v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, lam, cfg.att_rounds, CAP, tmp, st))
        de[dfn, :2] = act
        return v
    start_obj = {k: obj(v) for k, v in starts.items()}
    s0 = min(start_obj, key=lambda k: start_obj[k])
    de[dfn, :2] = starts[s0]
    pos = np.empty((len(dfn), 2)); st2 = np.zeros(2, dtype=np.int64)
    v = plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, lam, cfg.att_rounds, pos, st2)
    de[dfn, :2] = pos
    rad6 = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
    frozen = float(danger(att, de, *args))
    test = float(mean_draws(att, de, *args, rec, Pt))
    de[dfn, :2] = act
    return dict(match=e['match'], event_id=e['event_id'], index=i, lam=lam, start_obj=start_obj, start=s0, obj=float(v), cap_hit=int(st2[1]),
                test=test, frozen=frozen, by_radius=rad6, spots=pos.round(4).tolist())


def summary(R, lam):
    out = R / 'robust' / 'blend_lomo'
    rows = list(read_done(out / f'per_pass_lam{lam:g}.jsonl').values())
    # stay, S, R and Ua judged as everywhere, the larger of the solver's reply (judged.jsonl) and the finer reply (judged_fine_div28.jsonl)
    J0 = {(q['match'], q['event_id']): q['judged'] for q in map(json.loads, open(R / 'converged' / 'lomo_ua' / 'judged.jsonl'))}
    J1 = {(q['match'], q['event_id']): q['judged'] for q in map(json.loads, open(R / 'converged' / 'lomo_ua' / 'judged_fine_div28.jsonl'))}
    J = {k: {p: [max(a, b) for a, b in zip(J0[k][p], J1[k][p])] for p in J0[k]} for k in J0}
    k_ = [(q['match'], q['event_id']) for q in rows]
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(7); boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
    s = dict(lam=lam, n_passes=len(rows), cap_hit=int(sum(q['cap_hit'] for q in rows)), start={w: sum(q['start'] == w for q in rows) for w in ('stay', 'Ua')})
    for j, rd in enumerate(TRUE_RADII):
        X = {p: np.array([J[k][p][j] for k in k_]) for p in ('stay', 'S', 'R', 'Ua')}
        X['B'] = np.array([q['by_radius'][j] for q in rows])
        e = {p: float(X[p].mean()) for p in X}
        for p in ('Ua', 'B'):
            f = lambda ix, p=p: float((X['stay'][ix] - X[p][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)
            c = [f(ix) for ix in boot]
            e[p + '_over_S'] = f(np.arange(len(rows))); e[p + '_over_S_ci'] = [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
        g = lambda ix: float((X['B'][ix] - X['Ua'][ix]).mean() * 100)
        c = [g(ix) for ix in boot]
        e['B_minus_Ua_pp'] = g(np.arange(len(rows))); e['B_minus_Ua_pp_ci'] = [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
        for p in ('S', 'R', 'Ua', 'B'):
            e[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); e[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        s[f'{rd:g}'] = e
    (out / f'summary_lam{lam:g}.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--lam', type=float, default=0.5)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'blend_lomo'; out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
        main_eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        order = {(e['match'], e['event_id']): i for i, e in zip(places(main_eng), main_eng)}
        PO = pools(main_eng)
        lomo = [json.loads(l) for l in open(R / 'converged' / 'lomo' / 'engine_passes.jsonl')]
        UA = {(q['match'], q['event_id']): q['Ua'] for q in map(json.loads, open(R / 'converged' / 'lomo_ua' / 'judged.jsonl'))}
        fout = out / f'per_pass_lam{a.lam:g}.jsonl'; done = set(read_done(fout))
        jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], order[(e['match'], e['event_id'])], a.lam, UA[(e['match'], e['event_id'])])
                for e in lomo if (e['match'], e['event_id']) not in done]
        print(f'leave one match out, lam {a.lam:g}, {len(jobs)} passes to search ({len(done)} already done), {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(str(R / 'fit' / 'lomo'),)) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, j) for j in jobs]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                if n % 11 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    s = summary(R, a.lam)
    print(json.dumps({k: s[k] for k in ('n_passes', 'cap_hit', 'start', '3.5', '0.875')}, indent=1))


if __name__ == '__main__':
    main()
