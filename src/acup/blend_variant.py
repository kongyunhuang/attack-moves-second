"""
blend_variant.py, the robust plan (lam 0.5) searched and judged under a danger model variant
============================
The danger model variants of acup.danger_params were run with the static, fixed-reach and reaction-only plans on one pass in ten
(results/converged/robust/dm_<variant> and dm_<variant>_ua, 341 passes). This module adds the robust plan under the same variant on
the same passes: the plan made for real movement (E, three starts, as acup.expected_plan) and then the blend search (acup.blend_plan,
lam 0.5) from the best of where the defenders stood, the variant's reaction-only spots and E, everything with the variant's
parameters. The draws of real movement are those of the published results (the receivers' real deviations in the other passes of
the same match, seeds by the pass's place in params/draw_order.json); only the danger model differs. Each pass is judged at the six
radii (the larger of the two reactions) and under the test draws, with staying put, the variant's static plan and its reaction-only
plan read under the same test draws, so both tests compare like with like.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl (order and draws), results/converged/robust/dm_<variant>/engine_passes.jsonl
        (which defenders move, S and R), results/converged/robust/dm_<variant>_ua/judged.jsonl and judged_fine_div28.jsonl (Ua spots and
        the values of stay, S, R and Ua), results/robust/danger_model/params/<variant>/<match>/
Output  results/robust/blend_variant/<variant>/per_pass_lam0.5.jsonl and summary_lam0.5.json

Usage
  PYTHONPATH=src python -u -m acup.blend_variant --variant success_lane_mid_press --workers 11
  PYTHONPATH=src python -m acup.blend_variant --variant success_lane_mid_press --summary
  PYTHONPATH=src python -u -m acup.blend_variant --variant success_nolane --limit 2 --workers 1   (the first 2 passes only, into success_nolane_first2/)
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
from .expected_plan import PLAN_SEED0, mean_draws, plan_expected
from .grid_converge import CAP
from .multistart import judge_all, read_done
from .reach import disc_grid
from .real_moves import SEED0, draw_positions, places, pools

LAM = 0.5
_M = None


def _init(params_root):
    global _M
    _M = {int(d.name): load_model(d) for d in Path(params_root).iterdir() if d.is_dir()}


def one(arg):
    r, e, pool, i, ua = arg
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
    spots = dict(stay=act, S=np.array([d['S'] for d in e['defs']]), Ua=np.array([ua[str(d['id'])] for d in e['defs']]))
    best = None   # E, the plan made for real movement under this model, from three starts
    for s0 in ('stay', 'S', 'Ua'):
        de[dfn, :2] = spots[s0]
        pe = np.empty((len(dfn), 2)); s2 = np.zeros(2, dtype=np.int64)
        v = plan_expected(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, Pp, pe, s2)
        de[dfn, :2] = act
        if best is None or v < best[0] - 1e-12:
            best = (v, pe.copy(), s0)
    spots['E'] = best[1]

    def obj(pos):
        de[dfn, :2] = pos
        v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, CAP, tmp, st))
        de[dfn, :2] = act
        return v
    start_obj = {k: obj(spots[k]) for k in ('stay', 'Ua', 'E')}
    s0 = min(start_obj, key=lambda k: start_obj[k])
    de[dfn, :2] = spots[s0]
    pos = np.empty((len(dfn), 2)); s3 = np.zeros(2, dtype=np.int64)
    v = plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, pos, s3)
    de[dfn, :2] = pos
    rad6 = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
    frozen = float(danger(att, de, *args))
    de[dfn, :2] = act
    spots['B'] = pos

    def test(p):
        de[dfn, :2] = spots[p]; t = float(mean_draws(att, de, *args, rec, Pt)); de[dfn, :2] = act; return t
    return dict(match=e['match'], event_id=e['event_id'], index=i, lam=LAM, E_from=best[2], start_obj=start_obj, start=s0, obj=float(v), cap_hit=int(s3[1]),
                frozen=frozen, by_radius=rad6, test={p: test(p) for p in ('stay', 'S', 'Ua', 'E', 'B')}, spots=pos.round(4).tolist())


def summary(R, variant):
    out = R / 'robust' / 'blend_variant' / variant
    rows = list(read_done(out / f'per_pass_lam{LAM:g}.jsonl').values())
    d = R / 'converged' / 'robust' / f'dm_{variant}_ua'
    J0 = {(q['match'], q['event_id']): q['judged'] for q in map(json.loads, open(d / 'judged.jsonl'))}
    J1 = {(q['match'], q['event_id']): q['judged'] for q in map(json.loads, open(d / 'judged_fine_div28.jsonl'))}
    k_ = [(q['match'], q['event_id']) for q in rows]
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(7); boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
    ci = lambda f: [float(np.percentile([f(ix) for ix in boot], 2.5)), float(np.percentile([f(ix) for ix in boot], 97.5))]
    s = dict(variant=variant, lam=LAM, n_passes=len(rows), cap_hit=int(sum(q['cap_hit'] for q in rows)), start={w: sum(q['start'] == w for q in rows) for w in ('stay', 'Ua', 'E')})
    for j, rd in enumerate(TRUE_RADII):
        X = {p: np.array([max(J0[k][p][j], J1[k][p][j]) for k in k_]) for p in ('stay', 'S', 'R', 'Ua')}
        X['B'] = np.array([q['by_radius'][j] for q in rows])
        e = {p: float(X[p].mean()) for p in X}
        for p in ('Ua', 'B'):
            f = lambda ix, p=p: float((X['stay'][ix] - X[p][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)
            e[p + '_over_S'] = f(np.arange(len(rows))); e[p + '_over_S_ci'] = ci(f)
        for p in ('S', 'Ua', 'B'):
            e[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); e[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        s[f'{rd:g}'] = e
    T = {p: np.array([q['test'][p] for q in rows]) for p in ('stay', 'S', 'Ua', 'E', 'B')}
    t = {p: float(v.mean()) for p, v in T.items()}
    for p in ('Ua', 'E'):
        g = lambda ix, p=p: float((T['B'][ix] - T[p][ix]).mean() * 100)
        t[f'B_minus_{p}_pp'] = g(np.arange(len(rows))); t[f'B_minus_{p}_pp_ci'] = ci(g)
    g = lambda ix: float((T['stay'][ix] - T['B'][ix]).mean() / (T['stay'][ix] - T['S'][ix]).mean() - 1)
    t['B_over_S'] = g(np.arange(len(rows))); t['B_over_S_ci'] = ci(g)
    for p in ('S', 'Ua', 'E', 'B'):
        t[p + '_worse'] = float(np.mean(T[p] > T['stay'] + 1e-9))
    t['matches_B_below_S'] = int(sum(T['B'][match == m].mean() < T['S'][match == m].mean() for m in ms))
    t['matches_B_below_Ua'] = int(sum(T['B'][match == m].mean() < T['Ua'][match == m].mean() for m in ms))
    s['test'] = t
    (out / f'summary_lam{LAM:g}.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--variant', required=True)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='only the first n passes, into <variant>_first<n>/ (to compare two machines bit for bit)')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'blend_variant' / (a.variant if a.limit is None else f'{a.variant}_first{a.limit}'); out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
        main_eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        order = {(e['match'], e['event_id']): i for i, e in zip(places(main_eng), main_eng)}
        PO = pools(main_eng)
        var = [json.loads(l) for l in open(R / 'converged' / 'robust' / f'dm_{a.variant}' / 'engine_passes.jsonl')]
        UA = {(q['match'], q['event_id']): q['Ua'] for q in map(json.loads, open(R / 'converged' / 'robust' / f'dm_{a.variant}_ua' / 'judged.jsonl'))}
        fout = out / f'per_pass_lam{LAM:g}.jsonl'; done = set(read_done(fout))
        jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], order[(e['match'], e['event_id'])], UA[(e['match'], e['event_id'])])
                for e in var if (e['match'], e['event_id']) not in done and (e['match'], e['event_id']) in UA][:a.limit]
        print(f'variant {a.variant}, lam {LAM:g}, {len(jobs)} passes to search ({len(done)} already done), {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(str(R / 'robust' / 'danger_model' / 'params' / a.variant),)) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, j) for j in jobs]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                if n % 11 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    if a.limit is not None:
        return
    s = summary(R, a.variant)
    print(json.dumps({k: s[k] for k in ('variant', 'n_passes', 'start', '3.5', 'test')}, indent=1))


if __name__ == '__main__':
    main()
