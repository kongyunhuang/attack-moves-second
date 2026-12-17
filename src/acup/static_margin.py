"""
static_margin.py, a static plan that cannot gain from leaving an attacker just offside, judged under the usual rules
============================
The static plan (S) minimises the danger with the attack standing still. Under the model's offside rule (an attacker more than 0.2 m
beyond the line is not an option) it can gain by stepping a defender up so that an attacker ends just offside, which half a step back
undoes. This control searches the static plan again with an offside margin of 1 m (ACUP_OFFSIDE_TOL=1, so an attacker up to 1 m
beyond the line still counts as an option while the plan is searched), from where the defenders stood, with the engine's static
search (defence 2 m grid plus 0.25 m refinement). The spots are then judged under the usual rules (0.2 m): the danger with the attack
still, after the larger of the solver's reaction and the reaction on a grid of step rad / 28 at the six radii, and the mean danger
under the published test draws of real movement (seed 1000 plus the pass's place in params/draw_order.json, pools as acup.real_moves),
next to staying put, the stored static plan and the robust plan (lam 0.5). One pass in five by default (place divisible by 5, the
sample of acup.expected_plan), --every 1 for every pass.

  plan    run with ACUP_OFFSIDE_TOL=1 and a NUMBA_CACHE_DIR whose path contains "tol1"; writes spots.jsonl
  judge   run with the default tolerance; writes judged.jsonl and summary.json (with --summary only the summary)
  check   with the default tolerance, the plan step on --n passes must give back the stored static spots bit for bit, and judging the
          stored static spots must give back the stored values (the code path is the engine's)

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/robust/expected_plan/per_pass.jsonl (test-draw values of staying put and S)
Output  results/robust/static_margin/spots.jsonl, judged.jsonl, summary.json

Usage
  ACUP_OFFSIDE_TOL=1 NUMBA_CACHE_DIR=/tmp/numba_tol1 PYTHONPATH=src python -u -m acup.static_margin plan --workers 11
  PYTHONPATH=src python -u -m acup.static_margin judge --workers 11
  PYTHONPATH=src python -u -m acup.static_margin check --n 6
  (add --match 2010085 --event 8_693 to plan and judge to do one pass, into spots_<match>_<event>.jsonl and judged_<match>_<event>.jsonl)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import TRUE_RADII, movers, steps
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .expected_plan import mean_draws
from .grid_converge import CAP, plan
from .multistart import judge_all, read_done
from .pitch_control import OFFSIDE_TOL
from .reach import disc_grid
from .real_moves import SEED0, draw_positions, places, pools

MARGIN = 1.0
EVERY = 5
LAM = 0.5
_M = None


def _init():
    global _M
    _M = load_model()


def plan_one(arg):
    """The static search from where the defenders stood, under the tolerance this process was compiled with."""
    r, e, place = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy, ox, oy = steps(cfg.rad)
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
    v = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, st)
    return dict(match=e['match'], event_id=e['event_id'], place=place, offside_tol=OFFSIDE_TOL, D_planned=float(v), cap_hit=int(st[1]),
                spots=pos.tolist())


def judge_one(arg):
    """The margin plan's spots under the usual rules: still, the six radii, the test draws; staying put on the same draws as a check."""
    r, e, sp, pool, place = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + place)
    out = dict(match=e['match'], event_id=e['event_id'], place=place)
    for name, pos in (('stay', act), ('S_margin', np.array(sp['spots']))):
        de[dfn, :2] = pos
        out[name] = dict(by_radius=judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st), test=float(mean_draws(att, de, *args, rec, Pt)))
        de[dfn, :2] = act
    out['move_m'] = float(np.mean(np.hypot(*(np.array(sp['spots']) - act).T)))
    out['moved_from_S_m'] = float(np.max(np.hypot(*(np.array(sp['spots']) - np.array([d['S'] for d in e['defs']])).T)))
    return out


def _inputs(R, every):
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    pl = places(eng)
    pick = [(passes[(e['match'], e['event_id'])], e, i) for i, e in zip(pl, eng) if i % every == 0]
    return passes, eng, pick


def summary(R, out):
    J = list(read_done(out / 'judged.jsonl').values())
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{LAM:g}.jsonl')
    E = read_done(R / 'robust' / 'expected_plan' / 'per_pass.jsonl')
    keys = [(q['match'], q['event_id']) for q in J]
    for q in J:   # staying put judged here must equal the stored values (the judge is the engine's)
        e = eng[(q['match'], q['event_id'])]
        assert q['stay']['by_radius'] == e['by_radius']['stay'], (q['match'], q['event_id'])
    X = {'stay': np.array([eng[k]['by_radius']['stay'] for k in keys]), 'S': np.array([eng[k]['by_radius']['S'] for k in keys]),
         'S_margin': np.array([q['S_margin']['by_radius'] for q in J]), 'robust': np.array([B[k]['by_radius'] for k in keys])}
    T = {'stay': np.array([q['stay']['test'] for q in J]), 'S_margin': np.array([q['S_margin']['test'] for q in J]),
         'robust': np.array([B[k]['test'] for k in keys])}
    have_E = all(k in E for k in keys)
    if have_E:
        T['S'] = np.array([E[k]['test']['S'] for k in keys])
        assert np.all(np.abs(T['stay'] - np.array([E[k]['test']['stay'] for k in keys])) < 1e-12), 'staying put under the test draws differs from acup.expected_plan'
    match = np.array([k[0] for k in keys]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(0); boot = [np.concatenate([idx[i] for i in rng.choice(len(ms), len(ms))]) for _ in range(2000)]

    def ci(f):
        v = [f(ix) for ix in boot]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    s = dict(n_passes=len(J), every=EVERY if len(J) < len(eng) else 1, margin_m=MARGIN, radii=list(TRUE_RADII),
             S_margin_equals_S=int(sum(q['moved_from_S_m'] < 1e-9 for q in J)), move_m=float(np.mean([q['move_m'] for q in J])), radius={})
    for j, rd in enumerate(TRUE_RADII):
        v = {p: X[p][:, j] for p in X}
        row = {p: float(v[p].mean()) for p in v}
        for p in ('S', 'S_margin', 'robust'):
            row[f'{p}_worse'] = float(np.mean(v[p] > v['stay'] + 1e-9)); row[f'{p}_worse_1pp'] = float(np.mean(v[p] >= v['stay'] + 0.01))
        for p, base in (('robust', 'S_margin'), ('robust', 'S'), ('S_margin', 'S')):
            g = lambda ix, p=p, base=base, v=v: float((v['stay'][ix] - v[p][ix]).mean() / (v['stay'][ix] - v[base][ix]).mean() - 1)
            row[f'{p}_over_{base}'] = g(np.arange(len(J))); row[f'{p}_over_{base}_ci'] = ci(g)
        s['radius'][f'{rd:g}'] = row
    t = {p: float(T[p].mean()) for p in T}
    for p in T:
        if p != 'stay':
            t[f'{p}_worse'] = float(np.mean(T[p] > T['stay'] + 1e-9))
    d = lambda ix: 100 * float((T['robust'][ix] - T['S_margin'][ix]).mean())
    t['robust_minus_S_margin_pp'] = d(np.arange(len(J))); t['robust_minus_S_margin_pp_ci'] = ci(d)
    per_match = [(float(T['robust'][ix].mean()), float(T['S_margin'][ix].mean())) for ix in idx]
    t['matches_robust_below_S_margin'] = int(sum(a < b for a, b in per_match)); t['n_matches'] = len(ms)
    s['test_draws'] = t
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('plan', 'judge', 'check'))
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--every', type=int, default=EVERY); ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--match', type=int, default=None); ap.add_argument('--event', default=None, help='with --match, this one pass only (outputs end in _<match>_<event>)')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'static_margin'; out.mkdir(parents=True, exist_ok=True)
    cache = os.environ.get('NUMBA_CACHE_DIR', '')
    if a.what == 'plan':
        if OFFSIDE_TOL != MARGIN or f'tol{MARGIN:g}' not in cache:
            raise SystemExit(f'plan needs ACUP_OFFSIDE_TOL={MARGIN:g} and a NUMBA_CACHE_DIR whose path contains "tol{MARGIN:g}" (now {OFFSIDE_TOL:g}, {cache!r})')
    elif OFFSIDE_TOL != 0.2:
        raise SystemExit(f'{a.what} runs with the default offside tolerance 0.2 m (now {OFFSIDE_TOL:g})')
    passes, eng, pick = _inputs(R, 1 if a.match else a.every)
    tag = ''
    if a.match:
        pick = [j for j in pick if j[1]['match'] == a.match and j[1]['event_id'] == a.event]
        assert pick, f'{a.match} {a.event} is not in results/engine'
        tag = f'_{a.match}_{a.event}'
    t0 = time.time()
    if a.what == 'check':
        _init()
        bad = 0
        PO = pools(eng)
        for r, e, i in pick[:a.n]:
            row = plan_one((r, e, i))
            same = row['spots'] == [d['S'] for d in e['defs']]
            dj = judge_one((r, e, dict(spots=[d['S'] for d in e['defs']]), PO[(e['match'], e['event_id'])], i))
            same_j = dj['S_margin']['by_radius'] == e['by_radius']['S'] and dj['stay']['by_radius'] == e['by_radius']['stay']
            bad += not (same and same_j)
            print(f"{'ok  ' if same and same_j else 'FAIL'} {e['match']} {e['event_id']}  static search gives back the stored S {same}, judge gives back the stored values {same_j}", flush=True)
        raise SystemExit(1 if bad else 0)
    if a.what == 'plan':
        fout = out / f'spots{tag}.jsonl'; done = set(read_done(fout))
        jobs = [j for j in pick if (j[1]['match'], j[1]['event_id']) not in done]
        print(f'static plan with an offside margin of {OFFSIDE_TOL:g} m, {len(pick)} passes (one in {a.every}; {len(pick) - len(jobs)} already done), {a.workers} processes', flush=True)
        fn, mk = plan_one, lambda j: j
    else:
        if a.summary:
            print(json.dumps(summary(R, out), indent=1)); return
        S = read_done(out / f'spots{tag}.jsonl'); PO = pools(eng)
        assert all(abs(q['offside_tol'] - MARGIN) < 1e-12 for q in S.values()), 'spots.jsonl was not planned with the margin'
        fout = out / f'judged{tag}.jsonl'; done = set(read_done(fout))
        jobs = [j for j in pick if (j[1]['match'], j[1]['event_id']) not in done]
        missing = [j for j in jobs if (j[1]['match'], j[1]['event_id']) not in S]
        if missing:
            raise SystemExit(f'{len(missing)} passes have no spots in {out / f"spots{tag}.jsonl"}; run plan first')
        print(f'judging the margin plan under the usual rules, {len(pick)} passes ({len(pick) - len(jobs)} already done), {a.workers} processes', flush=True)
        fn = judge_one
        mk = lambda j: (j[0], j[1], S[(j[1]['match'], j[1]['event_id'])], PO[(j[1]['match'], j[1]['event_id'])], j[2])   # noqa: E731
    n = 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
        futs = [ex.submit(fn, mk(j)) for j in jobs]
        for fu in as_completed(futs):
            f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    if a.what == 'judge' and tag:
        print(json.dumps(list(read_done(fout).values()), indent=1))
    elif a.what == 'judge':
        print(json.dumps(summary(R, out), indent=1))


if __name__ == '__main__':
    main()
