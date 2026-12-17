"""
variant_judge.py, the main model's set-ups judged, without searching again, under every danger model variant
============================
The plans are found with the main danger model and judged with it too, so a reader may ask whether the robust plan only wins under
the judge it was built for. This run keeps the set-ups the main model found (staying put, the static plan S and the robust plan B,
lam 0.5) fixed and judges them with each danger model variant of acup.danger_params, on the 341 passes of the variant runs (one pass
in ten, results/converged/robust/dm_<variant>). It is acup.featured_models extended from one pass to 341. Each set-up is judged as
everywhere (the larger of the two reactions at the six radii, acup.multistart.judge_all) and under the test draws of real movement
(the published draws: pools from results/engine, seed 1000 plus the pass's place in params/draw_order.json). The receivers who react
are those the variant's choice model ranks first, as acup.api.stress_test does; the defenders who move are the main run's (they are
picked by distance alone). "base" is the main model on the same passes, the reference.
  run      one variant (or every one), per pass into results/robust/variant_judge/<variant>.jsonl (resumes)
  summary  per variant, at each radius the shares of passes where S and B end worse than staying put (and by a point), how much more
           danger B removes than S with a match bootstrap interval (seed 7, as acup.evidence), and the same under the test draws;
           written to results/robust/variant_judge/summary.json, which acup.evidence reads into numbers.json (keys fixed_spots.*)
  headline the line the README draws from it, over the 11 variants (base left out): the least and the most danger B removes beyond
           S after the reaction within 3.5 m, and how many variants make B end worse than staying put under the test draws about as
           often as S (in at least BACKFIRE_LIKE_S, nine tenths, of S's share of passes, and in some pass); acup.evidence writes it
           to numbers.json (keys fixed_spots_headline.*) and acup.verify recomputes it from the per-pass table; also the least and the
           most share of passes where S or B ends worse than staying put under the test draws over the two variants with no pass-line
           term (NO_LANE)

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/converged/robust/dm_success_nolane/engine_passes.jsonl (the 341 passes), results/robust/danger_model/params/<variant>/
Output  results/robust/variant_judge/<variant>.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.variant_judge run --variant all --workers 11
  PYTHONPATH=src python -u -m acup.variant_judge run --variant success_nolane --workers 11
  PYTHONPATH=src python -m acup.variant_judge summary
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import TRUE_RADII, movers
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .expected_plan import mean_draws
from .multistart import judge_all, read_done
from .real_moves import SEED0, draw_positions, places, pools

SUBSET = 'dm_success_nolane'   # every variant ran on the same 341 passes
BACKFIRE_LIKE_S = 0.9          # B backfires about as often as S under a variant when its share is at least this fraction of S's
NO_LANE = ('success_nolane', 'success_raw')   # the variants whose pass success has no pass-line term (acup.danger_models)
_M = None


def _init(params_root):
    global _M
    _M = {int(d.name): load_model(d) for d in Path(params_root).iterdir() if d.is_dir()} if params_root else None


def one(arg):
    """One pass under the loaded variant: staying put, S and B judged at the six radii and under the test draws."""
    r, spots, pool, i = arg
    cfg = Config()
    M = _M[int(r['match'])] if _M else load_model()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    ids = [int(sc.def_ids[k]) for k in dfn]
    assert sorted(ids) == sorted(int(k) for k in spots['S']), (r['match'], r['event_id'])
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=r['match'], event_id=r['event_id'], index=i, receivers=[int(sc.att_ids[k]) for k in rec])
    for name in ('stay', 'S', 'B'):
        de[dfn, :2] = act if name == 'stay' else np.array([spots[name][str(d)] for d in ids])
        out[name] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        out['test_' + name] = float(mean_draws(att, de, *args, rec, Pt))
        de[dfn, :2] = act
    return out


def variants(R):
    pr = Path(R) / 'robust' / 'danger_model' / 'params'
    return sorted(p.name for p in pr.iterdir() if p.is_dir()) if pr.exists() else []


def run(R, variant, workers):
    R = Path(R)
    out = R / 'robust' / 'variant_judge'; out.mkdir(parents=True, exist_ok=True)
    passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    E = {(e['match'], e['event_id']): e for e in eng}
    order = {(e['match'], e['event_id']): i for i, e in zip(places(eng), eng)}
    PO = pools(eng)
    B = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    keys = [(q['match'], q['event_id']) for q in map(json.loads, open(R / 'converged' / 'robust' / SUBSET / 'engine_passes.jsonl'))]
    for v in (variants(R) if variant == 'all' else [variant]):
        f = out / f'{v}.jsonl'; done = set(read_done(f)) if f.exists() else set()
        jobs = []
        for k in keys:
            if k in done:
                continue
            e = E[k]
            spots = dict(S={str(d['id']): d['S'] for d in e['defs']}, B={str(d['id']): xy for d, xy in zip(e['defs'], B[k]['spots'])})
            jobs.append((passes[k], spots, PO[k], order[k]))
        root = R / 'robust' / 'danger_model' / 'params' / v
        print(f'variant {v}: {len(jobs)} passes to judge ({len(done)} already done), {workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(root),)) as ex, open(f, 'a') as fh:
            for fu in as_completed([ex.submit(one, j) for j in jobs]):
                fh.write(json.dumps(fu.result()) + '\n'); fh.flush(); n += 1
                if n % 31 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f'  {v} {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)


def _boot_idx(match, n_boot=2000, seed=7):   # as acup.evidence._boot_idx
    ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(n_boot)]


def _ci(boot, f):
    v = [f(b) for b in boot]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def over_S(st, S, Bv):
    """How much more danger B removes than S, the ratio of the mean drops from staying put, minus one."""
    return float((st - Bv).mean() / (st - S).mean() - 1)


def worse(x, st):
    """The share of passes where a set-up ends worse than staying put (as acup.summarize, 1e-9 above)."""
    return float(np.mean(x - st > 1e-9))


def headline(variants):
    """Over the variants other than base, the least and the most of robust_over_S at 3.5 m and the variants where B backfires under the
    test draws about as often as S."""
    v = {k: e for k, e in variants.items() if k != 'base'}
    r = {k: e['radii']['3.5']['robust_over_S'] for k, e in v.items()}
    like = sorted(k for k, e in v.items() if e['test']['robust_worse'] > 0 and e['test']['robust_worse'] >= BACKFIRE_LIKE_S * e['test']['S_worse'])
    return dict(n_variants=len(v), robust_over_S_3_5_min=min(r.values()), robust_over_S_3_5_min_variant=min(r, key=r.get),
                robust_over_S_3_5_max=max(r.values()), robust_over_S_3_5_max_variant=max(r, key=r.get),
                test_n_backfire_like_S=len(like), test_backfire_like_S=like, backfire_like_S_fraction=BACKFIRE_LIKE_S,
                no_lane_variants=[k for k in NO_LANE if k in v],
                test_worse_no_lane_min=min((v[k]['test'][f] for k in NO_LANE if k in v for f in ('S_worse', 'robust_worse')), default=None),
                test_worse_no_lane_max=max((v[k]['test'][f] for k in NO_LANE if k in v for f in ('S_worse', 'robust_worse')), default=None),
                test_robust_to_S_worse={k: (e['test']['robust_worse'] / e['test']['S_worse'] if e['test']['S_worse'] > 0 else None) for k, e in v.items()})


def summary(R):
    R = Path(R)
    d = R / 'robust' / 'variant_judge'
    eng_order = [(e['match'], e['event_id']) for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))]
    out = dict(radii=list(TRUE_RADII), subset=SUBSET, variants={})
    for f in sorted(d.glob('*.jsonl')):
        rows = read_done(f)
        keys = [k for k in eng_order if k in rows]   # the order of results/engine, so the bootstrap does not hang on the order of writing
        q = [rows[k] for k in keys]
        X = {p: np.array([x[p] for x in q]) for p in ('stay', 'S', 'B')}
        T = {p: np.array([x['test_' + p] for x in q]) for p in ('stay', 'S', 'B')}
        match = np.array([k[0] for k in keys]); boot = _boot_idx(match); ms = sorted(set(match.tolist()))
        e = dict(n_passes=len(q), radii={})
        for j, rd in enumerate(TRUE_RADII):
            st, S, Bv = X['stay'][:, j], X['S'][:, j], X['B'][:, j]
            g = lambda ix, st=st, S=S, Bv=Bv: over_S(st[ix], S[ix], Bv[ix])
            e['radii'][f'{rd:g}'] = dict(stay=float(st.mean()), S=float(S.mean()), robust=float(Bv.mean()),
                                         S_worse=worse(S, st), S_worse_1pp=float(np.mean(S - st >= 0.01 - 1e-12)),
                                         robust_worse=worse(Bv, st), robust_worse_1pp=float(np.mean(Bv - st >= 0.01 - 1e-12)),
                                         robust_over_S=g(np.arange(len(q))), robust_over_S_ci=_ci(boot, g),
                                         matches_robust_below_S=int(sum(Bv[match == m].mean() < S[match == m].mean() for m in ms)))
        g = lambda ix: over_S(T['stay'][ix], T['S'][ix], T['B'][ix])
        e['test'] = dict(stay=float(T['stay'].mean()), S=float(T['S'].mean()), robust=float(T['B'].mean()), robust_over_S=g(np.arange(len(q))),
                         robust_over_S_ci=_ci(boot, g), S_worse=worse(T['S'], T['stay']), robust_worse=worse(T['B'], T['stay']),
                         matches_robust_below_S=int(sum(T['B'][match == m].mean() < T['S'][match == m].mean() for m in ms)))
        out['variants'][f.stem] = e
    (d / 'summary.json').write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('run', 'summary'))
    ap.add_argument('--results', default='results'); ap.add_argument('--variant', default='all'); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.what == 'run':
        run(a.results, a.variant, a.workers)
    s = summary(a.results)
    for v, e in s['variants'].items():
        r = e['radii']['3.5']
        print(f"{v:24s} n {e['n_passes']}  3.5 m: S worse {100 * r['S_worse']:5.1f}%  robust worse {100 * r['robust_worse']:4.1f}%  robust removes {100 * r['robust_over_S']:+5.1f}% "
              f"[{100 * r['robust_over_S_ci'][0]:+.1f}, {100 * r['robust_over_S_ci'][1]:+.1f}] more than S;  real movement {100 * e['test']['robust_over_S']:+5.1f}%", flush=True)


if __name__ == '__main__':
    main()
