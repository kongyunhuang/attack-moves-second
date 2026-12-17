"""
out_of_sample.py, the stored set-ups judged again under two tests the plans were not built for
============================
Nothing is searched; the spots already stored are judged again. The set-ups are staying put, the static plan S (results/engine), the static
plan aimed at the runs S_c and the plan made for real movement E (acup.expected_plan), the robust plan B (acup.blend_plan, lam 0.5).
  pool     real movement with deviations from other matches. acup.real_moves draws each receiver's deviation from the other passes
           of the same match, the pool the robust plan's planning draws also come from. Here the pool of a pass holds the detected
           receivers of the other 19 matches only. Same seeds as the test draws (1000 plus the pass's place in
           params/draw_order.json), 20 draws per pass, stay, S, S_c, E and B. Each pass is also read with its own match's pool,
           which must give the stored test values (the check). It does within 1e-15 on 3,403 of the 3,407 passes; on four (2006229
           8_661 and 8_595, 2006363 8_584, 1953632 8_929) one of the 20 draws puts S_c or E on a jump of the danger within 1e-10 m of
           its spot, so the stored spots' rounding to 1e-4 m moves that draw, and the mean by at most 0.0054 (check_n_over_1e_9).
  centre   the reaction with each receiver's disc centred where he stood at release instead of where his run was taking him
           (the centre one second ahead). Radii 0.875 and 1.75 m; stay, S and B, judged as everywhere (the larger of the solver's
           reply and the fine reply, acup.multistart.judge_all). One pass in 25 is also judged with the run centres, which must
           give the stored values (the check).
  summary  results/robust/out_of_sample/summary.json, which acup.evidence reads into numbers.json (keys out_of_sample.*), with the
           shares of passes where each set-up ends worse than staying put (on the mean of the draws, on single draws, by a point),
           B minus S_c, S and E in points and how much more danger B removes than S_c and S (match bootstrap, seed 7, as
           acup.evidence), the matches where B is below S_c, S and E; for the centre test the same at each radius next to the
           values with the run centres on the same passes.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/expected_plan/per_pass.jsonl,
        results/robust/blend_plan/per_pass_lam0.5.jsonl
Output  results/robust/out_of_sample/pool.jsonl, centre.jsonl (pass by pass, a run started again skips passes already written)
        and summary.json

Usage
  PYTHONPATH=src python -u -m acup.out_of_sample pool --workers 11
  PYTHONPATH=src python -u -m acup.out_of_sample centre --workers 11
  PYTHONPATH=src python -u -m acup.out_of_sample summary
  (--limit N runs the first N passes only, for timing)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, TRUE_RADII, fine_reply, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, reply
from .real_moves import DRAWS, SEED0, deviations, draw_positions, places, pools

POOL_PLANS = ('stay', 'S', 'S_c', 'E', 'B')
CENTRE_PLANS = ('stay', 'S', 'B')
CENTRE_RADII = (0.875, 1.75)
CHECK_EVERY = 25
_M = None


def _init():
    global _M
    _M = load_model()


def other_pools(eng):
    """For every pass, the real deviations of the detected receivers of the passes of the other matches, in the order of results/engine."""
    by_match = {}
    for e in eng:
        by_match.setdefault(e['match'], []).extend(deviations(e))
    other = {m: np.array([d for m2, ds in by_match.items() if m2 != m for d in ds]) for m in by_match}
    return {(e['match'], e['event_id']): other[e['match']] for e in eng}


def _setup(r, e):
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    assert [int(sc.att_ids[k]) for k in rec] == [q['id'] for q in e['recs']]
    return cfg, sc, args, dfn, rec, rcx, rcy


def one_pool(arg):
    r, e, pool_same, pool_other, seed, sp, want = arg
    cfg, sc, args, dfn, rec, rcx, rcy = _setup(r, e)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy(); a0 = att[rec, :2].copy()
    spots = dict(stay=act, S=np.array([d['S'] for d in e['defs']]), **{k: np.array(v) for k, v in sp.items()})

    def drawn(pool):
        out = {p: [] for p in POOL_PLANS}
        for P in draw_positions(pool, sc.sgn, rcx, rcy, seed):
            att[rec, :2] = P
            for p in POOL_PLANS:
                de[dfn, :2] = spots[p]
                out[p].append(float(danger(att, de, *args)))
            de[dfn, :2] = act
        att[rec, :2] = a0
        return out
    same = {p: float(np.mean(v)) for p, v in drawn(pool_same).items()}
    other = drawn(pool_other)
    return dict(match=e['match'], event_id=e['event_id'], other=other, same=same,
                check_max_abs=float(max(abs(same[p] - want[p]) for p in POOL_PLANS)))


def judge_at(att, de, args, rec, cx, cy, cfg, tmp, st, radii):
    """The judge of acup.multistart.judge_all at the given radii, with the receivers' discs centred at (cx, cy)."""
    out = []
    for rd in radii:
        agx, agy, ox, oy = steps(rd)
        own = reply(att, de, *args, rec, cx, cy, agx, agy, cfg.att_rounds, True, ox, oy, rd, CAP, tmp, st)
        fine = fine_reply(att, de, args, rec, cx, cy, rd, cfg.att_rounds, JUDGE_DIV, tmp, st)
        out.append(float(max(own, fine)))
    return out


def one_centre(arg):
    r, e, b_spots, check, want = arg
    cfg, sc, args, dfn, rec, rcx, rcy = _setup(r, e)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    cx, cy = att[rec, 0].copy(), att[rec, 1].copy()   # where each receiver stood at release
    spots = dict(stay=act, S=np.array([d['S'] for d in e['defs']]), B=np.array(b_spots))
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    row = dict(match=e['match'], event_id=e['event_id'], release={}, radii=list(CENTRE_RADII))
    if check:
        row['run_check'] = {}
    for p in CENTRE_PLANS:
        de[dfn, :2] = spots[p]
        row['release'][p] = judge_at(att, de, args, rec, cx, cy, cfg, tmp, st, CENTRE_RADII)
        if check:
            row['run_check'][p] = judge_at(att, de, args, rec, rcx, rcy, cfg, tmp, st, CENTRE_RADII)
        de[dfn, :2] = act
    if check:
        row['check_max_abs'] = float(max(abs(a - b) for p in CENTRE_PLANS for a, b in zip(row['run_check'][p], want[p])))
    return row


def _done(f):
    return {(q['match'], q['event_id']) for q in map(json.loads, open(f))} if f.exists() else set()


def _load(R):
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'expected_plan' / 'per_pass.jsonl'))}
    bp = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    return passes, eng, ep, bp


def run(R, which, workers, limit=None):
    out = R / 'robust' / 'out_of_sample'; out.mkdir(parents=True, exist_ok=True)
    passes, eng, ep, bp = _load(R)
    fout = out / f'{which}.jsonl'; done = _done(fout)
    pl = places(eng)
    if which == 'pool':
        PS, PO = pools(eng), other_pools(eng)
        jobs = []
        for i, e in zip(pl, eng):
            k = (e['match'], e['event_id'])
            if k in done:
                continue
            sp = dict(S_c=ep[k]['spots']['S_c'], E=ep[k]['spots']['E'], B=bp[k]['spots'])
            want = dict(ep[k]['test'], B=bp[k]['test'])
            jobs.append((passes[k], e, PS[k], PO[k], SEED0 + i, sp, want))
        fn = one_pool
        print(f'pool: {len(eng)} passes ({len(done)} already done), {DRAWS} draws, own-match pools {min(len(v) for v in PS.values())} to '
              f'{max(len(v) for v in PS.values())} deviations, other-match pools {min(len(v) for v in PO.values())} to {max(len(v) for v in PO.values())}', flush=True)
    else:
        j35 = {rd: TRUE_RADII.index(rd) for rd in CENTRE_RADII}
        jobs = []
        for i, e in zip(pl, eng):
            k = (e['match'], e['event_id'])
            if k in done:
                continue
            want = {p: [e['by_radius'][p][j35[rd]] for rd in CENTRE_RADII] for p in ('stay', 'S')}
            want['B'] = [bp[k]['by_radius'][j35[rd]] for rd in CENTRE_RADII]
            jobs.append((passes[k], e, bp[k]['spots'], i % CHECK_EVERY == 0, want))
        fn = one_centre
        print(f'centre: {len(eng)} passes ({len(done)} already done), radii {CENTRE_RADII}, one in {CHECK_EVERY} also with the run centres', flush=True)
    if limit:
        jobs = jobs[:limit]
    t0 = time.time(); n = 0; worst = 0.0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex, open(fout, 'a') as f:
        futs = [ex.submit(fn, j) for j in jobs]
        for fu in as_completed(futs):
            q = fu.result(); f.write(json.dumps(q) + '\n'); f.flush(); n += 1
            worst = max(worst, q.get('check_max_abs', 0.0))
            if n % 50 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left, largest check difference {worst:.2e}', flush=True)
    print(f'written {fout} in {time.time() - t0:.0f} s', flush=True)


def _boot_idx(match, n_boot=2000, seed=7):   # as acup.evidence._boot_idx
    ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(n_boot)]


def _ci(boot, f):
    v = [f(b) for b in boot]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def _block(X, match, boot, Xd=None):
    """Means, shares worse than staying put, B against S_c, S and E. X {plan: per-pass values}, Xd {plan: passes x draws}."""
    ms = sorted(set(match.tolist())); all_ = np.arange(len(match))
    b = {p: float(v.mean()) for p, v in X.items()}
    for p in X:
        if p == 'stay':
            continue
        b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01 - 1e-12))
        if Xd is not None:
            b[p + '_worse_draws'] = float(np.mean(Xd[p] > Xd['stay'] + 1e-9)); b[p + '_worse_draws_1pp'] = float(np.mean(Xd[p] >= Xd['stay'] + 0.01 - 1e-12))
    for o in [o for o in ('S_c', 'S', 'E') if o in X]:
        d = lambda ix, o=o: float((X['B'][ix] - X[o][ix]).mean() * 100)
        g = lambda ix, o=o: float((X['stay'][ix] - X['B'][ix]).mean() / (X['stay'][ix] - X[o][ix]).mean() - 1)
        b[f'robust_minus_{o}_pp'] = d(all_); b[f'robust_minus_{o}_pp_ci'] = _ci(boot, d)
        b[f'robust_over_{o}'] = g(all_); b[f'robust_over_{o}_ci'] = _ci(boot, g)
        b[f'matches_robust_below_{o}'] = int(sum(X['B'][match == m].mean() < X[o][match == m].mean() for m in ms))
    b['n_matches'] = len(ms)
    return b


def summary(R):
    out = R / 'robust' / 'out_of_sample'
    eng_order = [(e['match'], e['event_id']) for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))]
    s = {}
    fp = out / 'pool.jsonl'
    if fp.exists():
        rows = {(q['match'], q['event_id']): q for q in map(json.loads, open(fp))}
        keys = [k for k in eng_order if k in rows]   # the order of results/engine, so the bootstrap does not hang on the order of writing
        match = np.array([k[0] for k in keys]); boot = _boot_idx(match)
        Xd = {p: np.array([rows[k]['other'][p] for k in keys]) for p in POOL_PLANS}
        same = {p: np.array([rows[k]['same'][p] for k in keys]) for p in POOL_PLANS}
        s['pool'] = dict(n_passes=len(keys), draws=DRAWS, check_max_abs=float(max(rows[k]['check_max_abs'] for k in keys)),
                         check_n_over_1e_9=int(sum(rows[k]['check_max_abs'] > 1e-9 for k in keys)),
                         other_matches=_block({p: v.mean(1) for p, v in Xd.items()}, match, boot, Xd), own_match=_block(same, match, boot))
    fc = out / 'centre.jsonl'
    if fc.exists():
        rows = {(q['match'], q['event_id']): q for q in map(json.loads, open(fc))}
        keys = [k for k in eng_order if k in rows]
        eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
        bp = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
        match = np.array([k[0] for k in keys]); boot = _boot_idx(match)
        chk = [rows[k]['check_max_abs'] for k in keys if 'check_max_abs' in rows[k]]
        c = dict(n_passes=len(keys), n_checked=len(chk), check_max_abs=float(max(chk)) if chk else None, radii={})
        for j, rd in enumerate(CENTRE_RADII):
            X = {p: np.array([rows[k]['release'][p][j] for k in keys]) for p in CENTRE_PLANS}
            jr = TRUE_RADII.index(rd)
            Y = {p: np.array([eng[k]['by_radius'][p][jr] for k in keys]) for p in ('stay', 'S')}
            Y['B'] = np.array([bp[k]['by_radius'][jr] for k in keys])
            c['radii'][f'{rd:g}'] = dict(release_centre=_block(X, match, boot), run_centre=_block(Y, match, boot))
        s['centre'] = c
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('pool', 'centre', 'summary'))
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None, help='the first N passes only, for timing')
    a = ap.parse_args()
    R = Path(a.results)
    if a.what != 'summary':
        run(R, a.what, a.workers, a.limit)
    s = summary(R)
    print(json.dumps(s, indent=1)[:6000])


if __name__ == '__main__':
    main()
