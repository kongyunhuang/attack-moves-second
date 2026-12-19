"""
real_moments_test.py, do real defenders who stand further from the reply-aware advice concede shots more often (H7, H8)
============================
Two real-match checks, each run exactly as its pre-registration in docs/preregistrations.md sets it out.
  --h7  the 3,407 attacking-third passes of results/engine, at the release; the defenders are the moved ones seen by the camera,
        the reply-aware advice RA is the robust plan's spot (results/robust/blend_plan/per_pass_lam0.5.jsonl)
  --h8  every whole second of an attacking-third possession (results/robust/moments_h8/moments_h8.jsonl, acup.possession_moments);
        the defenders are the up to six outfield defenders nearest the ball that the camera saw, RA is each one's robust spot from
        acup.engine.solve_single with the others where they stood
  --h9  the same moments with the joint plans (results/robust/moments_h9/moments_h9.jsonl, acup.possession_moments_joint --coarse),
        the movers of acup.engine solved together on 2 m grids, RA the joint plan against the reply within 3.5 m, S the static joint plan
  --h9full  the same with the joint plans at the resolution of results/engine (results/robust/moments_h9_full/moments_h9_full.jsonl,
        acup.possession_moments_joint without --coarse), the moments taken in the order of moments_in.jsonl, so that a new run of the
        solver, which writes them in the order its processes finish, gives the same test
  d_RA  mean distance (m) over those defenders between the real position and RA; d_S the same to the static advice S, d_C to the
        centre c of the reachable disc (where the run was taking him)
  fake  200 fake policies, RA - c turned to the attacking direction and shuffled among all defenders of the same match (seeds 0 to
        199); the fake spot is c plus the shuffled offset
  M1    logit of lead_to_shot (the covering possession's label) on d_RA, 8 dummies of the 9 ball zones (thirds of the ball's x and of
        its y, attacking direction, over the whole sample) and the number of defenders
  M2    M1 plus d_S and d_C
  P1    M2's d_RA coefficient above 0 with its 95% interval (2000 resamples of whole matches, seed 0) above 0
  P2    M1's d_RA coefficient above the 95th percentile of the 200 fake policies' (one-sided p = (1 + fakes at or above) / 201)
The check passes when both hold. Not part of the verdict, as pre-registered: the same models on a second label (H7 whether the
pass was completed, H8 and H9 box_3s) and d over the two defenders nearest the ball. For H8 and H9 also, in robust: the shot rate by quartile
of d_RA; the intervals of M2's d_S coefficient and of the d_RA coefficient minus the d_S one (from the same resamples); M1 and M2
without the ball zones; M1 and M2 on the first moment of each possession only (the ball zones of the whole sample, the model's
standard errors); M1 and M2 leaving out one match at a time.

Input   results/engine/engine_passes.jsonl, results/passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl (--h7);
        results/robust/moments_h8/moments_h8.jsonl (--h8), results/robust/moments_h9/moments_h9.jsonl (--h9),
        results/robust/moments_h9_full/moments_h9_full.jsonl and results/robust/moments_h8/moments_in.jsonl (--h9full)
Output  results/robust/real_h7/h7_test.json, results/robust/moments_h8/h8_test.json, results/robust/moments_h9/h9_test.json,
        results/robust/moments_h9_full/h9full_test.json

Usage
  PYTHONPATH=src python -u -m acup.real_moments_test --h7
  PYTHONPATH=src python -u -m acup.real_moments_test --h8
  PYTHONPATH=src python -u -m acup.real_moments_test --h9
  PYTHONPATH=src python -u -m acup.real_moments_test --h9full
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import statsmodels.api as sm

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.1f}s] {msg}', flush=True)


def defender(d, ra, ball, sg):
    act, c, S, RA = (np.array(v, float) for v in (d['act'], d['c'], d['S'], ra))
    return dict(act=act, c=c, S=S, RA=RA, disp=(RA - c) * sg, bd=float(np.hypot(*(act - np.array(ball[:2], float)))))


def rows_h7(R):
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    blend = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    passes = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'passes.jsonl'))}
    log(f'loaded {len(eng)} engine rows, {len(blend)} robust-plan rows')
    rows = []   # one per pass with at least one detected moved defender
    for e in eng:
        k = (e['match'], e['event_id'])
        b = blend[k]
        assert len(b['spots']) == len(e['defs'])
        p = passes[k]
        sg = e['sgn']
        dd = [defender(d, ra, p['ball'], sg) for d, ra in zip(e['defs'], b['spots']) if d['det']]
        if not dd:
            continue
        rows.append(dict(match=e['match'], event=e['event_id'], sg=sg, shot=int(bool(e['lead_to_shot'])), y=int(p['y']),
                         bx=p['ball'][0] * sg, by=p['ball'][1] * sg, defs=dd))
    log(f'{len(rows)} passes with at least one detected moved defender')
    return rows


def rows_h8(R, name='moments_h8', canonical=False):
    mom = [json.loads(l) for l in open(R / 'robust' / name / f'{name}.jsonl')]
    if canonical:   # the order of moments_in.jsonl
        order = {(m['match'], m['frame']): i for i, m in enumerate(map(json.loads, open(R / 'robust' / 'moments_h8' / 'moments_in.jsonl')))}
        mom.sort(key=lambda e: order[(e['match'], e['frame'])])
    log(f'loaded {len(mom)} moments')
    rows = []   # one per moment with at least one detected defender
    for e in mom:
        sg = e['sgn']
        dd = [defender(d, d['R'], e['ball'], sg) for d in e['defs'] if d['det']]
        if not dd:
            continue
        rows.append(dict(match=e['match'], event=e['event_id'], frame=e['frame'], sg=sg, shot=int(bool(e['lead_to_shot'])),
                         y=int(bool(e['box_3s'])), bx=np.array(e['ball'][:2], float)[0] * sg, by=np.array(e['ball'][:2], float)[1] * sg, defs=dd))
    log(f'{len(rows)} moments with at least one detected defender')
    return rows


def test(rows, second, robust_looks):
    match = np.array([r['match'] for r in rows])
    shot = np.array([r['shot'] for r in rows], float)
    ycomp = np.array([r['y'] for r in rows], float)
    ndet = np.array([len(r['defs']) for r in rows], float)
    bx = np.array([r['bx'] for r in rows]); by = np.array([r['by'] for r in rows])
    qx = np.quantile(bx, [1 / 3, 2 / 3]); qy = np.quantile(by, [1 / 3, 2 / 3])
    zone = np.digitize(bx, qx) * 3 + np.digitize(by, qy)
    Z = np.zeros((len(rows), 8))
    for i, z in enumerate(zone):
        if z > 0:
            Z[i, z - 1] = 1.0

    def mean_dist(key, nearest2=False):
        out = []
        for r in rows:
            ds = r['defs']
            if nearest2:
                ds = sorted(ds, key=lambda d: d['bd'])[:2]
            out.append(np.mean([np.hypot(*(d['act'] - d[key])) for d in ds]))
        return np.array(out)

    d_RA, d_S, d_C = mean_dist('RA'), mean_dist('S'), mean_dist('c')
    log(f'mean d_RA {d_RA.mean():.3f} m, d_S {d_S.mean():.3f} m, d_C {d_C.mean():.3f} m; shot rate {shot.mean():.4f}')

    def fit(yv, cols, ix=None, zones=True, full=False):
        X = np.column_stack(cols + ([Z] if zones else []) + [ndet])
        X = sm.add_constant(X, has_constant='add')
        if ix is not None:
            X, yv = X[ix], yv[ix]
        try:
            f = sm.Logit(yv, X).fit(disp=0, maxiter=200)
            return f if full else f.params[1:1 + len(cols)]
        except Exception:
            return None if full else np.full(len(cols), np.nan)

    ms = sorted(set(match.tolist()))
    by_m = {m: np.where(match == m)[0] for m in ms}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by_m[m] for m in rng.choice(ms, len(ms))]) for _ in range(2000)]

    def pct(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], int(len(v))

    res, m2_boot = {}, {}
    for lab, yv in (('shot', shot), (second, ycomp)):
        m1 = fit(yv, [d_RA]); m2 = fit(yv, [d_RA, d_S, d_C])
        log(f'{lab}: M1 b_RA {m1[0]:+.4f}; M2 b_RA {m2[0]:+.4f} b_S {m2[1]:+.4f} b_C {m2[2]:+.4f}; resampling')
        c1, n1 = pct([fit(yv, [d_RA], ix)[0] for ix in boots])
        P = np.array([fit(yv, [d_RA, d_S, d_C], ix) for ix in boots], float)
        c2, n2 = pct(P[:, 0]); m2_boot[lab] = (m2, P)
        res[lab] = dict(M1_b_RA=float(m1[0]), M1_b_RA_ci=c1, M2_b_RA=float(m2[0]), M2_b_S=float(m2[1]), M2_b_C=float(m2[2]), M2_b_RA_ci=c2,
                        boot_ok=[n1, n2])
        log(f'{lab}: M1 ci {c1}, M2 b_RA ci {c2}')

    fakes = []   # fake policies, first label only
    for s in range(200):
        rg = np.random.default_rng(s)
        pool = {}
        for r in rows:
            pool.setdefault(r['match'], []).extend(d['disp'] for d in r['defs'])
        perm = {m: rg.permutation(len(v)) for m, v in pool.items()}
        pos = {m: 0 for m in pool}
        dF = []
        for r in rows:
            m = r['match']; ds = []
            for d in r['defs']:
                disp = pool[m][perm[m][pos[m]]]; pos[m] += 1
                ds.append(np.hypot(*(d['act'] - (d['c'] + disp * r['sg']))))
            dF.append(np.mean(ds))
        fakes.append(fit(shot, [np.array(dF)])[0])
        if (s + 1) % 50 == 0:
            log(f'fake policies {s + 1}/200')
    fakes = np.array(fakes, float)
    obs = res['shot']['M1_b_RA']
    p_perm = (1 + int(np.sum(fakes >= obs))) / 201
    res['shot'].update(fake_b_p95=float(np.nanpercentile(fakes, 95)), fake_b_mean=float(np.nanmean(fakes)), p_perm=p_perm)

    n2 = [mean_dist(k, True) for k in ('RA', 'S', 'c')]   # the two defenders nearest the ball
    res['shot_nearest2'] = dict(M1_b_RA=float(fit(shot, [n2[0]])[0]), M2=[float(v) for v in fit(shot, n2)])

    P1 = res['shot']['M2_b_RA'] > 0 and res['shot']['M2_b_RA_ci'][0] > 0
    P2 = obs > res['shot']['fake_b_p95']
    res.update(n_passes=len(rows), n_matches=len(ms), shot_rate=float(shot.mean()), mean_d=dict(RA=float(d_RA.mean()), S=float(d_S.mean()), C=float(d_C.mean())),
               P1=bool(P1), P2=bool(P2), passed=bool(P1 and P2))
    log(f'P1 {P1}, P2 {P2} (p_perm {p_perm:.3f}), passed {P1 and P2}')
    if not robust_looks:
        return res

    rb = {}
    q = np.quantile(d_RA, [.25, .5, .75]); qi = np.digitize(d_RA, q)
    rb['quartiles'] = dict(edges_m=[float(v) for v in q], shot_rate=[float(shot[qi == k].mean()) for k in range(4)], n=[int((qi == k).sum()) for k in range(4)])
    m2, P = m2_boot['shot']
    ok = np.isfinite(P).all(axis=1)
    rb['M2_b_S_ci'] = pct(P[ok, 1])[0]
    rb['M2_b_RA_minus_b_S'] = float(m2[0] - m2[1])
    rb['M2_b_RA_minus_b_S_ci'] = pct(P[ok, 0] - P[ok, 1])[0]
    rb['M2_b_RA_minus_b_S_boot_mean'] = float(np.mean(P[ok, 0] - P[ok, 1]))
    rb['boot_ok'] = int(ok.sum())
    log('resampling without the ball zones')
    nz1, nz2 = fit(shot, [d_RA], zones=False), fit(shot, [d_RA, d_S, d_C], zones=False)
    rb['no_zones'] = dict(M1_b_RA=float(nz1[0]), M1_b_RA_ci=pct([fit(shot, [d_RA], ix, zones=False)[0] for ix in boots])[0],
                          M2_b_RA=float(nz2[0]), M2_b_RA_ci=pct([fit(shot, [d_RA, d_S, d_C], ix, zones=False)[0] for ix in boots])[0])
    first = {}
    for i, r in enumerate(rows):   # the first moment of each possession among the moments tested
        k = (r['match'], r['event'])
        if k not in first or r['frame'] < rows[first[k]]['frame']:
            first[k] = i
    ix = np.array(sorted(first.values()))
    f1, f2 = fit(shot, [d_RA], ix, full=True), fit(shot, [d_RA, d_S, d_C], ix, full=True)
    rb['first_of_possession'] = dict(n=int(len(ix)), shot_rate=float(shot[ix].mean()), M1_b_RA=float(f1.params[1]), M1_b_RA_se=float(f1.bse[1]),
                                     M2_b_RA=float(f2.params[1]), M2_b_RA_se=float(f2.bse[1]))
    lomo = {}
    for m in ms:
        keep = np.where(match != m)[0]
        lomo[str(m)] = dict(M1_b_RA=float(fit(shot, [d_RA], keep)[0]), M2_b_RA=float(fit(shot, [d_RA, d_S, d_C], keep)[0]))
    rb['leave_one_match_out'] = dict(M1_b_RA_range=[min(v['M1_b_RA'] for v in lomo.values()), max(v['M1_b_RA'] for v in lomo.values())],
                                     M2_b_RA_range=[min(v['M2_b_RA'] for v in lomo.values()), max(v['M2_b_RA'] for v in lomo.values())],
                                     by_match=lomo)
    res['robust'] = rb
    log(f"robust looks: no zones M2 {rb['no_zones']['M2_b_RA']:+.3f} {rb['no_zones']['M2_b_RA_ci']}, first of possession M1 {rb['first_of_possession']['M1_b_RA']:+.3f} "
        f"(se {rb['first_of_possession']['M1_b_RA_se']:.3f}, n {len(ix)}), leave one match out M1 {rb['leave_one_match_out']['M1_b_RA_range']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--h7', action='store_true'); g.add_argument('--h8', action='store_true'); g.add_argument('--h9', action='store_true'); g.add_argument('--h9full', action='store_true')
    a = ap.parse_args()
    R = Path(a.results)
    if a.h7:
        res = test(rows_h7(R), 'completed', False); out = R / 'robust' / 'real_h7' / 'h7_test.json'
    elif a.h8:
        res = test(rows_h8(R), 'box_3s', True); out = R / 'robust' / 'moments_h8' / 'h8_test.json'
    elif a.h9:
        res = test(rows_h8(R, 'moments_h9'), 'box_3s', True); out = R / 'robust' / 'moments_h9' / 'h9_test.json'
    else:
        res = test(rows_h8(R, 'moments_h9_full', canonical=True), 'box_3s', True); out = R / 'robust' / 'moments_h9_full' / 'h9full_test.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    log(f'written {out}')


if __name__ == '__main__':
    main()
