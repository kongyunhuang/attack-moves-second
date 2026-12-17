"""
movement.py, real movement test, is the real defender's position at the moment of the pass closer to the robust optimum R or the static optimum S
============================
For each moved defender detected at the moment of the pass, the disc centre c (position T seconds before the pass plus velocity times T), the actual position a, S and R all come from the what-if results.
The two metrics are the same as in acup.summarize.
  cos_diff   cosine of the actual displacement a - c with R - c, minus its cosine with S - c (not counted if either vector is shorter than 0.3 m)
  closer_R   share of cases where a is closer to R than to S, when S and R are more than 1.5 m apart (a tie counts 0.5, see acup.summarize.closer)
To check whether the point above 50% is real, four controls are given, using only defenders whose S and R are more than 1.5 m apart.
  stand      a replaced by c (keep running in the original direction and speed, no adjustment)
  disc       expected share of being closer to R when a is uniform in the reachable disc (the area of the disc cut by the perpendicular bisector of S and R, computed exactly)
  shuffle    the actual displacement of each defender (rotated to the attacking direction) is swapped at random to another defender, 200 times, which keeps the common trend of "which way defenders generally adjust"
  prev_sec   placebo, uses the adjustment one second earlier (2 s to 1 s before the pass) in place of the last second, to see whether the last second adds alignment
Also reported are how many metres R is on average biased from S towards the own goal and towards the ball, and which way the actual adjustment points on average, to explain why the shuffle control is above the uniform control.
Also a is replaced by the actual position 0.3 s and 0.5 s after the pass; groups by match, defensive phase, half and distance rank to the ball (the rank groups also get intervals and are exploratory);
and only passes where every player was detected at the moment of the pass.
Intervals are the 2.5 and 97.5 percentiles of 2000 resamples by match (random seed 0).

Input  engine_passes.jsonl (acup.engine), passes.jsonl (acup.data), prev_states.jsonl (acup.data prev)
Output  a dict, printed when run from the command line and written to <engine dir>/movement.json

Usage
  PYTHONPATH=src python -m acup.movement results/engine/engine_passes.jsonl results/passes.jsonl results/prev_states.jsonl
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import final_third, load_passes
from .summarize import TIE_TOL, closer

FAR = 1.5
SHORT = 0.3


def _cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return np.nan if nu < SHORT or nv < SHORT else float(u @ v / (nu * nv))


def _closer(a, S, R):
    return closer(float(np.linalg.norm(a - R)), float(np.linalg.norm(a - S)))


def disc_share_R(c, rad, S, R):
    """Share of the area of the disc with centre c and radius rad that is closer to R than to S."""
    u = (R - S) / np.linalg.norm(R - S)
    h = float((c - (S + R) / 2) @ u)           # which side of the bisector c is on and how far, positive is the R side
    if h >= rad:
        return 1.0
    if h <= -rad:
        return 0.0
    a = -h
    return (rad * rad * math.acos(a / rad) - a * math.sqrt(rad * rad - a * a)) / (math.pi * rad * rad)


def defender_rows(rows, passes_path, prev_path, rad=3.5, T=1.0):
    """One row per moved defender detected at the moment of the pass."""
    ft = final_third(load_passes(passes_path))
    pv = load_passes(prev_path)
    assert len(pv) == len(ft)
    out = []
    for q in rows:
        r = ft[q['idx']]; ps = pv[q['idx']]
        assert (r['match'], r['event_id']) == (q['match'], q['event_id'])
        nxt = {k: {p[0]: np.array(p[1:3]) for p in r['players_next'].get(k, [])} for k in ('3', '5')}
        p10 = {p[0]: np.array(p[1:3]) for p in ps['10']}
        p20 = {p[0]: (np.array(p[1:3]), np.array(p[3:5])) for p in ps['20']}
        all_det = all(d['det'] for d in q['defs']) and all(x['det'] for x in q['recs'])
        order = sorted(range(len(q['defs'])), key=lambda k: np.hypot(q['defs'][k]['act'][0] - r['ball'][0],
                                                                   q['defs'][k]['act'][1] - r['ball'][1]))
        rank = {k: i + 1 for i, k in enumerate(order)}
        for k, d in enumerate(q['defs']):
            if not d['det']:
                continue
            c, a, S, R = (np.array(d[x]) for x in ('c', 'act', 'S', 'R'))
            row = dict(match=q['match'], idx=q['idx'], id=d['id'], sgn=q['sgn'], period=q['period'],
                       phase=r.get('phase_def') or 'unknown', rank=rank[k], all_det=all_det,
                       sr=float(np.linalg.norm(S - R)), c=c, a=a, S=S, R=R)
            row['cosS'], row['cosR'] = _cos(a - c, S - c), _cos(a - c, R - c)
            # After rotating to the attacking direction (x towards the defending team's own goal), metres of R - S and of the actual displacement towards the own goal and towards the ball
            cn = c * q['sgn']
            tg = np.array([52.5, 0.0]) - cn; tg /= np.linalg.norm(tg)
            tb = np.array(r['ball']) * q['sgn'] - cn; tb /= max(np.linalg.norm(tb), 1e-9)
            row['rs_goal'], row['rs_ball'] = float((R - S) * q['sgn'] @ tg), float((R - S) * q['sgn'] @ tb)
            row['dev_goal'], row['dev_ball'] = float((a - c) * q['sgn'] @ tg), float((a - c) * q['sgn'] @ tb)
            row['closerR'] = _closer(a, S, R)
            row['stand'] = _closer(c, S, R)
            row['disc'] = disc_share_R(c, rad, S, R) if row['sr'] > 0 else np.nan
            for k3 in ('3', '5'):
                an = nxt[k3].get(d['id'])
                row[f'closerR_{k3}'] = np.nan if an is None else _closer(an, S, R)
                row[f'cos_diff_{k3}'] = np.nan if an is None else _cos(an - c, R - c) - _cos(an - c, S - c)
            if d['id'] in p10 and d['id'] in p20:
                p2, v2 = p20[d['id']]
                ap = c + (p10[d['id']] - (p2 + v2 * T))
                row['prev_sec'] = _closer(ap, S, R)
                row['cos_diff_prev'] = _cos(ap - c, R - c) - _cos(ap - c, S - c)
            else:
                row['prev_sec'] = np.nan; row['cos_diff_prev'] = np.nan
            out.append(row)
    D = pd.DataFrame(out)
    D['cos_diff'] = D.cosR - D.cosS
    return D


def _boot(df, f, n_boot=2000, seed=0):
    ms = sorted(df.match.unique())
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        pick = rng.choice(ms, len(ms))
        s = pd.concat([df[df.match == m] for m in pick])
        v.append(f(s))
    return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]


def _cos_rows(U, W):
    nu, nw = np.linalg.norm(U, axis=1), np.linalg.norm(W, axis=1)
    out = (U * W).sum(1) / np.maximum(nu * nw, 1e-12)
    out[(nu < SHORT) | (nw < SHORT)] = np.nan
    return out


def _shuffle(D, n=200, seed=0):
    """Swap the actual displacements between players after rotating them to the attacking direction, and return the closer_R share of each shuffle (players with S and R more than 1.5 m apart) and the mean cos_diff."""
    rng = np.random.default_rng(seed)
    dev = np.stack([(a - c) * s for a, c, s in zip(D.a, D.c, D.sgn)])
    C, S, R, sg = np.stack(D.c), np.stack(D.S), np.stack(D.R), D.sgn.values[:, None]
    far = D.sr.values > FAR
    cl, cd = [], []
    for _ in range(n):
        A = C + dev[rng.permutation(len(dev))] * sg
        dR, dS = np.linalg.norm(A - R, axis=1), np.linalg.norm(A - S, axis=1)
        cl.append(float(np.mean(np.where(np.abs(dR - dS) <= TIE_TOL, 0.5, (dR < dS).astype(float))[far])))
        cd.append(float(np.nanmean(_cos_rows(A - C, R - C) - _cos_rows(A - C, S - C))))
    return cl, cd


def movement(rows, passes_path, prev_path, rad=3.5, T=1.0, n_boot=2000):
    D = defender_rows(rows, passes_path, prev_path, rad, T)
    F = D[D.sr > FAR]
    sh, sh_cd = _shuffle(D)
    res = dict(
        n_defenders=int(len(D)), n_far=int(len(F)),
        cos_diff=float(D.cos_diff.mean()), cos_diff_ci=_boot(D, lambda s: s.cos_diff.mean(), n_boot),
        closer_R=float(F.closerR.mean()), closer_R_ci=_boot(F, lambda s: s.closerR.mean(), n_boot),
        null_stand=float(F.stand.mean()), null_disc=float(F.disc.mean()),
        null_shuffle=float(np.mean(sh)), null_shuffle_range=[round(float(np.percentile(sh, 2.5)), 4), round(float(np.percentile(sh, 97.5)), 4)],
        null_shuffle_share_at_or_above=float(np.mean(np.array(sh) >= float(F.closerR.mean()))),
        cos_diff_null_shuffle=float(np.mean(sh_cd)),
        cos_diff_null_shuffle_range=[round(float(np.percentile(sh_cd, 2.5)), 4), round(float(np.percentile(sh_cd, 97.5)), 4)],
        cos_diff_null_shuffle_share_at_or_above=float(np.mean(np.array(sh_cd) >= float(D.cos_diff.mean()))),
        closer_R_minus_disc=float((F.closerR - F.disc).mean()), closer_R_minus_disc_ci=_boot(F, lambda s: (s.closerR - s.disc).mean(), n_boot),
        closer_R_minus_stand=float((F.closerR - F.stand).mean()), closer_R_minus_stand_ci=_boot(F, lambda s: (s.closerR - s.stand).mean(), n_boot),
        prev_sec=float(F.prev_sec.mean()), n_prev_sec=int(F.prev_sec.notna().sum()),
        closer_R_minus_prev_sec=float((F.closerR - F.prev_sec).mean()),
        closer_R_minus_prev_sec_ci=_boot(F[F.prev_sec.notna()], lambda s: (s.closerR - s.prev_sec).mean(), n_boot),
        cos_diff_prev=float(D.cos_diff_prev.mean()), cos_diff_prev_ci=_boot(D, lambda s: s.cos_diff_prev.mean(), n_boot),
    )
    for k in ('3', '5'):
        res[f'closer_R_next{k}'] = float(F[f'closerR_{k}'].mean())
        res[f'closer_R_next{k}_ci'] = _boot(F, lambda s: s[f'closerR_{k}'].mean(), n_boot)
        res[f'cos_diff_next{k}'] = float(D[f'cos_diff_{k}'].mean())
        res[f'cos_diff_next{k}_ci'] = _boot(D, lambda s: s[f'cos_diff_{k}'].mean(), n_boot)
    res.update(far_R_minus_S_to_goal_m=float(F.rs_goal.mean()), far_R_minus_S_to_ball_m=float(F.rs_ball.mean()),
               far_R_minus_S_to_goal_ci=_boot(F, lambda s: s.rs_goal.mean(), n_boot),
               far_R_minus_S_to_ball_ci=_boot(F, lambda s: s.rs_ball.mean(), n_boot),
               dev_to_goal_m=float(D.dev_goal.mean()), dev_to_ball_m=float(D.dev_ball.mean()))
    A = F[F.all_det]
    res.update(all_det_n=int(len(A)), all_det_closer_R=float(A.closerR.mean()), all_det_disc=float(A.disc.mean()),
               all_det_closer_R_ci=_boot(A, lambda s: s.closerR.mean(), n_boot))

    def grp(col):
        g = F.groupby(col, observed=False).agg(n=('closerR', 'size'), closer_R=('closerR', 'mean'), disc=('disc', 'mean'))
        g['cos_diff'] = D.groupby(col, observed=False).cos_diff.mean()
        return {str(k): {kk: (int(v) if kk == 'n' else round(float(v), 4)) for kk, v in r.items()} for k, r in g.iterrows()}

    F = F.assign(rank_band=pd.cut(F['rank'], [0, 1, 3, 6], labels=['1', '2-3', '4-6']))
    D = D.assign(rank_band=pd.cut(D['rank'], [0, 1, 3, 6], labels=['1', '2-3', '4-6']))
    for col in ('match', 'phase', 'period', 'rank_band'):
        res[f'by_{col}'] = grp(col)
    res['by_rank_band_ci'] = {str(b): dict(closer_R_minus_disc=_boot(F[F.rank_band == b], lambda s: (s.closerR - s.disc).mean(), n_boot),
                                           cos_diff=_boot(D[D.rank_band == b], lambda s: s.cos_diff.mean(), n_boot))
                              for b in ('1', '2-3', '4-6')}
    bm = res['by_match']
    res['matches_above_disc'] = int(sum(v['closer_R'] > v['disc'] for v in bm.values()))
    return res


if __name__ == '__main__':
    p = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(p)]
    info = json.loads((p.parent / 'run_info.json').read_text())['config']
    s = movement(rows, sys.argv[2], sys.argv[3], rad=info['rad'], T=info['T'])
    (p.parent / 'movement.json').write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in s.items() if not k.startswith('by_')}, indent=1, ensure_ascii=False))
