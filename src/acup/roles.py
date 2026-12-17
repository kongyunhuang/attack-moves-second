"""
roles.py, how the static plan and the robust plan move defenders, by the defender's position
============================
For every moved defender of every analysed pass (results/engine), his position comes from the match file (player_role of
<match>_match.json, SkillCorner's role for the match, one per player). Positions are grouped: centre-back (CB, LCB, RCB), full-back
(LB, RB, LWB, RWB), defensive midfielder (DM, LDM, RDM), wide midfielder (LM, RM), attacking midfielder (AM), wide attacker (LW, RW, LF,
RF), centre-forward (CF). For each plan (the static plan S of results/engine, the robust plan of results/robust/blend_plan) and each
group it reports, in metres:
  move        how far the plan moves him from where he stood
  to_goal     the part of the move towards his own goal line (along the length of the pitch, attacking direction)
  to_ball     the part of the move towards the ball (onto the line from where he stood to the ball)
  outward     the part of the move towards the nearer touchline (away from the long axis)
  lane        how much nearer (negative) or further (positive) he ends from the line from the ball to the main threat, against where he
              stood; the main threat is the receiver with the largest share of the danger after the reaction to staying put
              (acup.mechanisms, results/mechanisms/features.jsonl), at his place at release, the line with no end left out
and how the moves split by their main direction: a move of at least MOVE_M is put with the direction it is closest to (towards his
goal, towards the ball, towards the touchline, or back, away from all three, by the largest cosine), a shorter one counts as standing.
Intervals resample the 20 matches 2,000 times (seed 7, as acup.evidence). One role per player for the match, so a player who changed
position during it keeps his starting one.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/mechanisms/features.jsonl, <ACUP_DATA>/matches/<match>/<match>_match.json
Output  results/robust/roles/summary.json, which acup.evidence reads into numbers.json (keys roles.*)

Usage
  ACUP_DATA=~/Data/sports_data_media/skillcorner_opendata PYTHONPATH=src python -u -m acup.roles
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import data_root

GROUPS = {'centre_back': ('CB', 'LCB', 'RCB'), 'full_back': ('LB', 'RB', 'LWB', 'RWB'), 'defensive_mid': ('DM', 'LDM', 'RDM'),
          'wide_mid': ('LM', 'RM'), 'attacking_mid': ('AM',), 'wide_attacker': ('LW', 'RW', 'LF', 'RF'), 'centre_forward': ('CF',)}
GROUP_OF = {a: g for g, acr in GROUPS.items() for a in acr}
MOVE_M = 0.5
DIRS = ('to_goal', 'to_ball', 'outward', 'back')
N_BOOT, SEED = 2000, 7


def seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2, 0.0), 1.0)
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def collect(R, root):
    passes = {(r['match'], r['event_id']): r for r in map(json.loads, open(R / 'passes.jsonl'))}
    B = {(q['match'], q['event_id']): q['spots'] for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    main = {(q['match'], q['event_id']): q['main'] for q in map(json.loads, open(R / 'mechanisms' / 'features.jsonl'))}
    roles = {}
    rows, missing = [], defaultdict(int)
    for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl')):
        k = (e['match'], e['event_id']); r = passes[k]
        if e['match'] not in roles:
            mj = json.loads((Path(root) / 'matches' / str(e['match']) / f"{e['match']}_match.json").read_text())
            roles[e['match']] = {p['id']: p['player_role']['acronym'] for p in mj['players']}
        sg = r['sgn']; bx, by = r['ball']
        pos = {p[0]: (p[1], p[2]) for p in r['players']}
        m = main.get(k)
        mt = pos.get(m) if m is not None else None
        for i, d in enumerate(e['defs']):
            g = GROUP_OF.get(roles[e['match']].get(d['id']))
            if g is None:
                missing[roles[e['match']].get(d['id'], 'none')] += 1
                continue
            ax, ay = d['act']
            row = dict(match=e['match'], group=g)
            for name, spot in (('S', d['S']), ('B', B[k][i])):
                dx, dy = spot[0] - ax, spot[1] - ay
                mv = math.hypot(dx, dy)
                u_goal = (sg, 0.0)                                                    # own goal line is at +x in the attacking direction
                bl = math.hypot(bx - ax, by - ay); u_ball = ((bx - ax) / bl, (by - ay) / bl) if bl > 0 else (0.0, 0.0)
                u_out = (0.0, 1.0 if ay >= 0 else -1.0)                               # towards the nearer touchline
                comp = {'to_goal': dx * u_goal[0] + dy * u_goal[1], 'to_ball': dx * u_ball[0] + dy * u_ball[1], 'outward': dx * u_out[0] + dy * u_out[1]}
                if mv < MOVE_M:
                    cls = 'stands'
                else:
                    cs = {c: v / mv for c, v in comp.items()}
                    best = max(cs, key=cs.get)
                    cls = best if cs[best] > 0 else 'back'
                row[name] = dict(move=mv, **comp, cls=cls,
                                 lane=(seg_dist(spot, (bx, by), mt) - seg_dist((ax, ay), (bx, by), mt)) if mt else None)
            rows.append(row)
    return rows, dict(missing)


def summarise(rows):
    ms = sorted({q['match'] for q in rows})
    rng = np.random.default_rng(SEED); draws = [rng.choice(len(ms), len(ms)) for _ in range(N_BOOT)]
    out = dict(n=len(rows), move_m=MOVE_M, groups={})

    def stat(vals_by_match):
        allv = [v for m in ms for v in vals_by_match.get(m, [])]
        if not allv:
            return dict(n=0)
        boot = []
        for b in draws:
            vv = [v for j in b for v in vals_by_match.get(ms[j], [])]
            if vv:
                boot.append(float(np.mean(vv)))
        return dict(n=len(allv), mean=float(np.mean(allv)), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    for g in list(GROUPS) + ['all']:
        qs = [q for q in rows if g == 'all' or q['group'] == g]
        if not qs:
            continue
        e = dict(n=len(qs))
        for plan in ('S', 'B'):
            p = {}
            for f in ('move', 'to_goal', 'to_ball', 'outward', 'lane'):
                by = defaultdict(list)
                for q in qs:
                    if q[plan][f] is not None:
                        by[q['match']].append(q[plan][f])
                p[f] = stat(by)
            p['direction_share'] = {c: float(np.mean([q[plan]['cls'] == c for q in qs])) for c in DIRS + ('stands',)}
            e[plan] = p
        by = defaultdict(list)   # the robust plan's spot against the static plan's, for the same defender: how much further it keeps him from the line
        for q in qs:
            if q['S']['lane'] is not None:
                by[q['match']].append(q['B']['lane'] - q['S']['lane'])
        e['lane_robust_minus_static'] = stat(by)
        out['groups'][g] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'roles'
    need = [R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl', R / 'mechanisms' / 'features.jsonl']
    if not all(p.exists() for p in need):
        print('roles left out, missing ' + ', '.join(str(p) for p in need if not p.exists()))
        return
    out.mkdir(parents=True, exist_ok=True)
    rows, missing = collect(R, data_root())
    s = summarise(rows); s['roles_left_out'] = missing
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    for g, e in s['groups'].items():
        print(f"{g:15s} n {e['n']:5d}  move S {e['S']['move']['mean']:.2f} B {e['B']['move']['mean']:.2f}  to goal S {e['S']['to_goal']['mean']:+.2f} B {e['B']['to_goal']['mean']:+.2f}  "
              f"to ball S {e['S']['to_ball']['mean']:+.2f} B {e['B']['to_ball']['mean']:+.2f}  outward S {e['S']['outward']['mean']:+.2f} B {e['B']['outward']['mean']:+.2f}  "
              f"lane S {e['S']['lane']['mean']:+.2f} B {e['B']['lane']['mean']:+.2f}", flush=True)
    print('roles left out', missing)
    print(f'written {out}')


if __name__ == '__main__':
    main()
