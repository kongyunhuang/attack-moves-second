"""
backfire_explain.py, who is left open when the static plan backfires, and which single defender's move opens him
============================
For every pass where the static plan S ends worse than staying put after the reaction within --radius (judged as everywhere, the
larger of the solver's reaction and the reaction on a grid of step rad / 28; at 3.5 m the 405 passes of results/engine, at 0.875 m
those of its radius table), at the stored spots of results/engine and of the robust plan (results/robust/blend_plan/per_pass_lam0.5.jsonl)
  receivers   each option's contribution to the danger after the reaction to staying put and to S (acup.explain at the spots of the
              larger reaction) and with the attack still; the gainer is the receiver whose contribution rises most. For the gainer,
              at the actual positions, whether he is the option nearest the goal, the most dangerous option (largest contribution
              after the reaction to staying put, and with the attack still), the option nearest the ball carrier, the pass's real
              target, and detected by the camera
  defenders   for every moved defender, the distance to the ball (actual, S, robust), how far S moves him, the distance to the gainer
              and to the line from the ball to the gainer (the gainer at his actual spot, 2 m left out at each end as the lane term
              does; none when the pass is shorter than 4 m), actual and under S, whether he is the defender nearest the gainer or the
              ball at the actual positions, the danger after the reaction with S but only him back at his actual spot (revert), and
              with S but only him at his robust spot (swap, as acup.api.explain)
Nothing is searched again. The summary gives the distributions (no conclusions are drawn here): who the gainer is, which defender's
revert lowers the danger most (the culprit), how far S moved him, how much of the backfire his revert alone takes back, and the
geometry of where he stood. It also screens candidates for a featured pass (summary key candidates; the rules are in screen()).

With --variant <name>, the same under a danger model variant of acup.danger_params, on the passes of its run (one pass in ten): the
static plan and staying put of results/converged/robust/dm_<name>, judged with that variant's parameters, the backfiring passes
being those where the static plan is worse than staying put under it (the larger of the two reactions); there is no robust plan
there, so the swaps are left out.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/robust/expected_plan/per_pass.jsonl (test draws, for the screen), match files under ACUP_DATA (pitch length);
        with --variant, results/converged/robust/dm_<name>/ (engine_passes.jsonl, judged_fine_div28.jsonl) and
        results/robust/danger_model/params/<name>/
Output  results/robust/backfire_explain/per_pass_r<radius>.jsonl and summary_r<radius>.json (with --variant, <name>/ below it)

Usage
  PYTHONPATH=src python -u -m acup.backfire_explain --radius 3.5
  PYTHONPATH=src python -u -m acup.backfire_explain --radius 0.875
  PYTHONPATH=src python -m acup.backfire_explain --radius 3.5 --summary
  PYTHONPATH=src python -u -m acup.backfire_explain --radius 3.5 --variant success_lane_mid_press
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, TRUE_RADII, fine_reply, movers, steps
from .danger import danger, load_model
from .data import final_third, load_match, load_passes
from .engine import Config
from .explain import explain as contributions
from .grid_converge import CAP, reply

EPS = 1e-9


def seg_dist(p, a, b, trim=2.0):
    """Distance from p to the segment a to b with trim metres left out at each end; None when the segment is shorter than 2 * trim."""
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    L = math.hypot(bx - ax, by - ay)
    if L <= 2 * trim:
        return None
    ux, uy = (bx - ax) / L, (by - ay) / L
    t = min(max((p[0] - ax) * ux + (p[1] - ay) * uy, trim), L - trim)
    return math.hypot(p[0] - (ax + t * ux), p[1] - (ay + t * uy))


def one(r, e, bspots, M, rad, half_length):
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy(); a0 = att.copy()
    S = np.array([d['S'] for d in e['defs']]); B = np.array(bspots) if bspots is not None else None
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    agx, agy, ox, oy = steps(rad)

    def judged(pos, keep=False):
        de[dfn, :2] = pos
        own_p, fine_p = np.empty((len(rec), 2)), np.empty((len(rec), 2))
        vo = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, own_p, st)
        vf = fine_reply(att, de, args, rec, rcx, rcy, rad, cfg.att_rounds, JUDGE_DIV, fine_p, st)
        v = float(max(vo, vf)); c = None
        if keep:
            att[rec, :2] = own_p if vo >= vf else fine_p
            c = {x['id']: x['c'] for x in contributions(sc, M)['rows']}
            att[:] = a0
        de[dfn, :2] = act
        return v, c
    v0, c0 = judged(act, True); vS, cS = judged(S, True); vB = judged(B)[0] if B is not None else None
    still = {x['id']: x['c'] for x in contributions(sc, M)['rows']}   # the attack still, actual positions
    ids = set(c0) | set(cS)
    rise = {i: cS.get(i, 0.0) - c0.get(i, 0.0) for i in ids}
    g = max(rise, key=rise.get)
    pos = {int(sc.att_ids[k]): (float(att[k, 0]), float(att[k, 1])) for k in range(att.shape[0])}
    ball = (float(sc.bx), float(sc.by)); goal = (sc.sgn * half_length, 0.0)
    opts = sorted(still)   # the onside options at the actual positions
    near = lambda pts, to: min(pts, key=lambda i: math.hypot(pos[i][0] - to[0], pos[i][1] - to[1]))
    gainer = dict(id=int(g), rise=float(rise[g]), c_stay=c0.get(g, 0.0), c_S=cS.get(g, 0.0), is_option=g in still,
                  nearest_goal=bool(opts and near(opts, goal) == g), main_after_reaction=bool(max(c0, key=c0.get) == g),
                  main_still=bool(opts and max(still, key=still.get) == g), nearest_ball=bool(opts and near(opts, ball) == g),
                  is_target=bool(r['target'] == g), detected=bool(sc.att_det[list(sc.att_ids).index(g)]),
                  dist_goal=math.hypot(pos[g][0] - goal[0], pos[g][1] - goal[1]), dist_ball=math.hypot(pos[g][0] - ball[0], pos[g][1] - ball[1]))
    gp = pos[g]
    alld = [(float(de[k, 0]), float(de[k, 1])) for k in range(de.shape[0]) if not sc.def_gk[k]]
    dmin_ball_act = min(math.hypot(x - ball[0], y - ball[1]) for x, y in alld)
    near_g = min(alld, key=lambda p: math.hypot(p[0] - gp[0], p[1] - gp[1]))
    defs = []
    for q, k in enumerate(dfn):
        a, s = act[q], S[q]; b = B[q] if B is not None else s
        pr = S.copy(); pr[q] = a
        pw = S.copy(); pw[q] = b
        vr, _ = judged(pr); vw = judged(pw)[0] if B is not None else None
        defs.append(dict(id=int(sc.def_ids[k]), det=bool(sc.def_det[k]), act=[float(a[0]), float(a[1])], S=[float(s[0]), float(s[1])], B=[float(b[0]), float(b[1])],
                         move_S=float(math.hypot(*(s - a))), move_B=float(math.hypot(*(b - a))),
                         ball_act=float(math.hypot(a[0] - ball[0], a[1] - ball[1])), ball_S=float(math.hypot(s[0] - ball[0], s[1] - ball[1])),
                         ball_B=float(math.hypot(b[0] - ball[0], b[1] - ball[1])),
                         gainer_act=float(math.hypot(a[0] - gp[0], a[1] - gp[1])), gainer_S=float(math.hypot(s[0] - gp[0], s[1] - gp[1])),
                         lane_act=seg_dist(a, ball, gp), lane_S=seg_dist(s, ball, gp),
                         nearest_gainer_act=bool(abs(a[0] - near_g[0]) < 1e-9 and abs(a[1] - near_g[1]) < 1e-9),
                         nearest_ball_act=bool(abs(math.hypot(a[0] - ball[0], a[1] - ball[1]) - dmin_ball_act) < 1e-9),
                         revert=vr, swap_B=vw))
    deS = de.copy(); deS[dfn, :2] = S
    dmin_ball_S = min(math.hypot(deS[k, 0] - ball[0], deS[k, 1] - ball[1]) for k in range(de.shape[0]) if not sc.def_gk[k])
    return dict(match=e['match'], event_id=e['event_id'], radius=rad, stay=v0, S=vS, B=vB, gainer=gainer, defs=defs,
                nearest_def_to_ball=dict(act=dmin_ball_act, S=float(dmin_ball_S)), all_detected=bool(all(d['det'] for d in e['defs']) and all(x['det'] for x in e['recs'])),
                target=r['target'])


def where_to(c, r, gid):
    """Where S takes the culprit, from the record's positions: onto another attacker's line from the ball (within 2 m of it under S and at
    least 0.5 m closer than where he stood), towards the ball (at least 0.5 m closer to it), or neither."""
    ball = r['ball']; passer = r['passer']
    others = [(p[1], p[2]) for p in r['players'] if p[5] == 1 and p[6] == 0 and p[0] not in (passer, gid)]
    a, s_ = c['act'], c['S']
    onto = False
    for o in others:
        la, ls = seg_dist(a, ball, o), seg_dist(s_, ball, o)
        if la is not None and ls is not None and ls <= 2.0 and la - ls >= 0.5:
            onto = True
            break
    return dict(onto_other_lane=onto, towards_ball=c['ball_S'] <= c['ball_act'] - 0.5)


def summary(rows, records=None):
    """Distributions over the backfiring passes; the culprit is the moved defender whose revert alone lowers the danger most. With the pass
    records, also where S takes him when he leaves neither the gainer's line nor the gainer (where_to)."""
    n = len(rows)
    sh = lambda xs: dict(n=int(sum(xs)), share=float(np.mean(xs)) if len(xs) else None)
    pct = lambda v: dict(p10=float(np.percentile(v, 10)), median=float(np.median(v)), p90=float(np.percentile(v, 90)), mean=float(np.mean(v))) if len(v) else None
    G = [q['gainer'] for q in rows]
    out = dict(n_passes=n, gainer={k: sh([g[k] for g in G]) for k in ('nearest_goal', 'main_after_reaction', 'main_still', 'nearest_ball', 'is_target', 'detected', 'is_option')})
    out['gainer']['none_of_goal_main_ball'] = sh([not (g['nearest_goal'] or g['main_after_reaction'] or g['nearest_ball']) for g in G])
    cul, fix, key = [], [], []
    for q in rows:
        c = min(q['defs'], key=lambda d: d['revert'])
        bf = q['S'] - q['stay']
        cul.append(c); fix.append((q['S'] - c['revert']) / bf if bf > EPS else None)
        key.append(min(q['defs'], key=lambda d: d['swap_B']) if q['defs'][0]['swap_B'] is not None else None)
    fx = np.array([f for f in fix if f is not None])
    lane_from = [c['lane_act'] is not None and c['lane_act'] <= 2.0 and c['lane_S'] is not None and c['lane_S'] - c['lane_act'] >= 0.5 for c in cul]
    man_from = [c['nearest_gainer_act'] and c['gainer_S'] - c['gainer_act'] >= 0.5 for c in cul]
    out['culprit'] = dict(
        move_S_m=pct([c['move_S'] for c in cul]),
        revert_fixes_half=sh(list(fx >= 0.5)), revert_fixes_all=sh(list(fx >= 1 - 1e-9)), revert_share=pct(list(fx)),
        move_back_m_where_half=pct([c['move_S'] for c, f in zip(cul, fix) if f is not None and f >= 0.5]),
        nearest_ball_act=sh([c['nearest_ball_act'] for c in cul]), nearest_gainer_act=sh([c['nearest_gainer_act'] for c in cul]),
        left_lane=sh(lane_from), left_man=sh(man_from), left_lane_and_man=sh([a and b for a, b in zip(lane_from, man_from)]),
        neither=sh([not (a or b) for a, b in zip(lane_from, man_from)]),
        closer_to_ball_under_S=sh([c['ball_S'] < c['ball_act'] for c in cul]),
        lane_act_m=pct([c['lane_act'] for c in cul if c['lane_act'] is not None]), lane_S_m=pct([c['lane_S'] for c in cul if c['lane_S'] is not None]),
        gainer_act_m=pct([c['gainer_act'] for c in cul]), gainer_S_m=pct([c['gainer_S'] for c in cul]),
        is_key_defender=sh([c['id'] == k['id'] for c, k in zip(cul, key) if k is not None]))
    if records is not None:
        W = [where_to(c, records[(q['match'], q['event_id'])], q['gainer']['id']) for c, q in zip(cul, rows)]
        nei = [not (a or b) for a, b in zip(lane_from, man_from)]
        out['culprit']['elsewhere'] = dict(
            onto_other_lane=sh([w['onto_other_lane'] and n for w, n in zip(W, nei)]),
            towards_ball_only=sh([w['towards_ball'] and not w['onto_other_lane'] and n for w, n in zip(W, nei)]),
            other=sh([not w['onto_other_lane'] and not w['towards_ball'] and n for w, n in zip(W, nei)]))
        out['culprit']['onto_other_lane_any'] = sh([w['onto_other_lane'] for w in W])
        out['culprit']['towards_ball_any'] = sh([w['towards_ball'] for w in W])
    out['rules'] = dict(left_lane='within 2 m of the trimmed line from the ball to the gainer at the actual positions, and at least 0.5 m further under S',
                        left_man='the defender nearest the gainer at the actual positions, and at least 0.5 m further from him under S',
                        culprit='the moved defender whose revert alone (S with only him at his actual spot) gives the lowest danger after the reaction',
                        elsewhere='for culprits who leave neither the gainer nor his line, onto another attacker\'s line from the ball (within 2 m under S and at least 0.5 m closer), towards the ball (at least 0.5 m closer) without that, or neither')
    return out


def screen(rows, R):
    """Candidates for a featured pass. Rules: S at least 5 points worse than staying put after the reaction within 3.5 m; under the test
    draws of real movement S above staying put; the robust plan at least 5 points below staying put at 3.5 m and at least 3 points below
    under the test draws; the culprit is not the defender nearest the ball at the actual positions; under S the nearest defender to the ball
    is no further from it than at the actual positions; neither the culprit's static spot nor his robust spot, nor the key defender's,
    is 2 to 2.5 m from the ball; every moved defender and reacting receiver detected. Sorted with the gainer being the real target
    first, then by S minus staying put."""
    ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'expected_plan' / 'per_pass.jsonl'))}
    Bf = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    ring = lambda d: 2.0 <= d < 2.5
    out = []
    for q in rows:
        k = (q['match'], q['event_id']); t = ep[k]['test']; bt = Bf[k]['test']
        c = min(q['defs'], key=lambda d: d['revert']); kd = min(q['defs'], key=lambda d: d['swap_B'])
        ok = (q['S'] - q['stay'] >= 0.05 and t['S'] > t['stay'] and q['B'] <= q['stay'] - 0.05 and bt <= t['stay'] - 0.03
              and not c['nearest_ball_act'] and q['nearest_def_to_ball']['S'] <= q['nearest_def_to_ball']['act'] + 1e-9
              and not any(ring(x) for x in (c['ball_S'], c['ball_B'], kd['ball_S'], kd['ball_B'])) and q['all_detected'])
        if ok:
            fix = (q['S'] - c['revert']) / (q['S'] - q['stay'])
            out.append(dict(match=q['match'], event_id=q['event_id'], gainer=q['gainer']['id'], gainer_is_target=q['gainer']['is_target'],
                            gainer_main_after_reaction=q['gainer']['main_after_reaction'], gainer_nearest_goal=q['gainer']['nearest_goal'],
                            stay_3_5=q['stay'], S_3_5=q['S'], robust_3_5=q['B'], test=dict(stay=t['stay'], S=t['S'], S_c=t['S_c'], robust=bt),
                            culprit=dict(id=c['id'], move_S_m=c['move_S'], revert=c['revert'], revert_share=fix, ball_act=c['ball_act'], ball_S=c['ball_S'],
                                         gainer_act=c['gainer_act'], gainer_S=c['gainer_S'], lane_act=c['lane_act'], lane_S=c['lane_S']),
                            key_defender=dict(id=kd['id'], swap_B=kd['swap_B'], move_B_m=kd['move_B']),
                            moved=[dict(id=d['id'], move_S_m=round(d['move_S'], 2), move_B_m=round(d['move_B'], 2)) for d in q['defs']]))
    out.sort(key=lambda x: (not x['gainer_is_target'], -(x['S_3_5'] - x['stay_3_5'])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--radius', type=float, default=3.5); ap.add_argument('--summary', action='store_true')
    ap.add_argument('--variant', default=None, help='a danger model variant of acup.danger_params, on the passes of its run')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'backfire_explain'
    if a.variant:
        out = out / a.variant
    out.mkdir(parents=True, exist_ok=True)
    fout = out / f'per_pass_r{a.radius:g}.jsonl'
    j = TRUE_RADII.index(a.radius)
    if not a.summary:
        passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
        done = set()
        if fout.exists():
            done = {(q['match'], q['event_id']) for q in map(json.loads, open(fout))}
        if a.variant:   # the variant's static plan, its backfires judged as everywhere (the larger of the two reactions), its parameters
            vd = R / 'converged' / 'robust' / f'dm_{a.variant}'
            eng = [json.loads(l) for l in open(vd / 'engine_passes.jsonl')]
            fine = {(q['match'], q['event_id']): q for q in map(json.loads, open(vd / 'judged_fine_div28.jsonl'))}
            assert a.radius == 3.5, 'the variant runs were judged at 3.5 m'
            bf = lambda e: max(e['BR_S'], fine[(e['match'], e['event_id'])]['BR_S_f']) > max(e['BR0'], fine[(e['match'], e['event_id'])]['BR0_f']) + EPS
            B = {}
            pr = R / 'robust' / 'danger_model' / 'params' / a.variant
            models = {int(d.name): load_model(d) for d in pr.iterdir() if d.is_dir()}
        else:
            eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
            bf = lambda e: e['by_radius']['S'][j] > e['by_radius']['stay'][j] + EPS
            B = {(q['match'], q['event_id']): q['spots'] for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
            models = None
        todo = [e for e in eng if bf(e) and (e['match'], e['event_id']) not in done]
        print(f'radius {a.radius:g} m{", variant " + a.variant if a.variant else ""}, {len(todo)} backfiring passes to explain ({len(done)} done), one process', flush=True)
        M0 = load_model(); half = {}
        t0 = time.time()
        with open(fout, 'a') as f:
            for n, e in enumerate(todo, 1):
                m = e['match']
                if m not in half:
                    half[m] = load_match(m)['pitch_length'] / 2
                M = models[m] if models else M0
                q = one(passes[(m, e['event_id'])], e, B.get((m, e['event_id'])), M, a.radius, half[m])
                if not a.variant:
                    assert abs(q['stay'] - e['by_radius']['stay'][j]) < 1e-12 and abs(q['S'] - e['by_radius']['S'][j]) < 1e-12, (m, e['event_id'])
                else:
                    f_ = fine[(m, e['event_id'])]
                    assert abs(q['stay'] - max(e['BR0'], f_['BR0_f'])) < 1e-12 and abs(q['S'] - max(e['BR_S'], f_['BR_S_f'])) < 1e-12, (m, e['event_id'])
                f.write(json.dumps(q) + '\n'); f.flush()
                if n % 10 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f'  {n}/{len(todo)} passes  {el:.0f} s, about {el / n * (len(todo) - n):.0f} s left', flush=True)
    rows = [json.loads(l) for l in open(fout)]
    recs = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    s = summary(rows, recs)
    if a.radius == 3.5 and not a.variant:
        s['candidates'] = screen(rows, R)
        s['candidate_rules'] = screen.__doc__.split('Rules: ')[1].replace('\n   ', '').strip()
    (out / f'summary_r{a.radius:g}.json').write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k not in ('candidates',)}, indent=1)[:3000])
    if 'candidates' in s:
        print(f"{len(s['candidates'])} candidates")


if __name__ == '__main__':
    main()
