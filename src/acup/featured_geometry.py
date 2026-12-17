"""
featured_geometry.py, everything the featured pass's figure draws and its caption quotes (docs/figures/fig1_pitch.png, Figure 1 of the technical report), in one file
============================
For the featured pass (cases.FEATURED[0], or --match and --event): every player at the release (id, name, team, attacking or not,
position, in the SkillCorner pitch frame, with the attacking direction sgn), the ball and the passer; the six moved defenders' spots
where they stood, under the static plan (results/engine) and under the robust plan (results/robust/blend_plan, lam 0.5); for each of
the three set-ups, the four reacting receivers' spots after the attack's reply within 0.875 m (the larger of the solver's reply and
the reply on a grid of step rad / 28, as every value is judged) and each receiver's choice probability, chance of the pass arriving,
threat and contribution (their product, acup.explain), with the receiver whose contribution rises most from staying put to the static
plan; for each reacting receiver the centre of his reachable disc (where his run was taking him, his position one second before the
release plus his velocity then, acup.reach.centres), the radii 0.875 and 3.5 m, his position one second before the release, his
position at the release and how far each spot is from the centre (a reaction lets him stay where he stood at the release or move to a
point within the radius of the centre, acup.reply.best_response); the defending goalkeeper and his distance to the main threat's spots;
the main threat (the largest contribution after the reply to staying put); under each set-up the defender nearest the line from
the ball to the main threat's spot after the reply, and how far (2 m left out at each end), among the outfield defenders and among
all defenders with the goalkeeper, as the lane term counts them (acup.danger.lane_dist_mid, capped at 4 m); under the robust plan the
defender nearest the line the static plan opens (from the ball to the main threat's spot after his reply to the static plan), how far
(2 m left out at each end), where along the line he stands and whether that falls in the 2 m left out; the offside line
(as the model draws it, the second-last defender, the ball or the halfway line, before the 0.2 m tolerance) and every reacting
receiver's distance to it (positive beyond it); and the nine values of the caption,
the chance of a shot with the attack still, under the test draws of real movement and after the reply within 0.875 m, for staying
put, the static plan and the robust plan, from the stored results (checked against the replies recomputed here).

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/robust/expected_plan/per_pass.jsonl, the match file in the data folder (names, teams)
Output  results/evidence/figure1.json (acup.evidence reads it into numbers.json, keys figure1.*)

Usage
  PYTHONPATH=src python -m acup.featured_geometry --results results
  PYTHONPATH=src python -m acup.featured_geometry --results results --match 2010085 --event 8_693 --out <file>   (another pass; not results/evidence/figure1_2010085_8_693.json, which tools/figure/fig1_8693.py writes)
"""
import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from .cases import FEATURED
from .converged import JUDGE_DIV, TRUE_RADII, fine_reply, movers, steps
from .danger import LANE_CAP, LANE_TRIM, lane_dist_mid, load_model
from .data import data_root
from .engine import Config
from .explain import explain
from .grid_converge import CAP, reply

REACH = 0.875
RADII = (0.875, 3.5)   # the reactions the figure and its table use
TRIM = 2.0   # metres left out at each end of the pass line, as the lane term does


def seg_gap(p, a, b, trim=TRIM):
    """Distance from p to the segment a-b with trim metres left out at each end (the whole segment when it is shorter than 2 trim)."""
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    L = float(np.hypot(*(b - a)))
    if L > 2 * trim:
        u = (b - a) / L; a, b = a + trim * u, b - trim * u
    d = b - a; t = 0.0 if not d.any() else float(np.clip(np.dot(p - a, d) / np.dot(d, d), 0, 1))
    return float(np.hypot(*(p - (a + t * d))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--match', type=int, default=None); ap.add_argument('--event', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    R = Path(a.results)
    match, event = (a.match, a.event) if a.match else FEATURED[0]
    key = (match, event)
    find = lambda f: next((q for q in map(json.loads, open(f)) if (q['match'], q['event_id']) == key), None)   # noqa: E731
    e, b, ep, rec = find(R / 'engine' / 'engine_passes.jsonl'), find(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'), \
        find(R / 'robust' / 'expected_plan' / 'per_pass.jsonl'), find(R / 'passes.jsonl')
    if e is None or b is None or rec is None:
        print(f'{match} {event} is not in {R} (a run over some of the matches), nothing written', flush=True)
        return
    mj = json.loads((data_root() / 'matches' / str(match) / f'{match}_match.json').read_text())
    name = {p['id']: p['short_name'] for p in mj['players']}
    team_of = {p['id']: p['team_id'] for p in mj['players']}
    teams = {mj['home_team']['id']: mj['home_team']['short_name'], mj['away_team']['id']: mj['away_team']['short_name']}
    M, cfg = load_model(), Config()
    sc, args, dfn, rcv, dcx, dcy, rcx, rcy = movers(rec, M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy(); sg = sc.sgn
    spots = dict(staying_put=act, static=np.array([d['S'] for d in e['defs']]), robust=np.array(b['spots']))
    tmp, st = np.empty((len(rcv), 2)), np.zeros(2, dtype=np.int64)
    agx, agy, ox, oy = steps(REACH)
    after, rows = {}, {}
    for k, pos in spots.items():
        de[dfn, :2] = pos
        p1, p2 = np.empty((len(rcv), 2)), np.empty((len(rcv), 2))
        vo = reply(att, de, *args, rcv, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, REACH, CAP, p1, st)
        vf = fine_reply(att, de, args, rcv, rcx, rcy, REACH, cfg.att_rounds, JUDGE_DIV, p2, st)
        at = (p1 if vo >= vf else p2).copy()
        a2 = att.copy(); a2[rcv, :2] = at
        ex = explain(dataclasses.replace(sc, att=a2, def_=de.copy()), M)['rows']
        rows[k] = {int(x['id']): x for x in ex}
        de_k = de.copy()
        # the offside line as acup.pitch_control.offside_mask draws it (before its 0.2 m tolerance): the second-last defender, the ball or the
        # halfway line, whichever is furthest towards the defending goalkeeper's goal
        gk = next(i for i in range(len(de_k)) if sc.def_gk[i]); half = 1.0 if de_k[gk, 0] > 0 else -1.0
        xs = sorted(half * x for x in de_k[:, 0]); lh = max(xs[-2], half * sc.bx, 0.0); line = half * lh
        after[k] = dict(value=float(max(vo, vf)), receivers=[dict(id=int(sc.att_ids[kk]), name=name.get(int(sc.att_ids[kk])), at_release=[float(att[kk, 0]), float(att[kk, 1])],
                                                                after_reply=[float(at[q, 0]), float(at[q, 1])],
                                                                after_reply_to_centre_m=float(math.hypot(at[q, 0] - rcx[q], at[q, 1] - rcy[q])),
                                                                stayed_where_he_stood=bool(at[q, 0] == att[kk, 0] and at[q, 1] == att[kk, 1]),
                                                                **{f: float(rows[k].get(int(sc.att_ids[kk]), {}).get(f, 0.0)) for f in ('w', 'p', 'V', 'c')},
                                                                beyond_offside_line_m=float(half * at[q, 0] - lh)) for q, kk in enumerate(rcv)],
                        offside_line_x=float(line), defenders=[[float(x), float(y)] for x, y in de_k[:, :2]], defender_ids=[int(i) for i in sc.def_ids])
        de[dfn, :2] = act
    by = dict(staying_put=e['by_radius']['stay'], static=e['by_radius']['S'], robust=b['by_radius'])
    j = TRUE_RADII.index(REACH)
    for k in after:   # the replies recomputed here give back the stored values
        assert abs(after[k]['value'] - by[k][j]) < 1e-12, (k, after[k]['value'], by[k][j])
    ids = set(rows['staying_put']) | set(rows['static'])
    gain = {i: rows['static'].get(i, {}).get('c', 0.0) - rows['staying_put'].get(i, {}).get('c', 0.0) for i in ids}
    gainer = max(gain, key=gain.get)
    main_threat = max(rows['staying_put'], key=lambda i: rows['staying_put'][i]['c'])
    ball = [float(rec['ball'][0]), float(rec['ball'][1])]
    lane = {}
    for k in after:
        mt = next((r for r in after[k]['receivers'] if r['id'] == main_threat), None)
        tgt = mt['after_reply'] if mt else next([p[1], p[2]] for p in rec['players'] if p[0] == main_threat)
        outfield = [(int(sc.def_ids[i]), xy) for i, xy in enumerate(after[k]['defenders']) if not sc.def_gk[i]]
        near = min(outfield, key=lambda t: seg_gap(t[1], ball, tgt))
        lane[k] = dict(nearest_defender_id=near[0], nearest_defender=name.get(near[0]), gap_m=seg_gap(near[1], ball, tgt), main_threat_spot=tgt)
    T = ep['test'] if ep else None
    # each reacting receiver's reachable disc: its centre (acup.reach.centres, the position one second before the release plus the
    # velocity then, times Config.T), his positions one second before and at the release, and how far they are from the centre
    discs = []
    for q, kk in enumerate(rcv):
        pid = int(sc.att_ids[kk]); pv = sc.prev.get(pid)
        discs.append(dict(id=pid, name=name.get(pid), centre=[float(rcx[q]), float(rcy[q])], radii_m=list(RADII), T_s=float(cfg.T),
                          one_second_before=[float(pv[0]), float(pv[1])] if pv else None, velocity_one_second_before=[float(pv[2]), float(pv[3])] if pv else None,
                          at_release=[float(att[kk, 0]), float(att[kk, 1])], at_release_to_centre_m=float(math.hypot(att[kk, 0] - rcx[q], att[kk, 1] - rcy[q]))))
    # the defending goalkeeper (never moved) and his distance to the main threat's spot at the release and after each reply
    gki = next(i for i in range(len(de)) if sc.def_gk[i]); gid = int(sc.def_ids[gki]); gxy = [float(de[gki, 0]), float(de[gki, 1])]
    mt_spots = {k: next((r['after_reply'] for r in after[k]['receivers'] if r['id'] == main_threat), None) for k in after}
    mt0 = next(([float(att[kk, 0]), float(att[kk, 1])] for kk in rcv if int(sc.att_ids[kk]) == main_threat), None)
    goalkeeper = dict(id=gid, name=name.get(gid), xy=gxy, to_main_threat_at_release_m=float(math.dist(gxy, mt0)) if mt0 else None,
                      to_main_threat_after_reply_m={k: (float(math.dist(gxy, v)) if v else None) for k, v in mt_spots.items()},
                      note='the defending goalkeeper never moves; pitch control counts him (with his own reaction parameter) and so does the lane term')
    # the lane to the main threat as the model's lane term measures it: every defender, the goalkeeper included, 2 m left out at each
    # end, capped at 4 m (acup.danger.lane_dist_mid)
    lane_model = {}
    for k in after:
        tgt_k = lane[k]['main_threat_spot']; D = np.array(after[k]['defenders'])
        allg = [(int(sc.def_ids[i]), xy) for i, xy in enumerate(after[k]['defenders'])]
        near = min(allg, key=lambda t: seg_gap(t[1], ball, tgt_k))
        lane_model[k] = dict(lane_dist_m=float(lane_dist_mid(ball[0], ball[1], tgt_k[0], tgt_k[1], D)), nearest_defender_id=near[0],
                             nearest_defender=name.get(near[0]), nearest_is_goalkeeper=bool(near[0] == gid), gap_m=seg_gap(near[1], ball, tgt_k))
    # under the robust plan, the defender nearest the line the static plan opens (from the ball to the main threat's spot after his
    # reply to the static plan), as the lane term measures it (2 m left out at each end), where along the line he stands and whether
    # that is inside the 2 m left out
    sl = lane['static']['main_threat_spot']; Lsl = math.dist(ball, sl); ux, uy = (sl[0] - ball[0]) / Lsl, (sl[1] - ball[1]) / Lsl
    rob = [(int(sc.def_ids[i]), xy) for i, xy in enumerate(after['robust']['defenders'])]
    nb = min(rob, key=lambda t: seg_gap(t[1], ball, sl))
    along = (nb[1][0] - ball[0]) * ux + (nb[1][1] - ball[1]) * uy
    robust_cover = dict(line='from the ball to the main threat after his reply to the static plan', defender_id=nb[0], defender=name.get(nb[0]),
                        gap_m=seg_gap(nb[1], ball, sl), gap_untrimmed_m=seg_gap(nb[1], ball, sl, trim=0.0), along_from_ball_m=float(along),
                        line_length_m=float(Lsl), in_trimmed_end=bool(along < TRIM or along > Lsl - TRIM), to_ball_m=float(math.dist(nb[1], ball)))
    out = dict(match=match, event_id=event, sgn=float(sg), reach_m=REACH, trim_m=TRIM,
               fixture=f"{mj['home_team']['short_name']} v {mj['away_team']['short_name']}", ball=ball, passer=dict(id=int(rec['passer']), name=name.get(int(rec['passer']))),
               target=dict(id=int(rec['target']), name=name.get(int(rec['target']))), completed=bool(rec['y']), lead_to_shot=bool(rec['lead_to_shot']),
               players=[dict(id=int(p[0]), name=name.get(int(p[0])), team=teams.get(team_of.get(int(p[0]))), attacking=bool(p[5]), goalkeeper=bool(p[6]),
                             x=float(p[1]), y=float(p[2])) for p in rec['players']],
               moved=[dict(id=int(d['id']), name=name.get(int(d['id'])), staying_put=[float(v) for v in d['act']], static=[float(v) for v in d['S']],
                           robust=[float(v) for v in xy], static_vs_robust_m=float(math.dist(d['S'], xy))) for d, xy in zip(e['defs'], b['spots'])],
               after_reply_0_875=after, main_threat=dict(id=int(main_threat), name=name.get(int(main_threat))),
               gainer=dict(id=int(gainer), name=name.get(int(gainer)), contribution_gain=float(gain[gainer])), gap_to_pass_line_m={k: v['gap_m'] for k, v in lane.items()},
               nearest_to_pass_line=lane, nearest_to_pass_line_rule='outfield defenders only, 2 m left out at each end of the line',
               lane_as_the_model_counts=lane_model, lane_trim_m=LANE_TRIM, lane_cap_m=LANE_CAP,
               reachable_discs=discs, goalkeeper=goalkeeper, robust_cover_to_static_lane=robust_cover,
               values=dict(staying_put=dict(frozen=by['staying_put'][0], real_movement=T['stay'] if T else None, r0_875=by['staying_put'][j], r3_5=by['staying_put'][4]),
                           static=dict(frozen=by['static'][0], real_movement=T['S'] if T else None, r0_875=by['static'][j], r3_5=by['static'][4]),
                           robust=dict(frozen=by['robust'][0], real_movement=b['test'], r0_875=by['robust'][j], r3_5=by['robust'][4])),
               offside_matters=bool(any(abs(r['beyond_offside_line_m']) <= 0.2 for k in after for r in after[k]['receivers'])),
               offside_gap_min_m=float(min(abs(r['beyond_offside_line_m']) for k in after for r in after[k]['receivers'])))
    dst = Path(a.out) if a.out else R / 'evidence' / 'figure1.json'
    dst.write_text(json.dumps(out, indent=1))
    v = out['values']
    print(f"{match} {event} {out['fixture']}: main threat {out['main_threat']['name']}, gainer {out['gainer']['name']}; still {[round(100 * v[k]['frozen'], 1) for k in v]}, "
          f"real movement {[round(100 * v[k]['real_movement'], 1) for k in v]}, 0.875 m {[round(100 * v[k]['r0_875'], 1) for k in v]}; nearest to the pass line "
          f"{ {k: (x['nearest_defender'], round(x['gap_m'], 2)) for k, x in lane.items()} }; a receiver within 0.2 m of the offside line: {out['offside_matters']}", flush=True)
    print('written', dst)


if __name__ == '__main__':
    main()
