"""
moments.py, candidates for the moments of the page's first screen, from the single-defender analysis at the converged resolution
============================
Reads the single-defender cases (acup.converged_single, pure fpmath mode) and keeps those where moving one defender to the
tool's spot (the static plan) ends at least one point worse than staying put after the attack's reply, and the robust plan ends
at least two points better (values judged by the larger of the two reply searches at 3.5 m, as everywhere). For each it adds,
in pure mode with the page's mirrored offsets, the same three set-ups judged against attackers who move only 0.875 m, the
receiver who gains most from the tool's spot (his contribution to the danger after the reply, staying put against the tool's
spot) and the mechanism (left_the_runner when the pass now reaches the man the defender let go or the gain is in reception,
funnelled when it is in the choice of receiver, opened_a_pocket otherwise, as acup.challenge), whether the defender, the gainer
and the passer were detected, whether the tool's spot puts a new attacker offside with the attack still, whether any reply
leaves a receiver offside, whether the possession led to a shot within 10 seconds, and the distances the story needs (the gainer
to the defender, and the defender to the line from the ball to the gainer, at the actual spot and at the tool's spot).
The robust plan is the one-defender robust plan of acup.single_blend (lam 0.5) when its file is there (--plan blend, the default
then), otherwise the reaction-only spot Ua (--plan ua). Two kinds of moment:
  backfire  the tool's spot ends at least one point worse than staying put after the reply within 3.5 m and the robust plan at
            least two points better
  holds     a control: the tool's spot ends at least two points better than staying put after the reply within 3.5 m, so its
            advice holds, and the robust plan is no worse than staying put there
Rules for the page, both kinds: the robust plan is not worse than staying put at 0.875 m, all three players detected, no new
offside, no attacker who stood offside brought back onside by the tool's spot or the robust spot (attack still; such a moment hangs
on centimetres at the offside line, 2011166 8_226 judged 35.7 at one drop and 69.8 at the next, 6 cm away), no reply offside, the gainer's reply under none of the three set-ups lands inside the 0.2 m offside tolerance (onside
only because of it), and the robust spot not 2 to 2.5 m from the ball (the ring just outside the 2 m the lane term leaves out
at the ball end, where the plans pile defenders). Backfires are ranked by (staying put minus robust) times
(tool minus staying put), controls by how much the tool's spot gains after the reply.

Input  results/passes.jsonl, results/converged/single/single_cases.jsonl, results/converged/single_blend/single_blend.jsonl (with
       --plan blend), match files in ACUP_DATA
Output <out>/moment_candidates.json and moment_candidates.md

Usage
  ACUP_FPMATH=pure ACUP_DATA=... PYTHONPATH=src python -m acup.moments --out results/converged/moments --workers 8
  (--skip-meta on a machine without the match files, then python -m acup.moments --out ... --meta-only where they are)
  ACUP_DATA=... PYTHONPATH=src python -m acup.moments --out results/converged/moments --onside-only
  (adds the offside-back-onside counts to an existing moment_candidates.json and applies the rules again, without the replies)
"""
import argparse
import dataclasses
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .cases import _meta
from .converged import JUDGE_DIV, steps
from .danger import danger, load_model, top_receivers
from .data import data_root, final_third, load_passes
from .engine import Config
from .explain import explain
from .grid_converge import CAP, reply
from .pitch_control import OFFSIDE_TOL, offside_mask
from .reach import centres, disc_grid
from .scene import scene_from_record

TOL = 1e-9
LANE_RING_M = (2.0, 2.5)   # the ring where the plans pile defenders, just outside the 2 m the lane term leaves out at the ball end


def seg(p, a, b):
    """Distance in metres from point p to the segment a-b (the ball to the gainer's spot after the reply to the tool's spot)."""
    p, a, b = (np.asarray(x, dtype=np.float64) for x in (p, a, b))
    d = b - a; t = 0.0 if not d.any() else float(np.clip(np.dot(p - a, d) / np.dot(d, d), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * d)))
_NO = np.zeros(1)


def offside_line(att, de, def_gk, bx, by, sgn, k):
    """How far attacker k stands beyond the offside line (negative when behind it): the most advanced of the second-last defender, the
    ball and the halfway line, oriented by the defending goalkeeper's half, as acup.pitch_control.offside_mask but without its tolerance."""
    g = int(np.where(def_gk)[0][0]) if def_gk.any() else -1
    if g < 0:
        return -1e9
    half = float(np.sign(de[g, 0]))
    xs = np.sort(half * de[:, 0])
    return float(half * att[k, 0] - max(xs[xs.shape[0] - 2], half * bx, 0.0))


def detail(r, M, q, plan='Ua'):
    cfg = Config()
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    sg = sc.sgn
    rec = top_receivers(att, de, *args, cfg.n_att)
    assert [int(sc.att_ids[k]) for k in rec] == q['recv']
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, cfg.T)
    me = int(np.where(sc.def_ids == q['defender'])[0][0])
    act = de[me, :2].copy()

    def judge(pos, rad):
        de[me, 0], de[me, 1] = pos[0], pos[1]
        agx, agy, ox, oy = (sg * g for g in steps(rad))
        fgx, fgy = (sg * g for g in disc_grid(rad / JUDGE_DIV, rad))
        p1, p2, st = np.empty((len(rec), 2)), np.empty((len(rec), 2)), np.zeros(2, dtype=np.int64)
        own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, p1, st)
        fine = reply(att, de, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, _NO, _NO, rad, CAP, p2, st)
        d2 = de.copy(); de[me, :2] = act
        return float(max(own, fine)), (p1 if own >= fine else p2), d2
    v = {}
    q = dict(q, P=q[plan], P_max=q[plan + '_max'])   # the robust spot shown: B (acup.single_blend) or Ua
    for name in ('stay', 'S', 'P'):
        pos = act if name == 'stay' else q[name]
        v[name] = judge(pos, 3.5)
        assert v[name][0] == q[name + '_max'], (name, v[name][0], q[name + '_max'])
        v[name + '_0875'] = judge(pos, 0.875)[0]
    v['Ua'] = v['P']

    def shares(name):
        a2 = att.copy(); a2[rec, :2] = v[name][1]
        return {x['id']: x for x in explain(dataclasses.replace(sc, att=a2, def_=v[name][2]), M)['rows']}
    e0, eS, eU = shares('stay'), shares('S'), shares('P')
    ids_all = set(e0) | set(eS) | set(eU)
    c = lambda e, i: e.get(i, {}).get('c', 0.0)
    gain = {i: c(eS, i) - c(e0, i) for i in ids_all}
    loser = min(ids_all, key=lambda i: c(eS, i) - c(e0, i))            # the option the tool's spot closes most
    cover = max(ids_all, key=lambda i: c(eS, i) - c(eU, i))            # the pass the robust plan cuts most, against the tool's spot
    wp = lambda e, i, k: e.get(i, {}).get(k, 0.0)
    extra = dict(loser=int(loser), loser_loss=c(e0, loser) - c(eS, loser), loser_w_stay=wp(e0, loser, 'w'), loser_w_S=wp(eS, loser, 'w'),
                 loser_p_stay=wp(e0, loser, 'p'), loser_p_S=wp(eS, loser, 'p'), r_cover=int(cover), r_cover_drop=c(eS, cover) - c(eU, cover),
                 r_top=int(max(ids_all, key=lambda i: c(e0, i))), s_top=int(max(ids_all, key=lambda i: c(eS, i))))
    g = max(gain, key=gain.get)
    a, b = e0.get(g, dict(w=0.0, p=0.0, V=0.0)), eS.get(g, dict(w=0.0, p=0.0, V=0.0))
    parts = dict(choice=(b['w'] - a['w']) * a['p'] * a['V'], reception=b['w'] * (b['p'] - a['p']) * a['V'], threat=b['w'] * b['p'] * (b['V'] - a['V']))
    near = min((k for k in range(att.shape[0]) if k != sc.passer), key=lambda k: np.linalg.norm(att[k, :2] - act))
    left = bool(int(sc.att_ids[near]) == g)
    top = max(parts, key=parts.get)
    mech = 'left_the_runner' if top == 'reception' or left else 'funnelled' if top == 'choice' else 'opened_a_pocket'
    gk = int(np.where(sc.att_ids == g)[0][0])
    gq = [i for i, k in enumerate(rec) if k == gk]
    tgt = v['S'][1][gq[0]] if gq else att[gk, :2]
    off0 = np.empty(att.shape[0], dtype=np.bool_); offS = np.empty(att.shape[0], dtype=np.bool_)
    offside_mask(att, de, sc.def_gk, sc.bx, sc.by, off0)
    deS = de.copy(); deS[me, :2] = q['S']
    offside_mask(att, deS, sc.def_gk, sc.bx, sc.by, offS)
    notp = np.arange(att.shape[0]) != sc.passer
    on_S, on_P = back_onside(sc, me, q['S'], q['P'])
    n_reply_off = 0
    band = {}
    for name in ('stay', 'S', 'P'):
        a2 = att.copy(); a2[rec, :2] = v[name][1]
        o = np.empty(att.shape[0], dtype=np.bool_); offside_mask(a2, v[name][2], sc.def_gk, sc.bx, sc.by, o)
        n_reply_off += int(sum(o[k] for k in rec))
        beyond = offside_line(a2, v[name][2], sc.def_gk, sc.bx, sc.by, sg, gk)
        band[name] = bool(0.0 < beyond <= OFFSIDE_TOL)   # onside only because of the tolerance
    stay, S, U = v['stay'][0], v['S'][0], v['P'][0]
    return dict(match=q['match'], event_id=q['event_id'], defender=q['defender'], plan=plan, robust_spot=list(q['P']), stay=stay, tool=S, robust=U,
                reaction_only=q['Ua_max'], fixed_reach=q['R_max'], kind='backfire' if S - stay >= 0.01 else 'holds' if stay - S >= 0.02 else 'other',
                stay_0875=v['stay_0875'], tool_0875=v['S_0875'], robust_0875=v['P_0875'],
                gainer_in_offside_band=any(band.values()), robust_ball_m=float(np.hypot(q['P'][0] - sc.bx, q['P'][1] - sc.by)),
                tool_minus_stay_pp=(S - stay) * 100, stay_minus_robust_pp=(stay - U) * 100, score=(stay - U) * (S - stay) * 1e4,
                mech=mech, mech_parts=parts, gainer=int(g), gainer_gain_pp=gain[g] * 100, left_his_man=left,
                defender_detected=bool(sc.def_det[me]), gainer_detected=bool(sc.att_det[gk]), passer_detected=bool(sc.att_det[sc.passer]) if sc.passer >= 0 else False,
                new_offside=int(((~off0) & offS & notp).sum()), back_onside_tool=on_S, back_onside_robust=on_P, reply_offside=n_reply_off, shot=bool(r['lead_to_shot']),
                **extra, w_stay=a['w'], w_S=b['w'], p_stay=a['p'], p_S=b['p'],
                tool_move_m=float(np.hypot(q['S'][0] - act[0], q['S'][1] - act[1])), robust_move_m=float(np.hypot(q['P'][0] - act[0], q['P'][1] - act[1])),
                gainer_to_defender_actual_m=float(np.linalg.norm(act - tgt)), gainer_to_tool_spot_m=float(np.linalg.norm(np.array(q['S']) - tgt)),
                lane_actual_m=seg(act, (sc.bx, sc.by), tgt), lane_tool_m=seg(q['S'], (sc.bx, sc.by), tgt))


def back_onside(sc, me, S, P):
    """How many attackers (not the passer) stand offside at the actual positions and onside with defender me at the tool's spot S, and at
    the robust spot P, with the attack still (acup.pitch_control.offside_mask)."""
    att, de = sc.att, sc.def_
    notp = np.arange(att.shape[0]) != sc.passer
    m0 = np.empty(att.shape[0], dtype=np.bool_); offside_mask(att, de, sc.def_gk, sc.bx, sc.by, m0)
    out = []
    for xy in (S, P):
        d2 = de.copy(); d2[me, :2] = xy
        m = np.empty(att.shape[0], dtype=np.bool_); offside_mask(att, d2, sc.def_gk, sc.bx, sc.by, m)
        out.append(int((m0 & ~m & notp).sum()))
    return out[0], out[1]


def rules(m):
    return (m['robust_0875'] <= m['stay_0875'] + TOL and m['defender_detected'] and m['gainer_detected'] and m['passer_detected']
            and m['new_offside'] == 0 and m['back_onside_tool'] == 0 and m['back_onside_robust'] == 0 and m['reply_offside'] == 0 and not m['gainer_in_offside_band']
            and not LANE_RING_M[0] <= m['robust_ball_m'] <= LANE_RING_M[1]
            and (m['kind'] == 'backfire' and m['stay'] - m['robust'] >= 0.02 or m['kind'] == 'holds' and m['robust'] <= m['stay'] + TOL))


_M = None


def _init():
    global _M
    _M = load_model()


def _work(job):
    r, q, plan = job
    return detail(r, _M, q, plan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/converged/moments')
    ap.add_argument('--plan', choices=('blend', 'ua'), default=None, help='the robust spot shown (default blend when acup.single_blend has run)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--skip-meta', action='store_true', help='leave out fixture, minute and names (a machine without the match files); add them later with --meta-only')
    ap.add_argument('--meta-only', action='store_true', help='add fixture, minute and names to an existing moment_candidates.json and write the tables again')
    ap.add_argument('--onside-only', action='store_true', help='add the offside-back-onside counts to an existing moment_candidates.json and apply the rules again')
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.onside_only:
        res = json.loads((out / 'moment_candidates.json').read_text())
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        S = {(q['match'], q['event_id'], q['defender']): q['S'] for q in map(json.loads, open(R / 'converged' / 'single' / 'single_cases.jsonl'))}
        for m in res['candidates']:
            sc = scene_from_record(passes[(m['match'], m['event_id'])]); me = int(np.where(sc.def_ids == m['defender'])[0][0])
            m['back_onside_tool'], m['back_onside_robust'] = back_onside(sc, me, S[(m['match'], m['event_id'], m['defender'])], m['robust_spot'])
        finish(out, res['candidates'], res['plan'], res['n_cases'], res['n_tool_worse_1pt'], res['n_pool'], every=res.get('all_cases'))
        return
    if a.meta_only:
        res = json.loads((out / 'moment_candidates.json').read_text())
        finish(out, res['candidates'], res['plan'], res['n_cases'], res['n_tool_worse_1pt'], res['n_pool'], every=res.get('all_cases'))
        return
    if os.environ.get('ACUP_FPMATH') != 'pure':
        raise SystemExit('run with ACUP_FPMATH=pure, the mode of the page')
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    cases = [json.loads(l) for l in open(R / 'converged' / 'single' / 'single_cases.jsonl')]
    every = dict(n_cases=len(cases), n_tool_worse_1pt=sum(q['S_max'] - q['stay_max'] >= 0.01 for q in cases),
                 n_tool_better_2pt=sum(q['stay_max'] - q['S_max'] >= 0.02 for q in cases))   # over all single-defender cases, for the page's note on how moments are picked
    sbp = R / 'converged' / 'single_blend' / 'single_blend.jsonl'
    plan = a.plan or ('blend' if sbp.exists() else 'ua')
    if plan == 'blend':   # the one-defender robust plan, on the cases it was run for
        SB = {(b['match'], b['event_id'], b['defender']): b for b in map(json.loads, open(sbp))}
        cases = [dict(q, B=SB[k]['B'], B_max=SB[k]['B_max']) for q in cases for k in [(q['match'], q['event_id'], q['defender'])] if k in SB]
    P = 'B' if plan == 'blend' else 'Ua'
    n_tool = sum(q['S_max'] - q['stay_max'] >= 0.01 for q in cases)
    pool = [q for q in cases if (q['S_max'] - q['stay_max'] >= 0.01 and q['stay_max'] - q[P + '_max'] >= 0.02)
            or (q['stay_max'] - q['S_max'] >= 0.02 and q[P + '_max'] <= q['stay_max'] + TOL)]
    jobs = [(passes[(q['match'], q['event_id'])], q, P) for q in pool]
    print(f'{len(cases)} cases, {len(pool)} in the two pools, {a.workers} processes', flush=True)
    t0 = time.time(); det = []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            for d in ex.map(_work, jobs, chunksize=4):
                det.append(d)
                if len(det) % 200 == 0 or len(det) == len(jobs):
                    el = time.time() - t0
                    print(f'  {len(det)}/{len(jobs)} cases  {el:.0f} s, about {el / len(det) * (len(jobs) - len(det)):.0f} s left', flush=True)
    else:
        _init(); det = [_work(j) for j in jobs]
    finish(out, det, plan, len(cases), n_tool, len(pool), meta=not a.skip_meta, every=every)


def finish(out, det, plan, n_cases, n_tool, n_pool, meta=True, every=None):
    """Names and minutes (from the match files), the page rules, the ranking, and the two output files."""
    P = 'B' if plan == 'blend' else 'Ua'
    if meta:
        info, ev = _meta(sorted({m['match'] for m in det}), data_root())
    for m in det:
        if meta:
            mi, e = info[m['match']], ev[(m['match'], m['event_id'])]
            m.update(fixture=f"{mi['home']} v {mi['away']}", minute=e['minute'], defender_name=mi['names'].get(m['defender']), gainer_name=mi['names'].get(m['gainer']))
        m['passes_rules'] = rules(m)
    ok = sorted([m for m in det if m['passes_rules'] and m['kind'] == 'backfire'], key=lambda m: (not m['shot'], -m['score']))
    holds = sorted([m for m in det if m['passes_rules'] and m['kind'] == 'holds'], key=lambda m: m['tool'] - m['stay'])
    best = {}
    for m in ok:
        best.setdefault(m['mech'], m)
    res = dict(plan=plan, n_cases=n_cases, n_tool_worse_1pt=n_tool, n_pool=n_pool, n_passing=len(ok), n_holds_passing=len(holds), all_cases=every,
               mechanisms={k: sum(1 for m in ok if m['mech'] == k) for k in {m['mech'] for m in ok}},
               best_per_mechanism={k: m for k, m in best.items()}, top=ok[:5], top_holds=holds[:5], candidates=det)
    (out / 'moment_candidates.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    L = [f"Single-defender cases {n_cases} (robust spot {P}); tool at least one point worse than staying put {n_tool}; candidates of both kinds {n_pool}; "
         f"backfires passing the page rules {len(ok)} ({res['mechanisms']}), controls passing {len(holds)}. Backfires shots first, then by score.", '',
         '| pass | fixture, minute | defender | mechanism | gainer | stay, tool, robust (3.5 m) | stay, tool, robust (0.875 m) | tool moves | gainer to defender, to tool spot | shot | score |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for m in ok[:5] + [x for x in best.values() if x not in ok[:5]]:
        L.append(f"| {m['match']} {m['event_id']} | {m.get('fixture')}, {m.get('minute')}' | {m.get('defender_name')} | {m['mech']} | {m.get('gainer_name')} | "
                 f"{100 * m['stay']:.1f}, {100 * m['tool']:.1f}, {100 * m['robust']:.1f} | {100 * m['stay_0875']:.1f}, {100 * m['tool_0875']:.1f}, {100 * m['robust_0875']:.1f} | "
                 f"{m['tool_move_m']:.1f} m | {m['gainer_to_defender_actual_m']:.1f} m, {m['gainer_to_tool_spot_m']:.1f} m | {'yes' if m['shot'] else 'no'} | {m['score']:.1f} |")
    (out / 'moment_candidates.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
