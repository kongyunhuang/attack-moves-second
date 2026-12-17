"""
challenge.py, pick the moments for the "you place one defender, the attack breaks it" page
============================
The page asks the visitor to move one defender and then lets the attack react. The comparisons are the single
defender analysis of the engine (acup.engine.solve_single, the same as ENGINE.solveSingle on the page), staying put,
the static point S (best with the attack frozen) and the robust point R (best after the attack reacts), all for this
one defender with the same reply (the four most likely receivers, one second, 2 m grid, two rounds).
Every attacking-third pass with an engine result and each of its moved defenders is scanned. A pair is a candidate when
  backfire     the static point after the reply is worse than staying put by at least 0.5 percentage points
  promise      with the attack frozen the static point lowers the danger by at least 1 point (the trap looks good)
  robust       the robust point is at least 3 points better than the static point after the reply, and better than staying put
  offside      the static point does not put any receiver offside who was onside (an offside of centimetres is not reliable)
  detected     the defender and the four receivers are detected at release, and the ball is within 3 m of the passer
  clean        the defender stands at least 1.5 m from everyone else, S and R are at least 1.5 m apart, and no reply run or
               defender walk to S or R passes within 0.8 m of another player
  reply onside after the reply to staying put, to S and to R no receiver stands offside (danger is a pick-weighted average, so
               the model's best reply can raise it by leaving a team-mate offside, which a visitor would rightly find odd)
  reply apart  after those replies no receiver ends within 1 m of a defender (the model has no body contact, and a runner
               landing on a defender reads as a bug)
When fewer than N candidates pass, the backfire threshold is lowered from 0.5 to 0.3 percentage points and the rules are
applied again (still a clear backfire on screen, it keeps the other rules intact rather than dropping one of them).
The picked moments are ordered from easy to hard, by how far the robust point lies from where the defender stood, so the
first one rewards a natural small adjustment and the visitor can win once before the trap bites.
Each candidate gets a mechanism, from the receiver whose share of the danger grows most when the attack replies to S rather
than to staying put, and which factor of his share grows most (choice, the passer now picks him; reception, the pass now
reaches him; threat, he now stands somewhere more dangerous), and whether he was the attacker closest to the defender.
It is named like the six-defender classification of acup.mechanisms, left_the_runner when the pass now
reaches the man the defender let go (reception, or he was the defender's nearest attacker), funnelled when the passer now picks
him because other options were shut, opened_a_pocket when he now stands somewhere more dangerous.
The moments are the strongest candidates (promise plus backfire plus the robust margin), at most one per match and one per
mechanism, in that order, until N are picked.

Input  <results>/passes.jsonl (acup.data), <results>/web_engine/engine_passes.jsonl (the page's engine run, for the moved defenders)
Output  <results>/challenge/candidates.json (every candidate with its numbers), <results>/challenge/moments.json (the picked ones)

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.challenge --results results --workers 8
"""
import argparse
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .danger import danger, load_model, top_receivers
from .data import final_third, load_passes
from .engine import solve_single
from .explain import explain
from .pitch_control import offside_mask
from .reach import centres, disc_grid
from .reply import best_response
from .scene import scene_from_record
from .cachecheck import check_compiled

RULES = dict(backfire=0.005, promise=0.01, robust_margin=0.03, ball_passer=3.0, alone=1.5, s_r_apart=1.5, path_clear=0.8, reply_gap=1.0)
RELAXED = dict(RULES, backfire=0.003)
N_MOMENTS = 4
_M = None


def _init():
    global _M
    _M = load_model()


def _seg_dist(p, a, b):
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def single_detail(r, M, me_id):
    """solve_single plus the reply positions and frozen values for staying put, S and R, checked against solve_single."""
    s = solve_single(r, M, me_id)
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    me = int(np.where(sc.def_ids == me_id)[0][0])
    rec = top_receivers(att, de, *args, 4)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, 1.0)
    agx, agy = (sc.sgn * g for g in disc_grid(2.0, 3.5))

    def at(xy):
        de2 = de.copy()
        if xy is not None:
            de2[me, :2] = xy
        out = np.empty((len(rec), 2))
        D = danger(att, de2, *args)
        v = best_response(att, de2, *args, rec, rcx, rcy, agx, agy, 2, out)
        return dict(D=D, BR=v, reply=out, de=de2)
    out = dict(stay=at(None), S=at(s['S'][1:]), R=at(s['R'][1:]))
    assert out['stay']['D'] == s['D0'] and out['stay']['BR'] == s['BR0'] and out['S']['D'] == s['S'][0] and out['S']['BR'] == s['sBR'] and out['R']['BR'] == s['R'][0]
    return s, sc, me, rec, args, out


def evaluate(r, M, me_id):
    s, sc, me, rec, args, o = single_detail(r, M, me_id)
    att, de = sc.att, sc.def_
    act = de[me, :2].copy()
    m = dict(match=r['match'], event_id=r['event_id'], defender=int(me_id), D0=s['D0'], BR0=s['BR0'], S=s['S'], sBR=s['sBR'], R=s['R'],
             D_R=o['R']['D'], recv=[int(x) for x in s['recv']], center=s['center'])
    m['backfire'] = s['sBR'] - s['BR0']
    m['promise'] = s['D0'] - s['S'][0]
    m['robust_margin'] = s['sBR'] - s['R'][0]
    m['robust_vs_stay'] = s['BR0'] - s['R'][0]
    m['score'] = m['promise'] + m['backfire'] + m['robust_margin']
    # offside created by S with the attack frozen
    off0 = np.empty(att.shape[0], dtype=np.bool_); offS = np.empty(att.shape[0], dtype=np.bool_)
    offside_mask(att, de, sc.def_gk, sc.bx, sc.by, off0); offside_mask(att, o['S']['de'], sc.def_gk, sc.bx, sc.by, offS)
    notp = np.arange(att.shape[0]) != sc.passer
    m['new_offside'] = int(((~off0) & offS & notp).sum())
    # detection and tracking sanity
    m['detected'] = bool(sc.def_det[me]) and all(bool(sc.att_det[k]) for k in rec)
    m['ball_passer'] = float(np.hypot(att[sc.passer, 0] - sc.bx, att[sc.passer, 1] - sc.by)) if sc.passer >= 0 else 99.0
    # clean picture
    others = [att[k, :2] for k in range(att.shape[0])] + [de[k, :2] for k in range(de.shape[0]) if k != me]
    m['alone'] = float(min(np.linalg.norm(act - q) for q in others))
    m['s_r_apart'] = float(np.hypot(s['S'][1] - s['R'][1], s['S'][2] - s['R'][2]))
    clear = 99.0
    for key in ('S', 'R'):
        de2, rep = o[key]['de'], o[key]['reply']
        for q, k in enumerate(rec):          # reply runs against every defender
            a, b = att[k, :2], rep[q]
            if np.linalg.norm(b - a) > 1e-9:
                clear = min(clear, min(_seg_dist(de2[j, :2], a, b) for j in range(de2.shape[0])))
        tgt = np.array(s[key][1:])           # the defender's walk against everyone else
        clear = min(clear, min(_seg_dist(q, act, tgt) for q in others))
    m['path_clear'] = float(clear)
    # mechanism, from the receivers' shares of the danger after the reply to staying put and to S
    def shares(key):
        a2 = att.copy()
        for q, k in enumerate(rec):
            a2[k, :2] = o[key]['reply'][q]
        sc2 = dataclasses.replace(sc, att=a2, def_=o[key]['de'])
        return {x['id']: x for x in explain(sc2, M)['rows']}
    e0, eS = shares('stay'), shares('S')
    ids = set(e0) | set(eS)
    gain = {i: eS.get(i, {}).get('c', 0.0) - e0.get(i, {}).get('c', 0.0) for i in ids}
    g = max(gain, key=gain.get)
    a, b = e0.get(g, dict(w=0.0, p=0.0, V=0.0)), eS.get(g, dict(w=0.0, p=0.0, V=0.0))
    parts = dict(choice=(b['w'] - a['w']) * a['p'] * a['V'], reception=b['w'] * (b['p'] - a['p']) * a['V'], threat=b['w'] * b['p'] * (b['V'] - a['V']))
    near = min(range(att.shape[0]), key=lambda k: np.linalg.norm(att[k, :2] - act) if k != sc.passer else 1e9)
    m['gainer'] = int(g); m['gainer_gain'] = float(gain[g])
    m['mechanism'] = max(parts, key=parts.get)
    m['left_his_man'] = bool(int(sc.att_ids[near]) == g)
    m['mechanism_parts'] = {k: float(v) for k, v in parts.items()}
    m['side'] = 'centre' if abs(act[1]) < 12 else ('left' if act[1] * sc.sgn > 0 else 'right')
    m['mech'] = 'left_the_runner' if m['mechanism'] == 'reception' or m['left_his_man'] else 'funnelled' if m['mechanism'] == 'choice' else 'opened_a_pocket'
    gq = [q for q, k in enumerate(rec) if int(sc.att_ids[k]) == g]
    tgt = o['S']['reply'][gq[0]] if gq else att[int(np.where(sc.att_ids == g)[0][0]), :2]
    m['mech_detail'] = dict(gainer=int(g), d_act=float(np.linalg.norm(act - tgt)), d_S=float(np.linalg.norm(np.array(s['S'][1:]) - tgt)),
                            w_stay=float(a['w']), w_S=float(b['w']), p_stay=float(a['p']), p_S=float(b['p']))
    # receivers left offside by the model's best reply (staying put, S, R)
    n_off = 0
    for key in ('stay', 'S', 'R'):
        a2 = att.copy()
        for q, k in enumerate(rec):
            a2[k, :2] = o[key]['reply'][q]
        offr = np.empty(att.shape[0], dtype=np.bool_)
        offside_mask(a2, o[key]['de'], sc.def_gk, sc.bx, sc.by, offr)
        n_off += int(sum(offr[k] for k in rec))
    m['reply_offside'] = n_off
    gap = 99.0
    for key in ('stay', 'S', 'R'):
        de2 = o[key]['de']
        for q in range(len(rec)):
            gap = min(gap, min(float(np.linalg.norm(o[key]['reply'][q] - de2[j, :2])) for j in range(de2.shape[0])))
    m['reply_gap'] = gap
    m['r_shift'] = float(np.hypot(s['R'][1] - act[0], s['R'][2] - act[1]))
    return m


def passes_rules(m, R=None):
    R = R or RULES
    return (m['backfire'] >= R['backfire'] and m['promise'] >= R['promise'] and m['robust_margin'] >= R['robust_margin'] and m['robust_vs_stay'] > 0
            and m['new_offside'] == 0 and m['detected'] and m['ball_passer'] <= R['ball_passer'] and m['alone'] >= R['alone']
            and m['s_r_apart'] >= R['s_r_apart'] and m['path_clear'] >= R['path_clear'] and m['reply_offside'] == 0 and m['reply_gap'] >= R['reply_gap'])


def _work(items):
    return [evaluate(r, _M, d) for r, d in items]


def pick(cands, n=N_MOMENTS):
    """Strongest first, at most one per match and one per mechanism, then relax the mechanism rule."""
    order = sorted(cands, key=lambda m: -m['score'])
    out, used_m, used_k = [], set(), set()
    for strict in (True, False):
        for m in order:
            if len(out) >= n:
                break
            kind = m['mech']
            if m['match'] in used_m or (strict and kind in used_k) or m in out:
                continue
            out.append(m); used_m.add(m['match']); used_k.add(kind)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Scan single-defender cases and pick the moments for the page')
    ap.add_argument('--results', default='results')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args(argv)
    R = Path(a.results)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(R / 'web_engine' / 'engine_passes.jsonl')]
    items = [(passes[(q['match'], q['event_id'])], d['id']) for q in rows for d in q['defs']]
    jobs = [items[k:k + 24] for k in range(0, len(items), 24)]
    _init(); _work(items[:1])
    check_compiled(_M, items[0][0])   # stop if reply's compiled danger is stale (acup.cachecheck)
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for k, part in enumerate(ex.map(_work, jobs), 1):
            res += part
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                el = time.time() - t0
                print(f'  {len(res)}/{len(items)} defender cases  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
    cands, rules_used = [m for m in res if passes_rules(m)], 'default'
    if len(cands) < N_MOMENTS:
        cands, rules_used = [m for m in res if passes_rules(m, RELAXED)], 'relaxed_backfire_0.003'
    moments = sorted(pick(cands), key=lambda m: m['r_shift'])     # easy to hard
    out = R / 'challenge'; out.mkdir(parents=True, exist_ok=True)
    funnel = dict(cases=len(res), backfire=sum(m['backfire'] >= RULES['backfire'] for m in res))
    keep = [m for m in res if m['backfire'] >= RULES['backfire']]
    for name, f in (('promise', lambda m: m['promise'] >= RULES['promise']), ('robust', lambda m: m['robust_margin'] >= RULES['robust_margin'] and m['robust_vs_stay'] > 0),
                    ('offside', lambda m: m['new_offside'] == 0), ('detected', lambda m: m['detected'] and m['ball_passer'] <= RULES['ball_passer']),
                    ('clean', lambda m: m['alone'] >= RULES['alone'] and m['s_r_apart'] >= RULES['s_r_apart'] and m['path_clear'] >= RULES['path_clear']),
                    ('reply_onside', lambda m: m['reply_offside'] == 0), ('reply_apart', lambda m: m['reply_gap'] >= RULES['reply_gap'])):
        keep = [m for m in keep if f(m)]; funnel[name] = len(keep)
    summary = dict(rules=RULES, relaxed=RELAXED, rules_used=rules_used, funnel=funnel, n_candidates=len(cands), share_single_backfire=funnel['backfire'] / max(1, len(res)),
                   mechanisms={k: sum(1 for m in cands if m['mech'] == k) for k in {m['mech'] for m in cands}})
    (out / 'candidates.json').write_text(json.dumps(dict(summary=summary, candidates=sorted(cands, key=lambda m: -m['score'])), indent=1))
    (out / 'moments.json').write_text(json.dumps(dict(summary=summary, moments=moments), indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    for m in moments:
        print(f"  {m['match']} {m['event_id']} defender {m['defender']}  stay {m['BR0']:.3f}  S frozen {m['S'][0]:.3f} -> {m['sBR']:.3f}  R {m['R'][0]:.3f}  "
              f"{m['mech']}  score {m['score']:.3f}", flush=True)


if __name__ == '__main__':
    main()
