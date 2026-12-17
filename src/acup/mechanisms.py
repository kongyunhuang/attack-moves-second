"""
mechanisms.py, why the static plan backfires, sorted into a few traps that have names
============================
A pass backfires when the static plan ends worse than staying put once the attack replies, judged as everywhere by the larger
of the solver's reply and the reply on a grid of step rad / 28 (BR_S > BR0 + 1e-9 at 3.5 m, results/engine). For every
attacking-third pass this recomputes, at the stored spots of staying put, the static plan (S), the fixed-reach plan (R) and the
robust plan (Ua), both replies, checks that they give back the stored values bit for bit, and keeps the receivers' spots of
the larger one. Each receiver's choice weight w, pass success p, threat V and contribution c = w p V come from acup.danger
(options, utility); their sum is the danger. Features are computed for every pass (the controls need the passes that do not
backfire), then a fixed rule sorts the passes.

Definitions
  gainer k        the receiver whose contribution rises most from staying put to S, both after the reply
  main threat m   the receiver with the largest contribution after the reply to staying put
  own share       the log rise of k's contribution split into his own part (his success, threat and spot) and the field's part
                  (the other options getting worse, so choice flows to him); the own share is the first over the total
  cover time      the fastest arrival of an outfield defender at a point, 0.7 s reaction plus distance at 5 m/s, as in
                  acup.pitch_control
  lane distance   how far the nearest defender (goalkeeper included) is from the line from the ball to the receiver's spot,
                  capped at 4 m, with the ends trimmed as the package's lane term does (acup.danger.lane_dist_mid when cf[9] is
                  not zero, otherwise lane_dist); supporting evidence only, not part of the rule

Rule (in order, exclusive)
  SPRUNG_TRAP       k is onside at the actual positions, offside under S with the attack still, and back onside after his reply
  LEFT_THE_RUNNER   own share at least 2/3, and k replies to S at the same spot as to staying put (within SAME_RUN m)
  OPENED_A_POCKET   own share at least 2/3, and k replies to S at another spot
  FUNNELLED         own share at most 1/3
  OTHER             the rest (both parts matter, or the log split is undefined)

The same rule on the solver's reply alone (exact same spot) is kept as a sensitivity, with the cut-offs 0.6/0.4 and 0.75/0.25.
Controls: the share of passes that backfire among those the rule (or a plan-level warning that does not look at the reply to
S) picks, against the base rate; intervals resample the 20 matches 2000 times (seed 0). The robust plan's answer is given for
each class, at 3.5 m and, from the stored radius table, at 0.875 m.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl and summary.json, player names from the match files in ACUP_DATA
Output  results/mechanisms/mechanisms.json (tables, examples, one row per backfiring pass) and features.jsonl (every pass, every feature)

Usage
  PYTHONPATH=src python -u -m acup.mechanisms --results results --workers 6
  PYTHONPATH=src python -m acup.mechanisms --update     (threshold tables only, from features.jsonl; also under the reaction within
                                                         0.875 m and under the test draws of real movement)
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .converged import JUDGE_DIV, fine_reply, movers, steps
from .danger import MAXP, lane_dist, lane_dist_mid, load_model, options, utility
from .data import data_root, final_third, load_passes
from .engine import Config
from .fpmath import js_exp
from .grid_converge import CAP, reply
from .pitch_control import offside_mask

EPS_BF = 1e-9            # tolerance of "worse than staying put"
OWN_HI, OWN_LO = 2 / 3, 1 / 3
SAME_RUN = 0.5           # metres; the larger replies of two set-ups may come from grids of different step, so "the same spot" means within the attack grid's step at 3.5 m
COVER_DT = 0.2           # seconds of later cover that count as thinner cover, about 1 m at 5 m/s
LANE_DM = 1.0            # metres of wider lane that count as a lane opened
REACT, VMAX = 0.7, 5.0   # the reaction time and top speed of acup.pitch_control.make_params
CLASSES = ['SPRUNG_TRAP', 'LEFT_THE_RUNNER', 'OPENED_A_POCKET', 'FUNNELLED', 'OTHER']
LABEL = dict(SPRUNG_TRAP='sprung an offside trap the attacker steps back out of', LEFT_THE_RUNNER='let go of a man who was going to run anyway',
             OPENED_A_POCKET='opened a new pocket', FUNNELLED='closed the other options and funnelled the ball to a more dangerous man', OTHER='other')
SETUPS = ('stay', 'S', 'R', 'Ua')
STORED = dict(stay='BR0', S='BR_S', R='BR_R', Ua='BR_Ua')
STILL = dict(stay='D0', S='D_S', R='D_R', Ua='D_Ua')
_M = None


def _init():
    global _M
    _M = load_model()


def evaluate(att, de, sc, M):
    """Offside, choice weight w, success p, threat V and contribution c of every attacker for one set-up, and the danger D (as acup.danger.danger)."""
    na = att.shape[0]
    off = np.empty(na, dtype=np.bool_)
    offside_mask(att, de, sc.def_gk, sc.bx, sc.by, off)
    o = [np.empty(MAXP, dtype=np.int64)] + [np.empty(MAXP) for _ in range(5)]
    n = options(att, de, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V, *o)
    w, p, V = np.zeros(na), np.zeros(na), np.zeros(na)
    D = 0.0
    if n:
        u = [utility(M.cf, o[1][k], o[3][k], o[4][k], o[5][k]) for k in range(n)]
        mx = max(u)
        ex = [js_exp(v - mx) for v in u]
        z = s = 0.0
        for k in range(n):
            z += ex[k]
            s += ex[k] * o[2][k] * o[3][k]
        for k in range(n):
            a = o[0][k]
            w[a] = ex[k] / z; p[a] = o[2][k]; V[a] = o[3][k]
        D = s / z
    return dict(off=off, w=w, p=p, V=V, c=w * p * V, D=D)


def dist(a, b):
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def arrival(de, gk, dest):
    """Each defender's arrival time at dest (s); the goalkeeper is left out."""
    t = REACT + np.hypot(de[:, 0] + REACT * de[:, 2] - dest[0], de[:, 1] + REACT * de[:, 3] - dest[1]) / VMAX
    t[gk] = 1e9
    return t


def lane_setup(cf):
    """The lane distance the package uses: both ends trimmed when cf[9] is not zero, otherwise only the receiving end."""
    km = float(cf[9]) if cf.shape[0] > 9 else 0.0
    if km != 0.0:
        return lane_dist_mid, km, 'mid'
    return lane_dist, (float(cf[8]) if cf.shape[0] > 8 else 0.0), 'trim'


def lane(de, sc, dest, M):
    return float(lane_setup(M.cf)[0](sc.bx, sc.by, float(dest[0]), float(dest[1]), de))


def nearest(de, gk, dest):
    d = np.hypot(de[:, 0] - dest[0], de[:, 1] - dest[1])
    d[gk] = 1e9
    return float(d.min())


def off_line(de, sc):
    """x of the offside line in the attacking direction (second-last defender, ball, halfway line, the furthest forward)."""
    xs = np.sort(sc.sgn * de[:, 0])
    return float(max(xs[-2], sc.sgn * sc.bx, 0.0))


def direction(v):
    """Main direction of a move in attacking-direction coordinates (x towards the defending team's own goal)."""
    if math.hypot(v[0], v[1]) < 0.5:
        return 'still'
    if abs(v[0]) >= abs(v[2]):
        return 'back' if v[0] > 0 else 'up'
    return 'wide' if v[2] > 0 else 'inside'


def replies(r, e, M):
    """For each set-up, the solver's reply and the rad / 28 reply at 3.5 m with the receivers' spots, checked against the stored values."""
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    agx, agy, ox, oy = steps(cfg.rad)
    spots = dict(stay=act, **{k: np.array([d[k] for d in e['defs']]) for k in ('S', 'R', 'Ua')})
    st = np.zeros(2, dtype=np.int64)
    out = {}
    for name in SETUPS:
        p1, p2 = np.empty((len(rec), 2)), np.empty((len(rec), 2))
        de[dfn, :2] = spots[name]
        own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, p1, st)
        fine = fine_reply(att, de, args, rec, rcx, rcy, cfg.rad, cfg.att_rounds, JUDGE_DIV, p2, st)
        de[dfn, :2] = act
        k = STORED[name]
        assert own == e[k + '_own'] and fine == e[k + '_fine'] and max(own, fine) == e[k], (e['match'], e['event_id'], name, own, fine)
        out[name] = dict(own=own, fine=fine, pos_own=p1, pos=p1 if own >= fine else p2, def_=spots[name].copy())
    return sc, dfn, rec, out


def features(e, r, M, src='pos', pre=None):
    """Every feature of one pass. src 'pos' takes the receivers' spots of the larger reply (the judged values), 'pos_own' those of the solver's reply;
    pre is the output of replies() when it has been computed already."""
    sc, dfn, rec, RP = pre if pre is not None else replies(r, e, M)
    sg = sc.sgn
    att, de = sc.att.copy(), sc.def_.copy()
    aid = {int(i): k for k, i in enumerate(sc.att_ids)}
    D, A = {}, {}
    for name in SETUPS:
        d2 = de.copy(); d2[dfn, :2] = RP[name]['def_']
        a2 = att.copy(); a2[rec, :2] = RP[name][src]
        D[name], A[name] = d2, a2
    ev = {name: (evaluate(att, D[name], sc, M), evaluate(A[name], D[name], sc, M)) for name in SETUPS}
    A0, A0r = ev['stay']; S0, Sr = ev['S']; R0, Rr = ev['R']; U0, Ur = ev['Ua']
    val = lambda name: RP[name]['own'] if src == 'pos_own' else max(RP[name]['own'], RP[name]['fine'])
    err = max(max(abs(ev[n][0]['D'] - e[STILL[n]]), abs(ev[n][1]['D'] - val(n))) for n in SETUPS)
    deS, deR, deU = D['S'], D['R'], D['Ua']
    gk = sc.def_gk
    rec_idx = [int(k) for k in rec]
    notp = np.arange(att.shape[0]) != sc.passer
    BR0, BRS, BRR, BRU = (val(n) for n in SETUPS)
    f = dict(match=e['match'], event_id=e['event_id'], frame=e['frame'], period=e['period'], shot=bool(e['lead_to_shot']),
             D0=e['D0'], BR0=BR0, D_S=e['D_S'], BR_S=BRS, D_R=e['D_R'], BR_R=BRR, D_Ua=e['D_Ua'], BR_Ua=BRU, err=err,
             delta=BRS - BR0, backfire=bool(BRS > BR0 + EPS_BF), gS=e['D0'] - e['D_S'], passer=int(r['passer']), target=r['target'],
             r0875={n: e['by_radius'][n][1] for n in ('stay', 'S', 'R', 'Ua')})
    # offside
    new = (~A0['off']) & S0['off'] & notp
    f['n_new_off'] = int(new.sum()); f['n_new_off_movers'] = int(sum(new[k] for k in rec_idx)); f['n_back_on'] = int((new & ~Sr['off']).sum())
    l0, lS, lR, lU = off_line(de, sc), off_line(deS, sc), off_line(deR, sc), off_line(deU, sc)
    f['line_shift_S'], f['line_shift_R'], f['line_shift_Ua'] = lS - l0, lR - l0, lU - l0
    f['n_mates_off_after_S'] = int(((~A0r['off']) & Sr['off'] & notp).sum())   # a receiver onside after the reply to staying put and offside after the reply to S (dropping a below-average option raises D, so the reply may leave a man offside)
    f['ball'] = [float(sc.bx), float(sc.by)]
    for name in SETUPS:   # reacting receivers left offside by the reply (the reply may keep or move a man offside, since dropping a below-average option raises D)
        f[f'n_rec_off_after_{name}'] = int(sum(bool(ev[name][1]['off'][k]) for k in rec_idx))
    # defenders
    disp = {d['id']: dist(d['S'], d['act']) for d in e['defs']}
    big = max(disp, key=disp.get); db = next(d for d in e['defs'] if d['id'] == big)
    vb = (sg * (db['S'][0] - db['act'][0]), 0.0, abs(db['S'][1]) - abs(db['act'][1]))
    f['big_def'], f['big_def_move'], f['big_def_dir'] = big, disp[big], direction(vb)
    f['big_def_to_ball'] = dist(db['act'], (sc.bx, sc.by)) - dist(db['S'], (sc.bx, sc.by))
    dsu = {d['id']: dist(d['S'], d['Ua']) for d in e['defs']}
    f['su_def'] = max(dsu, key=dsu.get); f['su_def_dist'] = dsu[f['su_def']]; f['mean_su_dist'] = float(np.mean(list(dsu.values())))
    # main threat
    m, s = int(np.argmax(A0r['c'])), int(np.argmax(A0['c']))
    f['main'], f['main_is_standing_top'] = int(sc.att_ids[m]), bool(m == s)
    f['main_cover_dt'] = float(arrival(deS, gk, A['stay'][m, :2]).min() - arrival(de, gk, A['stay'][m, :2]).min())   # plan-level warning, does not look at the reply to S
    f['main_static_change'] = float(S0['c'][m] - A0['c'][m]); f['main_new_off'] = bool(new[m])
    f['main_lane_exante_d'] = lane(deS, sc, A['stay'][m, :2], M) - lane(de, sc, A['stay'][m, :2], M)   # S widens the lane to where the main threat runs against staying put (no reply to S needed)
    # gainer
    dc = Sr['c'] - A0r['c']
    k = int(np.argmax(dc))
    f['has_k'] = bool(dc[k] > 1e-12)
    if not f['has_k']:
        f['cls'] = 'NONE'
        return f
    pos_sum = float(dc[dc > 0].sum())
    dest0, destS, destR, destU = (A[n][k, :2].copy() for n in SETUPS)
    f.update(k=int(sc.att_ids[k]), k_share=float(dc[k] / pos_sum), k_gain=float(dc[k]), k_is_target=bool(r['target'] == int(sc.att_ids[k])),
             k_is_mover=bool(k in rec_idx), k_is_main=bool(k == m), k_det=bool(sc.att_det[k]),
             k_w=[float(x['w'][k]) for x in (A0r, Sr, Rr, Ur)], k_p=[float(x['p'][k]) for x in (A0r, Sr, Rr, Ur)], k_V=[float(x['V'][k]) for x in (A0r, Sr, Rr, Ur)],
             k_off=[bool(x['off'][k]) for x in (A0, A0r, S0, Sr, U0, Ur)], k_run=dist(att[k], destS), k_run_dx=float(sg * (destS[0] - att[k, 0])),
             k_act=[float(att[k, 0]), float(att[k, 1])], k_dest=[[float(v) for v in x] for x in (dest0, destS, destR, destU)])
    f['k_same_run'] = bool(dist(dest0, destS) < (1e-9 if src == 'pos_own' else SAME_RUN))
    f['k_sprung'] = bool((not A0['off'][k]) and S0['off'][k] and (not Sr['off'][k]))
    if A0r['c'][k] > 0 and Sr['c'][k] > 0:
        lg = lambda x: math.log(x / (1 - x))
        cf = M.cf
        du = (cf[4] * (lg(Sr['p'][k]) - lg(A0r['p'][k])) + cf[5] * (Sr['V'][k] - A0r['V'][k])
              + cf[6] * (dist(destS, (sc.bx, sc.by)) - dist(dest0, (sc.bx, sc.by))) + cf[7] * sg * (destS[0] - dest0[0]))
        own = du + math.log(Sr['p'][k] / A0r['p'][k]) + math.log(Sr['V'][k] / A0r['V'][k])
        tot = math.log(Sr['c'][k] / A0r['c'][k])
        f.update(own=float(own), field=float(tot - own), own_share=float(own / tot) if tot != 0 else None)
    else:
        f.update(own=None, field=None, own_share=None)
    tA0 = arrival(de, gk, dest0)
    f['cover_dt'] = float(arrival(deS, gk, destS).min() - tA0.min()); f['cover_dt_Ua'] = float(arrival(deU, gk, destU).min() - tA0.min())
    f['k_lane'] = [lane(de, sc, dest0, M), lane(deS, sc, destS, M), lane(deU, sc, destU, M)]
    f['k_lane_d'], f['k_lane_d_Ua'] = f['k_lane'][1] - f['k_lane'][0], f['k_lane'][2] - f['k_lane'][0]
    f['k_lane_exante_d'] = lane(deS, sc, dest0, M) - f['k_lane'][0]   # the same spot as against staying put, only the defence changed
    f['k_gain_R'], f['k_gain_Ua'] = float(Rr['c'][k] - A0r['c'][k]), float(Ur['c'][k] - A0r['c'][k])
    f['k_static_change'] = float(S0['c'][k] - A0['c'][k])
    # the defender who reached k's spot under S first at the actual positions, and where S and Ua move him
    tA = arrival(de, gk, destS)
    c = int(tA.argmin())
    pa, ps, pu = de[c, :2], deS[c, :2], deU[c, :2]
    vc = (sg * (ps[0] - pa[0]), 0.0, abs(ps[1]) - abs(pa[1]))
    f.update(cov=int(sc.def_ids[c]), cov_det=bool(sc.def_det[c]), cov_move=dist(pa, ps), cov_dir=direction(vc),
             cov_to_dest=dist(pa, destS) - dist(ps, destS), cov_SU=dist(ps, pu))
    # the receiver whose choice weight falls most (FUNNELLED)
    dw = Sr['w'] - A0r['w']
    lo = int(np.argmin(dw))
    f.update(loser=int(sc.att_ids[lo]), loser_dw=float(dw[lo]), loser_p=[float(A0r['p'][lo]), float(Sr['p'][lo]), float(Ur['p'][lo])],
             loser_V=float(A0r['V'][lo]), loser_off_Sr=bool(Sr['off'][lo]),
             loser_lane_d=lane(deS, sc, A['S'][lo, :2], M) - lane(de, sc, A['stay'][lo, :2], M))
    f['cls'] = classify(f)
    return f


def classify(f, hi=OWN_HI, lo=OWN_LO):
    if not f.get('has_k'):
        return 'NONE'
    if f['k_sprung']:
        return 'SPRUNG_TRAP'
    if f['own_share'] is None or (isinstance(f['own_share'], float) and math.isnan(f['own_share'])):
        return 'OTHER'
    if f['own_share'] >= hi:
        return 'LEFT_THE_RUNNER' if f['k_same_run'] else 'OPENED_A_POCKET'
    if f['own_share'] <= lo:
        return 'FUNNELLED'
    return 'OTHER'


def _work(pair):
    e, r = pair
    pre = replies(r, e, _M)
    f = features(e, r, _M, 'pos', pre)
    g = features(e, r, _M, 'pos_own', pre)
    f['cls_own'] = g['cls']; f['backfire_own'] = g['backfire']; f['err_own'] = g['err']
    return f


def boot_rate(D, mask, n_boot=2000, seed=0):
    g = D[mask].groupby('match').backfire.agg(['sum', 'size']).reindex(sorted(D.match.unique()), fill_value=0)
    a, b = g['sum'].to_numpy(float), g['size'].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    num, den = a[idx].sum(1), b[idx].sum(1)
    v = num[den > 0] / den[den > 0]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def rate_row(D, mask, label):
    mask = mask.fillna(False).astype(bool)
    n, nb = int(mask.sum()), int((mask & D.backfire).sum())
    return dict(rule=label, n_hit=n, hit_share=round(n / len(D), 4), n_backfire=nb, backfire_rate=round(nb / n, 4) if n else None, ci95=boot_rate(D, mask) if n else None,
                lift=round(nb / n / D.backfire.mean(), 2) if n else None, share_of_backfires_caught=round(nb / int(D.backfire.sum()), 4))


def lane_thresholds(D, thresholds=(0.5, 0.75, 1.0, 1.5, 2.0)):
    """The main-threat lane rule at several widenings: passes where the static plan pulls the nearest defender at least t m further off
    the line from the ball to the main threat's spot (against staying put), and how many of them backfire."""
    return {f'{t:g}': rate_row(D, D.main_lane_exante_d >= t, f'lane to the main threat widened by {t:g} m or more') for t in thresholds}


def lane_thresholds_other_tests(R, D, thresholds=(0.5, 0.75, 1.0, 1.5, 2.0)):
    """The same main-threat lane rule with the backfire read under two other tests: after the reaction within 0.875 m (results/engine,
    S worse than staying put by more than 1e-9) and under the test draws of real movement (the mean over the 20 draws,
    results/robust/expected_plan, the same comparison). The widening is the plan's alone, so the passes a threshold picks are the same;
    only which of them backfire changes. Each with the base rate over every pass."""
    from .converged import TRUE_RADII
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    fe = R / 'robust' / 'expected_plan' / 'per_pass.jsonl'
    EP = {(q['match'], q['event_id']): q for q in map(json.loads, open(fe))} if fe.exists() else {}
    j = TRUE_RADII.index(0.875)
    keys = list(zip(D.match.astype(int), D.event_id))
    assert all(isinstance(e, str) for e in D.event_id), 'event ids must stay strings (pandas reads 8_19 as 819 unless told)'
    out = {}
    b875 = np.array([eng[k]['by_radius']['S'][j] > eng[k]['by_radius']['stay'][j] + 1e-9 for k in keys])
    out['r0_875'] = b875
    if EP and all(k in EP for k in keys):
        out['real'] = np.array([EP[k]['test']['S'] > EP[k]['test']['stay'] + 1e-9 for k in keys])
    res = {}
    for name, bf in out.items():
        D2 = D.assign(backfire=bf)
        res[name] = dict(n=len(D2), base_rate=round(float(D2.backfire.mean()), 4), by_threshold=lane_thresholds(D2, thresholds))
    return res


def load_names():
    names = {}
    try:
        for d in sorted((data_root() / 'matches').iterdir()):
            if d.is_dir():
                mj = json.loads((d / f'{d.name}_match.json').read_text())
                names[int(d.name)] = {p['id']: p['short_name'] for p in mj['players']}
    except Exception as ex:
        print(f'no player names ({ex}), ids only', flush=True)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--update', action='store_true', help='add the threshold table to an existing mechanisms.json from features.jsonl, without recomputing the replies')
    a = ap.parse_args()
    t0 = time.time()
    R = Path(a.results)
    if a.update:
        out = json.loads((R / 'mechanisms' / 'mechanisms.json').read_text())
        D = pd.read_json(R / 'mechanisms' / 'features.jsonl', lines=True, dtype={'event_id': str})   # left alone, pandas reads an id like 8_19 as the number 819
        out['lane_rule']['main_threat_by_threshold'] = lane_thresholds(D)
        out['lane_rule']['main_threat_other_tests'] = lane_thresholds_other_tests(R, D)
        (R / 'mechanisms' / 'mechanisms.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
        print(json.dumps(out['lane_rule']['main_threat_by_threshold'], indent=1))
        print(json.dumps(out['lane_rule']['main_threat_other_tests'], indent=1))
        return
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    summ = json.loads((R / 'engine' / 'summary.json').read_text())
    n_expect = int(round(summ['backfire_share'] * summ['n_passes']))
    print(f'{len(eng)} passes, {n_expect} backfire in results/engine/summary.json; {a.workers} processes', flush=True)
    F = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, f in enumerate(ex.map(_work, [(e, passes[(e['match'], e['event_id'])]) for e in eng], chunksize=8)):
            F.append(f)
            if (i + 1) % 200 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    D = pd.DataFrame(F)
    max_err, n_bf = float(D.err.max()), int(D.backfire.sum())
    print(f'largest gap between the recomputed and stored values {max_err:.2e} (solver reply only {float(D.err_own.max()):.2e}); {n_bf} passes backfire', flush=True)
    assert max_err < 1e-12 and float(D.err_own.max()) < 1e-12 and n_bf == n_expect, 'recomputed values or the backfire count do not match results/engine'
    B = D[D.backfire].copy()
    pt = lambda x: round(100 * float(x), 2)
    names = load_names()
    out = dict(n_passes=len(D), n_backfire=n_bf, backfire_share=float(D.backfire.mean()), max_abs_err=max_err, shot_rate_all=float(D.shot.mean()), shot_rate_backfire=float(B.shot.mean()),
               definitions=dict(backfire=f'BR_S > BR0 + {EPS_BF}, larger of the two replies at 3.5 m', own_share_hi=OWN_HI, own_share_lo=OWN_LO, same_run_m=SAME_RUN,
                                cover_dt_s=COVER_DT, lane_wider_m=LANE_DM, lane_mode=lane_setup(load_model().cf)[2], classes=LABEL))
    # classes
    tot = float(B.delta.sum())
    cls_tab, examples = [], {}
    for c in CLASSES:
        g = B[B.cls == c]
        dV = g.k_V.str[1] - g.k_V.str[0]
        cls_tab.append(dict(cls=c, n=len(g), share=round(len(g) / n_bf, 4), mean_delta_pp=pt(g.delta.mean()) if len(g) else None, share_of_total_delta=round(float(g.delta.sum()) / tot, 4),
                            n_ge_1pp=int((g.delta >= 0.01).sum()), shot_rate=round(float(g.shot.mean()), 4) if len(g) else None, gainer_is_main=round(float(g.k_is_main.mean()), 4) if len(g) else None,
                            cover_dt_mean=round(float(g.cover_dt.mean()), 3) if len(g) else None, n_cover_later=int((g.cover_dt >= COVER_DT).sum()),
                            n_lane_wider=int((g.k_lane_d >= LANE_DM).sum()), n_threat_higher=int((dV > 1e-9).sum()),
                            n_cover_later_or_lane_wider_or_threat_higher=int(((g.cover_dt >= COVER_DT) | (g.k_lane_d >= LANE_DM) | (dV > 1e-9)).sum()),
                            dp_mean=round(float((g.k_p.str[1] - g.k_p.str[0]).mean()), 3) if len(g) else None, dw_mean=round(float((g.k_w.str[1] - g.k_w.str[0]).mean()), 3) if len(g) else None,
                            loser_dp_mean=round(float((g.loser_p.str[1] - g.loser_p.str[0]).mean()), 3) if len(g) else None, n_loser_lane_narrower=int((g.loser_lane_d <= -LANE_DM).sum()),
                            n_new_offside=int((g.n_new_off > 0).sum()), n_mates_off_after_S=int((g.n_mates_off_after_S > 0).sum())))
        cand = g[(g.k_share >= 0.75) & g.k_det & g.cov_det & (g.n_mates_off_after_S == 0)].sort_values('delta', ascending=False).drop_duplicates('match').head(2)
        examples[c] = [dict(match=int(x.match), event_id=x.event_id, delta_pp=pt(x.delta), BR0=x.BR0, BR_S=x.BR_S, BR_Ua=x.BR_Ua,
                            gainer=int(x.k), gainer_name=names.get(int(x.match), {}).get(int(x.k)), defender=int(x.cov), defender_name=names.get(int(x.match), {}).get(int(x.cov)),
                            gainer_p=[round(v, 3) for v in x.k_p], gainer_w=[round(v, 3) for v in x.k_w], cover_dt=round(x.cover_dt, 2), lane=[round(v, 2) for v in x.k_lane])
                       for x in cand.itertuples(index=False)]
    out['classes'], out['examples'] = cls_tab, examples
    # controls
    ctrl = []
    for c in CLASSES:
        ctrl.append(rate_row(D, D.cls == c, c))
        ctrl.append(rate_row(D, (D.cls == c) & (D.k_is_main == True), c + ', gainer is the main threat'))     # noqa: E712
    ctrl.append(rate_row(D, D.k_is_main == True, 'gainer is the main threat (any class)'))                      # noqa: E712
    ctrl.append(rate_row(D, D.k_is_main == False, 'gainer is not the main threat (any class)'))                 # noqa: E712
    out['control_gainer'] = ctrl
    out['control_plan'] = [rate_row(D, D.n_new_off_movers > 0, 'S newly puts a reacting receiver offside'),
                           rate_row(D, D.main_cover_dt >= COVER_DT, 'cover of the main threat at least 0.2 s later'),
                           rate_row(D, D.main_static_change > 0.01, 'with the attack still S already raises the main threat by a point or more'),
                           rate_row(D, D.gS < 0.005, 'S promises less than half a point'),
                           rate_row(D, D.main_lane_exante_d >= LANE_DM, 'S widens the lane to the main threat by 1 m or more'),
                           rate_row(D, D.gS >= 0.05, 'S promises at least five points (reference)'),
                           rate_row(D, (D.n_new_off_movers > 0) | (D.main_cover_dt >= COVER_DT) | (D.gS < 0.005), 'any of the three warnings'),
                           rate_row(D, ~((D.n_new_off_movers > 0) | (D.main_cover_dt >= COVER_DT) | (D.gS < 0.005)), 'none of the three warnings')]
    # a rule a coach can say: the static plan pulls the nearest defender at least 1 m further off the line from the ball to the man who gains
    H = D[D.has_k == True]                                                                                                   # noqa: E712
    lw = lambda g, col: dict(n=len(g), n_hit=int((g[col] >= LANE_DM).sum()), share=round(float((g[col] >= LANE_DM).mean()), 4))
    out['reply_offside'] = {name: dict(n=int((D[f'n_rec_off_after_{name}'] > 0).sum()), share=round(float((D[f'n_rec_off_after_{name}'] > 0).mean()), 4)) for name in SETUPS}
    clean = (D[[f'n_rec_off_after_{n}' for n in ('stay', 'S', 'Ua')]].sum(axis=1) == 0)
    out['reply_offside']['backfire_share_without_any'] = dict(n=int(clean.sum()), share=round(float(D[clean].backfire.mean()), 4))
    out['lane_rule'] = dict(threshold_m=LANE_DM,
                            gainer_after_reply=dict(backfire=lw(H[H.backfire], 'k_lane_d'), no_backfire=lw(H[~H.backfire], 'k_lane_d'), rate=rate_row(H, H.k_lane_d >= LANE_DM, 'lane to the gainer widened by 1 m or more')),
                            gainer_same_spot=dict(backfire=lw(H[H.backfire], 'k_lane_exante_d'), no_backfire=lw(H[~H.backfire], 'k_lane_exante_d'),
                                                  rate=rate_row(H, H.k_lane_exante_d >= LANE_DM, 'lane to the gainer\'s spot against staying put widened by 1 m or more')),
                            main_threat_same_spot=dict(backfire=lw(D[D.backfire], 'main_lane_exante_d'), no_backfire=lw(D[~D.backfire], 'main_lane_exante_d'),
                                                       rate=rate_row(D, D.main_lane_exante_d >= LANE_DM, 'lane to the main threat widened by 1 m or more')))
    out['lane_rule']['main_threat_by_threshold'] = lane_thresholds(D)
    out['lane_rule']['main_threat_other_tests'] = lane_thresholds_other_tests(R, D)
    # the robust plan's answer, per class, at 3.5 m and at 0.875 m
    res = []
    for c in CLASSES + ['ALL']:
        g = B if c == 'ALL' else B[B.cls == c]
        if not len(g):
            res.append(dict(cls=c, n=0)); continue
        r0 = pd.DataFrame(list(g.r0875))
        res.append(dict(cls=c, n=len(g), Ua_below_stay=round(float((g.BR_Ua < g.BR0 - EPS_BF).mean()), 4), Ua_not_above_S=round(float((g.BR_Ua <= g.BR_S + EPS_BF).mean()), 4),
                        R_below_stay=round(float((g.BR_R < g.BR0 - EPS_BF).mean()), 4),
                        stay_minus_Ua_pp=pt((g.BR0 - g.BR_Ua).mean()), S_minus_Ua_pp=pt((g.BR_S - g.BR_Ua).mean()), stay_minus_R_pp=pt((g.BR0 - g.BR_R).mean()),
                        gainer_gain_S_pp=pt(g.k_gain.mean()), gainer_gain_Ua_pp=pt(g.k_gain_Ua.mean()), gainer_gain_Ua_le_0=round(float((g.k_gain_Ua <= 1e-12).mean()), 4),
                        cover_dt_S=round(float(g.cover_dt.mean()), 3), cover_dt_Ua=round(float(g.cover_dt_Ua.mean()), 3),
                        lane_d_S=round(float(g.k_lane_d.mean()), 2), lane_d_Ua=round(float(g.k_lane_d_Ua.mean()), 2),
                        gainer_p_stay_S_Ua=[round(float(g.k_p.str[i].mean()), 3) for i in (0, 1, 3)], gainer_w_stay_S_Ua=[round(float(g.k_w.str[i].mean()), 3) for i in (0, 1, 3)],
                        at_0875=dict(stay=pt(r0['stay'].mean()), S=pt(r0['S'].mean()), Ua=pt(r0['Ua'].mean()), S_above_stay=round(float((r0['S'] > r0['stay'] + EPS_BF).mean()), 4),
                                     Ua_below_stay=round(float((r0['Ua'] < r0['stay'] - EPS_BF).mean()), 4), Ua_below_S=round(float((r0['Ua'] < r0['S'] - EPS_BF).mean()), 4))))
    out['robust'] = res
    # sensitivity
    sens = {}
    for hi, lo in ((0.6, 0.4), (OWN_HI, OWN_LO), (0.75, 0.25)):
        sens[f'own_share_{hi:.2f}_{lo:.2f}'] = B.apply(lambda x: classify(x, hi, lo), axis=1).value_counts().reindex(CLASSES, fill_value=0).to_dict()
    sens['solver_reply_only'] = dict(n_backfire=int(D.backfire_own.sum()), classes=D[D.backfire_own].cls_own.value_counts().reindex(CLASSES, fill_value=0).to_dict(),
                                     same_class_on_judged_backfires=round(float((B.cls == B.cls_own).mean()), 4))
    sens['delta_ge_1pp'] = B[B.delta >= 0.01].cls.value_counts().reindex(CLASSES, fill_value=0).to_dict()
    sens['without_mate_left_offside'] = B[B.n_mates_off_after_S == 0].cls.value_counts().reindex(CLASSES, fill_value=0).to_dict()
    out['sensitivity'] = sens
    keep = ['match', 'event_id', 'shot', 'D0', 'BR0', 'D_S', 'BR_S', 'D_R', 'BR_R', 'D_Ua', 'BR_Ua', 'delta', 'cls', 'cls_own', 'k', 'k_share', 'k_is_main', 'k_same_run', 'k_sprung',
            'own_share', 'cover_dt', 'cover_dt_Ua', 'k_lane_d', 'k_lane_d_Ua', 'cov', 'cov_dir', 'loser', 'line_shift_S', 'line_shift_Ua', 'n_new_off', 'n_mates_off_after_S', 'gS']
    out['per_pass_backfire'] = json.loads(B[keep].to_json(orient='records'))
    dst = R / 'mechanisms'; dst.mkdir(parents=True, exist_ok=True)
    cols = [c for c in D.columns if c not in ('r0875', 'k_dest', 'ball')]
    D[cols].to_json(dst / 'features.jsonl', orient='records', lines=True)   # every pass, for later checks without recomputing the replies
    (dst / 'mechanisms.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(pd.DataFrame(cls_tab)[['cls', 'n', 'share', 'mean_delta_pp', 'shot_rate', 'gainer_is_main', 'n_cover_later', 'n_lane_wider']].to_string(index=False))
    print(pd.DataFrame(res)[['cls', 'n', 'Ua_below_stay', 'stay_minus_Ua_pp', 'S_minus_Ua_pp', 'gainer_gain_S_pp', 'gainer_gain_Ua_pp']].to_string(index=False))
    print(json.dumps(sens, indent=1))
    print(f'written {dst / "mechanisms.json"} in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
