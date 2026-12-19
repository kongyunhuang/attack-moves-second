"""
learned_judge.py, a danger model learned from real match outcomes, tested on unseen matches, then used to score the set-ups
============================
An independent judge for the defensive advice. It does not use the hand-built shot model of acup.danger. It learns
P(lead_to_shot) from player and ball positions only, on every second of possession in the 20 matches, and is first
checked out of match against a model that sees only the ball. Only if that gate passes does it score the stored set-ups.

Moments  every frame that is a multiple of 10 (one a second) covered by a player_possession event (the later-starting
         event when two cover it, as acup.possession_moments), anywhere on the pitch, with tracking in that frame and the
         frame's period equal to the event's. The ball is the tracked ball, or the player on the ball when the tracking has
         no ball. Label, lead_to_shot of the covering event. Attacking-third moments are those with sgn * ball x > 17.5.
Features (positions only, in the attacking direction, x and y multiplied by sgn, goal centre at (52.5, 0))
         ball x, y, distance and angle atan2(|y|, 52.5 - x) to the goal centre;
         the 5 attackers nearest the goal centre, each with x, y, distance to goal, distance to the nearest defender,
         defenders within 5 m, distance from the nearest defender to the segment ball to him, defenders nearer the goal;
         outfield defenders' x mean, x max, x std, y std; distance from the ball to the nearest defender beyond the ball.
         Defenders include the goalkeeper except in the four outfield statistics. Missing slots are NaN.
Model    HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
         random_state=0), other parameters at their defaults; the control model uses the 4 ball features only.
Gate 1   leave one match out (20 folds); on attacking-third moments, AUC(full) - AUC(ball only), 2000 match-level
         bootstrap resamples (numpy default_rng(0), rng.choice(matches, 20) each time), 95% interval above 0.
Gate 2   the 3,407 attacking-third passes of results/engine/engine_passes.jsonl, each scored only by the model that did
         not see its match. Set-ups, stay (actual positions), S, R (defs of engine_passes) and B (spots of
         results/robust/blend_plan/per_pass_lam0.5.jsonl, same order as defs), with the attack fixed; and stay, S, R after
         the attack reply (every receiver in recs moved to BR0, BR_S, BR_R, the others where they stood).
         C1, mean of p(R after reply) - p(S after reply), 95% interval below 0.
         C2, share of passes where p(set-up after reply) > p(stay after reply), R minus S, 95% interval below 0.

Input   the match files under ACUP_DATA (match.json, dynamic_events.csv, tracking_extrapolated.jsonl);
        results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl
Output  results/robust/learned_judge/
          moments.npz          features, labels and keys of every moment (the training data)
          extract_stats.json   moments and skips per match
          models/lomo_<match>.joblib   the full model fitted without that match, and its training matches
          moments_oof.csv      out-of-match predictions of both models for every moment
          per_pass_scores.csv  learned danger of every set-up for every pass, with the model used
          result.json          gate 1, gate 2, the means of each set-up, the self-checks

Usage
  ACUP_DATA=... PYTHONPATH=src python -u -m acup.learned_judge extract --workers 6
  PYTHONPATH=src python -u -m acup.learned_judge gate1
  PYTHONPATH=src python -u -m acup.learned_judge gate2      (refuses to run unless gate 1 passed)
  ACUP_DATA=... PYTHONPATH=src python -u -m acup.learned_judge check
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .data import data_root, match_ids

EVERY = 10
GX = 52.5                 # goal centre in the attacking direction, the 105 m frame of acup.danger
N_ATT = 5
NEAR = 5.0
FINAL_THIRD = 17.5
N_BOOT, SEED = 2000, 0
_M_B = None
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
OUT = Path('results') / 'robust' / 'learned_judge'

BALL_NAMES = ['ball_x', 'ball_y', 'ball_goal_dist', 'ball_goal_angle']
ATT_FIELDS = ['x', 'y', 'goal_dist', 'nearest_def', 'defs_5m', 'lane_def', 'defs_nearer_goal']
FEATURE_NAMES = (BALL_NAMES + [f'att{i + 1}_{f}' for i in range(N_ATT) for f in ATT_FIELDS]
                 + ['def_x_mean', 'def_x_max', 'def_x_std', 'def_y_std', 'goalside_def_ball_dist'])
N_BALL = len(BALL_NAMES)


# ---------------------------------------------------------------- features

def features(att_xy, def_xy, def_gk, ball, sgn):
    """Feature vector (float64, len(FEATURE_NAMES)) of one scene, from positions only.
    att_xy (n, 2) and def_xy (m, 2) in the SkillCorner pitch frame, def_gk (m,) bool, ball (2,), sgn 1 or -1.
    Players are put in a canonical order first, so the result does not depend on the order they are given in."""
    a = np.asarray(att_xy, dtype=np.float64).reshape(-1, 2) * sgn
    d = np.asarray(def_xy, dtype=np.float64).reshape(-1, 2) * sgn
    gk = np.asarray(def_gk, dtype=bool).reshape(-1)
    bx, by = float(ball[0]) * sgn, float(ball[1]) * sgn
    oa = np.lexsort((a[:, 1], a[:, 0])); a = a[oa]
    od = np.lexsort((d[:, 1], d[:, 0])); d = d[od]; gk = gk[od]
    f = np.full(len(FEATURE_NAMES), np.nan)
    f[0], f[1] = bx, by
    f[2] = math.hypot(GX - bx, by)
    f[3] = math.atan2(abs(by), GX - bx)
    a_goal = np.hypot(GX - a[:, 0], a[:, 1])
    d_goal = np.hypot(GX - d[:, 0], d[:, 1])
    top = np.argsort(a_goal, kind='stable')[:N_ATT]
    for i, k in enumerate(top):
        j = N_BALL + i * len(ATT_FIELDS)
        px, py = a[k]
        f[j], f[j + 1], f[j + 2] = px, py, a_goal[k]
        if len(d):
            dd = np.hypot(d[:, 0] - px, d[:, 1] - py)
            f[j + 3] = dd.min()
            f[j + 4] = float((dd < NEAR).sum())
            vx, vy = px - bx, py - by
            L2 = vx * vx + vy * vy
            t = np.zeros(len(d)) if L2 == 0.0 else np.clip(((d[:, 0] - bx) * vx + (d[:, 1] - by) * vy) / L2, 0.0, 1.0)
            f[j + 5] = np.hypot(bx + t * vx - d[:, 0], by + t * vy - d[:, 1]).min()
            f[j + 6] = float((d_goal < a_goal[k]).sum())
        else:
            f[j + 4] = f[j + 6] = 0.0
    j = N_BALL + N_ATT * len(ATT_FIELDS)
    o = d[~gk]
    if len(o):
        f[j], f[j + 1] = o[:, 0].mean(), o[:, 0].max()
        f[j + 2], f[j + 3] = o[:, 0].std(), o[:, 1].std()
    g = d[d[:, 0] > bx]
    if len(g):
        f[j + 4] = np.hypot(g[:, 0] - bx, g[:, 1] - by).min()
    return f


def scene_features(players, ball, sgn, overrides=None):
    """Features of a passes.jsonl-style player list [[id, x, y, vx, vy, is_att, gk, det], ...], with the positions of
    some players replaced by overrides {id: (x, y)}."""
    ov = overrides or {}
    att, de, gk = [], [], []
    for p in players:
        xy = ov.get(p[0], (p[1], p[2]))
        if p[5]:
            att.append(xy)
        else:
            de.append(xy); gk.append(bool(p[6]))
    return features(att, de, gk, ball, sgn)


# ---------------------------------------------------------------- moments

def extract_match(mid, root):
    d = Path(root) / 'matches' / str(mid)
    match = json.loads((d / f'{mid}_match.json').read_text())
    home = match['home_team']['id']
    roles = {p['id']: dict(team='home' if p['team_id'] == home else 'away', gk=p['player_role']['acronym'] == 'GK') for p in match['players']}
    ev = pd.read_csv(d / f'{mid}_dynamic_events.csv', low_memory=False)
    for pid, tid in ev[['player_id', 'team_id']].dropna().drop_duplicates().itertuples(index=False):   # roster fill, as acup.data
        if int(pid) not in roles:
            roles[int(pid)] = dict(team='home' if int(tid) == home else 'away', gk=False)
    pp = ev[ev.event_type == 'player_possession'].sort_values('frame_start', kind='mergesort')
    cover = {}
    for r in pp.itertuples():
        for f in range(int(r.frame_start), int(r.frame_end) + 1):
            if f % EVERY == 0:
                cover[f] = r            # the later-starting event wins
    frames = {}
    with open(d / f'{mid}_tracking_extrapolated.jsonl', 'rb') as fh:
        for line in fh:
            i = line.find(b',')
            fr = int(line[10:i])
            if fr in cover:
                frames[fr] = json.loads(line)
    X, keys = [], []
    skip = dict(no_tracking=0, other_period=0, no_ball=0)
    for f in sorted(cover):
        r = cover[f]
        g = frames.get(f)
        if not g or not g['player_data']:
            skip['no_tracking'] += 1; continue
        if g['period'] != int(r.period):
            skip['other_period'] += 1; continue
        carrier = int(r.player_id); team = roles[carrier]['team']
        sgn = 1.0 if r.attacking_side == 'left_to_right' else -1.0
        pl = [p for p in g['player_data'] if p['player_id'] in roles]
        if g['ball_data'].get('x') is not None:
            bx, by = g['ball_data']['x'], g['ball_data']['y']
        else:
            c = next((p for p in pl if p['player_id'] == carrier), None)
            if c is None:
                skip['no_ball'] += 1; continue
            bx, by = c['x'], c['y']
        bx, by = round(bx, 2), round(by, 2)
        att = [(round(p['x'], 2), round(p['y'], 2)) for p in pl if roles[p['player_id']]['team'] == team]
        de = [(round(p['x'], 2), round(p['y'], 2)) for p in pl if roles[p['player_id']]['team'] != team]
        gk = [roles[p['player_id']]['gk'] for p in pl if roles[p['player_id']]['team'] != team]
        X.append(features(att, de, gk, (bx, by), sgn))
        y = bool(r.lead_to_shot) if pd.notna(r.lead_to_shot) else False
        keys.append((mid, f, int(r.period), str(r.event_id), carrier, sgn, int(y), int(sgn * bx > FINAL_THIRD)))
    return np.array(X).reshape(-1, len(FEATURE_NAMES)), keys, dict(match=mid, covered_seconds=len(cover), moments=len(keys), **skip)


def _extract_one(args):
    return extract_match(*args)


def extract(a):
    root = data_root(); out = Path(a.results) / 'robust' / 'learned_judge'; out.mkdir(parents=True, exist_ok=True)
    ids = match_ids(root)
    t0 = time.time(); Xs, ks, stats = [], [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, (X, keys, st) in enumerate(ex.map(_extract_one, [(m, root) for m in ids]), 1):
            Xs.append(X); ks.extend(keys); stats.append(st)
            el = time.time() - t0
            print(f'[{k}/{len(ids)}] {st}  {el:.0f} s', flush=True)
    X = np.vstack(Xs)
    kk = list(zip(*ks))
    np.savez_compressed(out / 'moments.npz', X=X, match=np.array(kk[0], np.int64), frame=np.array(kk[1], np.int64),
                        period=np.array(kk[2], np.int64), event_id=np.array(kk[3]), carrier=np.array(kk[4], np.int64),
                        sgn=np.array(kk[5], np.float64), y=np.array(kk[6], np.int64), final_third=np.array(kk[7], np.int64),
                        feature_names=np.array(FEATURE_NAMES))
    (out / 'extract_stats.json').write_text(json.dumps(stats, indent=1))
    print(f'{len(X)} moments ({int(np.sum(kk[7]))} in the attacking third, {int(np.sum(kk[6]))} lead_to_shot) written to {out / "moments.npz"} in {time.time() - t0:.0f} s', flush=True)


def load_moments(results='results'):
    z = np.load(Path(results) / 'robust' / 'learned_judge' / 'moments.npz', allow_pickle=False)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- bootstrap

def boot_counts(matches):
    """Multiplicity of each match in each of the N_BOOT resamples, the draws of acup's earlier tests (h8)."""
    rng = np.random.default_rng(SEED)
    ms = np.array(matches)
    pos = {m: i for i, m in enumerate(ms)}
    C = np.zeros((N_BOOT, len(ms)), np.int64)
    for b in range(N_BOOT):
        for m in rng.choice(ms, len(ms)):
            C[b, pos[m]] += 1
    return ms, C


def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def boot_auc(y, scores, mm, ms, C):
    """AUC of each score column on every resample (the resample weights each moment by its match's multiplicity)."""
    idx = np.searchsorted(ms, mm)
    out = np.empty((len(C), len(scores)))
    for b in range(len(C)):
        w = C[b][idx]
        keep = w > 0
        for j, s in enumerate(scores):
            out[b, j] = roc_auc_score(y[keep], s[keep], sample_weight=w[keep])
    return out


def boot_mean(v, mm, ms, C):
    """Mean of v on every resample, each item weighted by its match's multiplicity."""
    idx = np.searchsorted(ms, mm)
    sums = np.array([v[idx == i].sum() for i in range(len(ms))])
    ns = np.array([(idx == i).sum() for i in range(len(ms))], float)
    return (C @ sums) / (C @ ns)


# ---------------------------------------------------------------- gate 1

def fit(X, y):
    return HistGradientBoostingClassifier(**HGB).fit(X, y)


def gate1(a):
    out = Path(a.results) / 'robust' / 'learned_judge'; (out / 'models').mkdir(parents=True, exist_ok=True)
    M = load_moments(a.results)
    X, y, mm, ft = M['X'], M['y'], M['match'], M['final_third'].astype(bool)
    ms = np.array(sorted(set(mm.tolist())))
    p_full = np.full(len(y), np.nan); p_ball = np.full(len(y), np.nan)
    t0 = time.time(); folds = []
    for k, m in enumerate(ms, 1):
        tr, te = mm != m, mm == m
        full = fit(X[tr], y[tr]); ball = fit(X[tr][:, :N_BALL], y[tr])
        p_full[te] = full.predict_proba(X[te])[:, 1]; p_ball[te] = ball.predict_proba(X[te][:, :N_BALL])[:, 1]
        train_matches = sorted(set(mm[tr].tolist()))
        joblib.dump(dict(model=full, held_out=int(m), train_matches=train_matches, n_train=int(tr.sum()),
                         feature_names=FEATURE_NAMES, params=HGB), out / 'models' / f'lomo_{m}.joblib')
        folds.append(dict(held_out=int(m), n_train=int(tr.sum()), n_test=int(te.sum()), n_iter_full=int(full.n_iter_), n_iter_ball=int(ball.n_iter_)))
        el = time.time() - t0
        print(f'  fold {k}/{len(ms)} held out {m}: train {tr.sum()}, test {te.sum()}, iterations {full.n_iter_}/{ball.n_iter_}  {el:.0f} s, about {el / k * (len(ms) - k):.0f} s left', flush=True)
    pd.DataFrame(dict(match=mm, frame=M['frame'], event_id=M['event_id'], sgn=M['sgn'], final_third=ft.astype(int), lead_to_shot=y,
                      p_full=p_full, p_ball=p_ball)).to_csv(out / 'moments_oof.csv', index=False)
    print('bootstrapping', flush=True)
    ms_b, C = boot_counts(ms)
    res = {}
    for lab, sel in (('full_pitch', np.ones(len(y), bool)), ('attacking_third', ft)):
        B = boot_auc(y[sel], [p_full[sel], p_ball[sel]], mm[sel], ms_b, C)
        af, ab = roc_auc_score(y[sel], p_full[sel]), roc_auc_score(y[sel], p_ball[sel])
        res[lab] = dict(n=int(sel.sum()), positives=int(y[sel].sum()), auc_full=float(af), auc_full_ci=ci(B[:, 0]),
                        auc_ball=float(ab), auc_ball_ci=ci(B[:, 1]), diff=float(af - ab), diff_ci=ci(B[:, 0] - B[:, 1]))
        print(f'  {lab}: n {sel.sum()}, AUC full {af:.4f} {ci(B[:, 0])}, ball only {ab:.4f} {ci(B[:, 1])}, difference {af - ab:+.4f} {ci(B[:, 0] - B[:, 1])}', flush=True)
    g1 = res['attacking_third']['diff_ci'][0] > 0
    result = dict(gate1=dict(passed=bool(g1), rule='attacking-third AUC(full) - AUC(ball only), 95% match bootstrap interval above 0', **res),
                  moments=dict(n=int(len(y)), attacking_third=int(ft.sum()), positives=int(y.sum())),
                  features=FEATURE_NAMES, params=HGB, folds=folds, n_boot=N_BOOT, seed=SEED, seconds_gate1=round(time.time() - t0, 1))
    (out / 'result.json').write_text(json.dumps(result, indent=1))
    print(f'G1 {"passed" if g1 else "NOT passed"}; written to {out / "result.json"}', flush=True)


# ---------------------------------------------------------------- gate 2

SETUPS = ('stay', 'S', 'R', 'B', 'stay_reply', 'S_reply', 'R_reply')


def pass_scenes(results='results'):
    """For every pass of engine_passes, its passes.jsonl record and the override dict of each set-up."""
    res = Path(results)
    recs = {}
    for line in open(res / 'passes.jsonl'):
        r = json.loads(line)
        recs[(r['match'], r['event_id'])] = r
    blend = {}
    for line in open(res / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'):
        q = json.loads(line)
        blend[(q['match'], q['event_id'])] = q['spots']
    rows = []
    for line in open(res / 'engine' / 'engine_passes.jsonl'):
        e = json.loads(line)
        r = recs[(e['match'], e['event_id'])]
        spots = blend[(e['match'], e['event_id'])]
        assert len(spots) == len(e['defs'])
        ov = dict(stay={}, S={}, R={}, B={}, stay_reply={}, S_reply={}, R_reply={})
        for dq, sp in zip(e['defs'], spots):
            ov['S'][dq['id']] = tuple(dq['S']); ov['R'][dq['id']] = tuple(dq['R']); ov['B'][dq['id']] = tuple(sp)
        ov['S_reply'].update(ov['S']); ov['R_reply'].update(ov['R'])
        for rq in e['recs']:
            ov['stay_reply'][rq['id']] = tuple(rq['BR0']); ov['S_reply'][rq['id']] = tuple(rq['BR_S']); ov['R_reply'][rq['id']] = tuple(rq['BR_R'])
        rows.append((e, r, ov))
    return rows


def gate2(a):
    out = Path(a.results) / 'robust' / 'learned_judge'
    result = json.loads((out / 'result.json').read_text())
    if not result['gate1']['passed']:
        raise SystemExit('gate 1 did not pass; gate 2 is not run')
    t0 = time.time()
    rows = pass_scenes(a.results)
    by_match = {}
    for e, r, ov in rows:
        by_match.setdefault(e['match'], []).append((e, r, ov))
    n_bad_act = 0
    table = []
    for k, (m, rs) in enumerate(sorted(by_match.items()), 1):
        mdl = joblib.load(out / 'models' / f'lomo_{m}.joblib')
        assert mdl['held_out'] == m and m not in mdl['train_matches']
        F = {s: [] for s in SETUPS}
        for e, r, ov in rs:
            pos = {p[0]: (p[1], p[2]) for p in r['players']}
            n_bad_act += sum(tuple(q['act']) != pos[q['id']] for q in e['defs'] + e['recs'])
            for s in SETUPS:
                F[s].append(scene_features(r['players'], r['ball'], r['sgn'], ov[s]))
        P = {s: mdl['model'].predict_proba(np.array(F[s]))[:, 1] for s in SETUPS}
        for i, (e, r, ov) in enumerate(rs):
            table.append(dict(match=m, event_id=e['event_id'], frame=e['frame'], model=f'lomo_{m}', model_held_out=mdl['held_out'],
                              lead_to_shot=int(e['lead_to_shot']), **{f'p_{s}': float(P[s][i]) for s in SETUPS}))
        print(f'  [{k}/{len(by_match)}] match {m}: {len(rs)} passes scored by lomo_{m}  {time.time() - t0:.0f} s', flush=True)
    T = pd.DataFrame(table)
    T.to_csv(out / 'per_pass_scores.csv', index=False)
    mm = T['match'].to_numpy()
    ms_b, C = boot_counts(sorted(set(mm.tolist())))
    d = (T['p_R_reply'] - T['p_S_reply']).to_numpy()
    wS = (T['p_S_reply'] > T['p_stay_reply']).to_numpy().astype(float)
    wR = (T['p_R_reply'] > T['p_stay_reply']).to_numpy().astype(float)
    bd = boot_mean(d, mm, ms_b, C); bS = boot_mean(wS, mm, ms_b, C); bR = boot_mean(wR, mm, ms_b, C)
    c1 = dict(mean_R_minus_S=float(d.mean()), ci=ci(bd), passed=bool(ci(bd)[1] < 0))
    c2 = dict(share_worse_than_stay_S=float(wS.mean()), share_worse_than_stay_S_ci=ci(bS),
              share_worse_than_stay_R=float(wR.mean()), share_worse_than_stay_R_ci=ci(bR),
              R_minus_S=float(wR.mean() - wS.mean()), ci=ci(bR - bS), passed=bool(ci(bR - bS)[1] < 0))
    means = {}
    for s in SETUPS:
        v = T[f'p_{s}'].to_numpy()
        means[s] = dict(mean=float(v.mean()), ci=ci(boot_mean(v, mm, ms_b, C)))
    result['gate2'] = dict(passed=bool(c1['passed'] and c2['passed']), n_passes=int(len(T)), C1=c1, C2=c2,
                           means_after_reply={s: means[f'{s}_reply'] for s in ('stay', 'S', 'R')},
                           means_attack_fixed={s: means[s] for s in ('stay', 'S', 'R', 'B')},
                           stored_act_mismatches=int(n_bad_act), seconds=round(time.time() - t0, 1))
    (out / 'result.json').write_text(json.dumps(result, indent=1))
    print(f'C1 mean R - S {c1["mean_R_minus_S"]:+.5f} {c1["ci"]} {"passed" if c1["passed"] else "not passed"}', flush=True)
    print(f'C2 worse than stay, S {wS.mean():.4f}, R {wR.mean():.4f}, R - S {c2["R_minus_S"]:+.4f} {c2["ci"]} {"passed" if c2["passed"] else "not passed"}', flush=True)
    for s in SETUPS:
        print(f'  mean learned danger {s}: {means[s]["mean"]:.5f} {means[s]["ci"]}', flush=True)
    print(f'gate 2 {"passed" if result["gate2"]["passed"] else "NOT passed"}; stored act mismatches {n_bad_act}; written to {out}', flush=True)


# ---------------------------------------------------------------- H11, the robust plan after its own reply

def _reply_b_init():
    global _M_B
    from .danger import load_model
    _M_B = load_model()


def _reply_b_one(arg):
    """The reply within 3.5 m to the robust plan's spots of one pass, judged as results/robust/blend_plan (acup.multistart.judge_all):
    the solver's own reply, then the reply on the fine grid, the larger of the two. Returns both sets of reply positions and checks
    that the hand-built danger at the larger one's positions is the stored by_radius value at 3.5 m, within 1e-12 (the stored spots are
    rounded to 1e-4 m, which moves the judged values by float noise, as the header of acup.blend_plan says)."""
    from .converged import JUDGE_DIV, TRUE_RADII, fine_reply, movers, steps
    from .danger import danger
    from .engine import Config
    from .grid_converge import CAP, reply
    r, e, b = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M_B, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    assert [int(sc.att_ids[k]) for k in rec] == [q['id'] for q in e['recs']]
    att, de = sc.att, sc.def_
    de[dfn, :2] = np.array(b['spots'])
    rad = 3.5
    agx, agy, ox, oy = steps(rad)
    t_own = np.empty((len(rec), 2)); t_fine = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, t_own, st)
    fine = fine_reply(att, de, args, rec, rcx, rcy, rad, cfg.att_rounds, JUDGE_DIV, t_fine, st)
    big = t_own if own >= fine else t_fine
    stored = b['by_radius'][list(TRUE_RADII).index(rad)]

    def at(pos):
        keep = att[rec, :2].copy(); att[rec, :2] = pos; v = float(danger(att, de, *args)); att[rec, :2] = keep; return v
    v_big, v_own = at(big), at(t_own)
    return dict(match=e['match'], event_id=e['event_id'], recs=[int(sc.att_ids[k]) for k in rec],
                BR_B=big.tolist(), BR_B_own=t_own.tolist(), own=float(own), fine=float(fine), larger='own' if own >= fine else 'fine',
                by_radius_3_5=stored, danger_at_BR_B=v_big, danger_at_BR_B_own=v_own,
                max_minus_stored=float(max(own, fine)) - stored, danger_at_BR_B_minus_stored=v_big - stored, danger_at_BR_B_own_minus_own=v_own - float(own))


REPLY_B_CHECKS = ('max_minus_stored', 'danger_at_BR_B_minus_stored', 'danger_at_BR_B_own_minus_own')


def reply_b(a):
    """BR_B for every pass (results/robust/learned_judge/reply_b.jsonl); stops if any check fails."""
    res = Path(a.results); out = res / 'robust' / 'learned_judge'
    recs = {(r['match'], r['event_id']): r for r in map(json.loads, open(res / 'passes.jsonl'))}
    blend = {(q['match'], q['event_id']): q for q in map(json.loads, open(res / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    eng = [json.loads(l) for l in open(res / 'engine' / 'engine_passes.jsonl')]
    jobs = [(recs[(e['match'], e['event_id'])], e, blend[(e['match'], e['event_id'])]) for e in eng]
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_reply_b_init) as ex:
        for i, q in enumerate(ex.map(_reply_b_one, jobs, chunksize=8), 1):
            rows.append(q)
            if i % 200 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f'  {i}/{len(jobs)} passes  {el:.0f} s, about {el / i * (len(jobs) - i):.0f} s left', flush=True)
    with open(out / 'reply_b.jsonl', 'w') as f:
        for q in rows:
            f.write(json.dumps(q) + '\n')
    bad = [k for k in REPLY_B_CHECKS if max(abs(q[k]) for q in rows) > 1e-12]
    print(f'{len(rows)} passes; larger reply the solver\'s own on {sum(q["larger"] == "own" for q in rows)}, the fine grid on '
          f'{sum(q["larger"] == "fine" for q in rows)}; checks {"all hold" if not bad else "FAIL " + ", ".join(bad)}; {time.time() - t0:.0f} s', flush=True)
    if bad:
        raise SystemExit('a check failed; H11 is not scored')


def h11(a):
    """D1 and D2 of H11: the robust plan B after its own reply against the static plan S after its reply, scored by the out-of-match
    models of gate 1 (not refitted). The verdict uses the reply rule of results/engine's stored replies for every set-up
    (--rule own, the solver's own reply); --rule larger uses the larger of the two replies for B only."""
    out = Path(a.results) / 'robust' / 'learned_judge'
    result = json.loads((out / 'result.json').read_text())
    RB = {(q['match'], q['event_id']): q for q in map(json.loads, open(out / 'reply_b.jsonl'))}
    worst = {k: max(abs(q[k]) for q in RB.values()) for k in REPLY_B_CHECKS}
    if any(v > 1e-12 for v in worst.values()):
        raise SystemExit(f'the reply check does not hold {worst}; H11 is not scored')
    rows = pass_scenes(a.results)
    table = []
    by_match = {}
    for e, r, ov in rows:
        by_match.setdefault(e['match'], []).append((e, r, ov))
    for m, rs in sorted(by_match.items()):
        mdl = joblib.load(out / 'models' / f'lomo_{m}.joblib')
        assert mdl['held_out'] == m and m not in mdl['train_matches']
        F = {s: [] for s in ('stay_reply', 'S_reply', 'B_reply', 'B_reply_larger')}
        for e, r, ov in rs:
            q = RB[(e['match'], e['event_id'])]
            assert q['recs'] == [rq['id'] for rq in e['recs']]
            for s, key in (('B_reply', 'BR_B_own'), ('B_reply_larger', 'BR_B')):
                o = dict(ov['B']); o.update({rid: tuple(p) for rid, p in zip(q['recs'], q[key])})
                F[s].append(scene_features(r['players'], r['ball'], r['sgn'], o))
            for s in ('stay_reply', 'S_reply'):
                F[s].append(scene_features(r['players'], r['ball'], r['sgn'], ov[s]))
        P = {s: mdl['model'].predict_proba(np.array(F[s]))[:, 1] for s in F}
        for i, (e, r, ov) in enumerate(rs):
            table.append(dict(match=m, event_id=e['event_id'], model=f'lomo_{m}', **{f'p_{s}': float(P[s][i]) for s in P}))
    T = pd.DataFrame(table)
    T.to_csv(out / 'per_pass_scores_h11.csv', index=False)
    mm = T['match'].to_numpy()
    ms_b, C = boot_counts(sorted(set(mm.tolist())))
    wS = (T['p_S_reply'] > T['p_stay_reply']).to_numpy().astype(float)
    res = {}
    for name, col in (('own', 'p_B_reply'), ('larger', 'p_B_reply_larger')):
        d = (T[col] - T['p_S_reply']).to_numpy()
        wB = (T[col] > T['p_stay_reply']).to_numpy().astype(float)
        bd, bS, bB = boot_mean(d, mm, ms_b, C), boot_mean(wS, mm, ms_b, C), boot_mean(wB, mm, ms_b, C)
        D1 = dict(mean_B_minus_S=float(d.mean()), ci=ci(bd), passed=bool(ci(bd)[1] < 0))
        D2 = dict(share_worse_than_stay_S=float(wS.mean()), share_worse_than_stay_B=float(wB.mean()), share_worse_than_stay_B_ci=ci(bB),
                  B_minus_S=float(wB.mean() - wS.mean()), ci=ci(bB - bS), passed=bool(ci(bB - bS)[1] < 0))
        res[name] = dict(passed=bool(D1['passed'] and D2['passed']), D1=D1, D2=D2,
                         mean_B_after_reply=dict(mean=float(T[col].mean()), ci=ci(boot_mean(T[col].to_numpy(), mm, ms_b, C))))
    RBs = list(RB.values())
    result['h11'] = dict(n_passes=int(len(T)), verdict_rule=a.rule, passed=res[a.rule]['passed'], by_rule=res,
                         reply_checks=dict(larger_from_own=sum(q['larger'] == 'own' for q in RBs), larger_from_fine=sum(q['larger'] == 'fine' for q in RBs),
                                           largest_abs_difference=worst, tolerance=1e-12,
                                           exactly_equal={k: sum(q[k] == 0 for q in RBs) for k in REPLY_B_CHECKS}))
    (out / 'result.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result['h11'], indent=1), flush=True)


# ---------------------------------------------------------------- independent check

def check(a):
    """(1) features of the real positions of passes.jsonl equal, bit for bit, the training features of the same frame;
    (2) every pass is scored by the model that did not see its match: the stored score is reproduced by that model only,
    and refitting that model without the match gives the same predictions."""
    out = Path(a.results) / 'robust' / 'learned_judge'
    M = load_moments(a.results)
    key = {(int(m), int(f)): i for i, (m, f) in enumerate(zip(M['match'], M['frame']))}
    n_cmp = n_same = 0; worst = 0.0
    for line in open(Path(a.results) / 'passes.jsonl'):
        r = json.loads(line)
        i = key.get((r['match'], r['frame']))
        if i is None or M['event_id'][i] != r['event_id']:
            continue
        f = scene_features(r['players'], r['ball'], r['sgn'])
        same = np.array_equal(f, M['X'][i], equal_nan=True)
        n_cmp += 1; n_same += same
        if not same:
            worst = max(worst, float(np.nanmax(np.abs(f - M['X'][i]))))
    print(f'(1) passes whose release frame is a training moment of the same event: {n_cmp}; features identical bit for bit: {n_same}; largest difference otherwise {worst}', flush=True)
    chk = dict(feature_frames_compared=n_cmp, feature_frames_identical=n_same)
    T = pd.read_csv(out / 'per_pass_scores.csv', float_precision='round_trip') if (out / 'per_pass_scores.csv').exists() else None
    models = {m: joblib.load(out / 'models' / f'lomo_{m}.joblib') for m in sorted(set(M['match'].tolist()))}
    rows = []
    if T is not None:
        scenes = {(e['match'], e['event_id']): r for e, r, ov in pass_scenes(a.results)}
        F = np.array([scene_features(scenes[(m, ev)]['players'], scenes[(m, ev)]['ball'], scenes[(m, ev)]['sgn'])
                      for m, ev in zip(T['match'], T['event_id'])])
        allp = {m: d['model'].predict_proba(F)[:, 1] for m, d in models.items()}
        stored = T['p_stay'].to_numpy()
        print('(2) match | passes | model used | that model trained on this match | models reproducing the stored score | refit without the match identical')
        for m in sorted(models):
            sel = (T['match'] == m).to_numpy()
            hits = [mm for mm in models if np.array_equal(allp[mm][sel], stored[sel])]
            tr = M['match'] != m
            refit = fit(M['X'][tr], M['y'][tr])
            same_refit = bool(np.array_equal(refit.predict_proba(M['X'][M['match'] == m])[:, 1],
                                             models[m]['model'].predict_proba(M['X'][M['match'] == m])[:, 1]))
            used = sorted(set(T.loc[sel, 'model']))
            row = dict(match=m, passes=int(sel.sum()), model_used=used, trained_on_this_match=bool(m in models[m]['train_matches']),
                       models_reproducing=hits, refit_identical=same_refit)
            rows.append(row)
            print(f'  {m} | {sel.sum():4d} | {",".join(used)} | {row["trained_on_this_match"]} | {hits} | {same_refit}', flush=True)
        ok = all(r['models_reproducing'] == [r['match']] and not r['trained_on_this_match'] and r['refit_identical']
                 and r['model_used'] == [f'lomo_{r["match"]}'] for r in rows)
        chk.update(scoring_table=rows, scoring_only_unseen_model=bool(ok))
        print(f'(2) every pass scored only by the model that did not see its match: {ok}', flush=True)
    res = json.loads((out / 'result.json').read_text())
    res['check'] = chk
    (out / 'result.json').write_text(json.dumps(res, indent=1, default=int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('extract', 'gate1', 'gate2', 'check', 'reply_b', 'h11'))
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--rule', choices=('own', 'larger'), default='own', help='h11: the reply rule of the verdict for B')
    a = ap.parse_args()
    dict(extract=extract, gate1=gate1, gate2=gate2, check=check, reply_b=reply_b, h11=h11)[a.step](a)


if __name__ == '__main__':
    main()
