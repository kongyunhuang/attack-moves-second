"""
fit.py, refit from the data the three parameter sets used by the what-if engine (threat surface, pass success calibration, pass choice model), plus leave-one-match-out versions
============================
Refitting on all 20 matches gives the same three JSON files as in params/.
  threat_surface  uses only the start of each possession and lead_to_shot from the dynamic events; share of 5 m cells that led to a shot, mirrored in |y|, 3 by 3 neighbourhood shrinkage (k = 20)
  score_grid      possession probability at the target point of each pass under 108 sets of control parameters (tti_sigma, lambda, ball speed), stored as float32 (as a Float32Array in JavaScript)
  calibrate       pick the grid set with the lowest log loss, then fit a logistic regression of logit(p) plus a linear and a quadratic distance term (sklearn default L2, C = 1)
  calibrate_lane  the success model the engine uses, the same regression with the lane distance (acup.danger.lane_dist) as a fourth
                  term, fitted jointly, and the grid set chosen by the log loss of that joint model. lomo_metrics writes the pooled
                  leave-one-match-out log loss and AUC with and without the lane term (lomo_metrics.json)
                  LANE_MODE 'mid' measures the lane with 2 m left out at each end (lane_mid_features, acup.danger.lane_dist_mid) and writes
                  the coefficient as lane_mid_coef (as_mid); lomo_metrics.json then also holds lane_trim, the receiver-end-only lane,
                  and distance, a baseline without pitch control (logistic regression on pass distance, its forward part and
                  distance squared)
  choice          features of the possible receivers of each pass (rounded to 4, 5, 2, 2 decimals), conditional logit by maximum likelihood (L-BFGS-B, started from 0)
fit_params fits the three on the given matches and writes three JSON files in the params layout (readable by acup.danger.load_model).
lomo fits one set per match on the other 19 matches and uses it when running that match, so the parameters never come from the match being evaluated.

Input  passes.jsonl (acup.data), <data dir>/matches/<id>/<id>_dynamic_events.csv
Output  calibration_metrics.json, threat_surface.json, choice_model.json under <out dir>/full/ and <out dir>/lomo/<match>/,
        <out dir>/scores_target.f32 and scores_meta.json, <out dir>/fit_info.json

Usage
  python -u -m acup.fit --passes results/passes.jsonl --out results/fit --workers 4
  python -u -m acup.fit --passes results/passes.jsonl --out results/fit --metrics-only   (lomo_metrics.json again from the stored grid)
  (set ACUP_DATA to use another data directory)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .danger import MAXP, make_model, options
from .danger import lane_dist
from .data import data_root, load_passes, match_ids
from .data import final_third
from .pitch_control import at_target, make_params, offside_mask
from .scene import scene_from_record

EPS = 1e-3
SIG = [0.3, 0.45, 0.6, 0.8, 1.0, 1.3]
LAM = [1, 2, 3, 4.3, 6, 9]
VB = [10, 15, 20]
GRID = [dict(tti_sigma=s, lambda_att=l, average_ball_speed=v) for s in SIG for l in LAM for v in VB]
CELL, K_SHRINK = 5.0, 20.0
FEATURES = ["logit(p)", "V", "dist", "fwd"]


# ---------- threat surface ----------
def threat_surface(ids, root=None, outcome="lead_to_shot", cell=CELL, k=K_SHRINK):
    """Threat surface of the matches in ids, in the same format as params/threat_surface.json."""
    # outcome, cell and k are the event column, the cell size in metres and the shrinkage strength. The defaults give
    # params/; acup.danger_models uses other values. When 105 m is not a multiple of cell, the last cell in x is shorter.
    root = Path(root or data_root())
    ev = pd.concat([pd.read_csv(root / "matches" / str(m) / f"{m}_dynamic_events.csv", low_memory=False,
                                usecols=["event_type", "x_start", "y_start", outcome, "match_id"]) for m in ids])
    pp = ev[(ev.event_type == "player_possession") & ev.x_start.notna()].copy()
    pp["shot"] = pp[outcome].fillna(False).astype(bool).astype(float)
    XE = np.append(np.arange(-52.5, 52.5 - 1e-9, cell), 52.5)
    YE = np.arange(0, 34 + 1e-9, cell); YE = np.append(YE[YE < 34], 34.0)
    x = pp.x_start.clip(-52.49, 52.49).values; y = np.abs(pp.y_start.values).clip(0, 33.99)
    n, _, _ = np.histogram2d(x, y, bins=[XE, YE])
    s, _, _ = np.histogram2d(x, y, bins=[XE, YE], weights=pp.shot.values)
    pad = np.pad(np.nan_to_num(s), 1, mode="edge"), np.pad(n, 1, mode="edge")
    nb_s = sum(pad[0][1 + i:pad[0].shape[0] - 1 + i, 1 + j:pad[0].shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))
    nb_n = sum(pad[1][1 + i:pad[1].shape[0] - 1 + i, 1 + j:pad[1].shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))
    prior = np.where(nb_n > 0, nb_s / np.maximum(nb_n, 1), pp.shot.mean())
    V = (s + k * prior) / (n + k)
    return dict(cell=cell, x_edges=XE.tolist(), y_edges_abs=YE.tolist(), V=np.round(V, 5).tolist(), n=n.astype(int).tolist(),
                note="V[i][j] is the cell x_edges[i..i+1] by |y| in y_edges_abs[j..j+1], attack from left to right")


# ---------- possession probability grid ----------
@njit(cache=True)
def _score_target(att, on, def_, def_gk, bx, by, tidx, prm):
    tA = np.empty(MAXP); tD = np.empty(MAXP); sA = np.empty(MAXP); sD = np.empty(MAXP)
    lA = np.empty(MAXP); lD = np.empty(MAXP); pA = np.empty(MAXP); pD = np.empty(MAXP)
    return at_target(att[tidx, 0], att[tidx, 1], att, on, def_, def_gk, bx, by, prm, tA, tD, sA, sD, lA, lD, pA, pD)


_SC = None


def _prep(passes_path):
    """Attack and defence arrays of each pass, the not-offside flag, and the target index. If the target is offside, tidx is -1 (both scores are 0)."""
    out = []
    for r in load_passes(passes_path):
        sc = scene_from_record(r)
        off = np.empty(sc.att.shape[0], dtype=np.bool_)
        offside_mask(sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, off)
        t = int(np.where(sc.att_ids == r["target"])[0][0])
        out.append((sc.att, ~off, sc.def_, sc.def_gk, sc.bx, sc.by, -1 if off[t] else t))
    return out


def _init_scores(passes_path):
    global _SC
    _SC = _prep(passes_path)


def _score_row(g):
    prm = make_params(**GRID[g])
    row = np.zeros(len(_SC), dtype=np.float32)
    for i, (att, on, de, gk, bx, by, t) in enumerate(_SC):
        if t >= 0:
            row[i] = _score_target(att, on, de, gk, bx, by, t, prm)
    return g, row


def score_grid(passes_path, workers=1):
    """float32 array of shape (grid sets, passes), laid out as scores_target.f32 of the JavaScript version of the analysis."""
    _init_scores(passes_path)
    _score_row(0)                                   # compile in the main process first
    S = np.zeros((len(GRID), len(_SC)), dtype=np.float32)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_scores, initargs=(str(passes_path),)) as ex:
        for k, (g, row) in enumerate(ex.map(_score_row, range(len(GRID))), 1):
            S[g] = row
            el = time.time() - t0
            if k % 9 == 0 or k == len(GRID):
                print(f"  control grid {k}/{len(GRID)}  {el:.0f} s, about {el / k * (len(GRID) - k):.0f} s left", flush=True)
    n_off = sum(1 for s in _SC if s[6] < 0)
    return S, n_off


# ---------- pass success calibration ----------
def _clip(p):
    return np.clip(p, EPS, 1 - EPS)


def _logloss(y, p):
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def calibrate(S, y, dist, idx, g=None):
    """Choose the grid parameters on the passes in idx and fit the two scalings. Returns a dict like final_params.target and the chosen grid index."""
    # with g given, the grid set is fixed instead of chosen by log loss (acup.danger_models, success_shaw)
    if g is None:
        g = int(np.argmin([_logloss(y[idx], S[g, idx]) for g in range(S.shape[0])]))
    pl = LogisticRegression(max_iter=1000).fit(_logit(S[g, idx])[:, None], y[idx])
    Z = np.c_[_logit(S[g, idx]), dist[idx], dist[idx] ** 2]
    pdz = LogisticRegression(max_iter=2000).fit(Z, y[idx])
    return dict(**GRID[g], platt_a=float(pl.coef_[0, 0]), platt_b=float(pl.intercept_[0]),
                dist_coef=[float(c) for c in pdz.coef_[0]], dist_intercept=float(pdz.intercept_[0])), g


# ---------- lane term of the pass success ----------
_LANE = None       # lane distance of every pass in recs order; when set, fit_params fits the success model with the lane term


def lane_features(recs):
    """Lane distance of each pass (acup.danger.lane_dist, from the ball to the target player at the release frame, defenders and
    goalkeeper included, last 2 m left out, capped at 4 m)."""
    out = np.empty(len(recs))
    for i, r in enumerate(recs):
        sc = scene_from_record(r)
        t = int(np.where(sc.att_ids == r["target"])[0][0])
        out[i] = lane_dist(sc.bx, sc.by, sc.att[t, 0], sc.att[t, 1], sc.def_)
    return out


LANE_MODE = 'mid'    # the lower leave-one-match-out log loss on all passes and on final-third passes; 'trim' leaves out the last 2 m before the receiver (acup.danger.lane_dist); 'mid' leaves out 2 m at each end (lane_dist_mid)


def lane_mid_features(recs):
    """Like lane_features with acup.danger.lane_dist_mid, the first 2 m from the ball left out as well (a pass under 4 m gets the cap)."""
    from .danger import lane_dist_mid
    out = np.empty(len(recs))
    for i, r in enumerate(recs):
        sc = scene_from_record(r)
        t = int(np.where(sc.att_ids == r["target"])[0][0])
        out[i] = lane_dist_mid(sc.bx, sc.by, sc.att[t, 0], sc.att[t, 1], sc.def_)
    return out


def as_mid(cal):
    """Parameters fitted by calibrate_lane on lane_mid_features, rewritten so the engine reads the coefficient as lane_mid_coef (cf[9])."""
    return dict(cal, lane_coef=0.0, lane_mid_coef=cal["lane_coef"], lane_trim_ball=2.0, grid_rule="joint log loss with the lane term, 2 m left out at each end")


def press_features(recs, cap=4.0):
    """Distance from the nearest defender (goalkeeper included) to the ball at release, capped at cap (the variant success_lane_mid_press)."""
    out = np.empty(len(recs))
    for i, r in enumerate(recs):
        sc = scene_from_record(r)
        out[i] = min(cap, float(np.min(np.hypot(sc.def_[:, 0] - sc.bx, sc.def_[:, 1] - sc.by))))
    return out


def calibrate_lane_press(S, y, dist, lane, press, idx, g=None, cap=4.0):
    """Like calibrate_lane on the both-ends lane, with the pressing distance as a fifth term, fitted jointly and the grid set chosen by
    the joint log loss. Returns parameters in the engine's layout (lane_mid_coef, press_coef, press_cap)."""
    Zg = lambda k: np.c_[_logit(S[k, idx]), dist[idx], dist[idx] ** 2, lane[idx], press[idx]]
    fits, best = {}, None
    for k in (range(S.shape[0]) if g is None else [g]):
        m = LogisticRegression(max_iter=3000).fit(Zg(k), y[idx]); fits[k] = m
        ll = _logloss(y[idx], m.predict_proba(Zg(k))[:, 1])
        if best is None or ll < best[0]:
            best = (ll, k)
    g = best[1]; m = fits[g]
    return dict(**GRID[g], dist_coef=[float(c) for c in m.coef_[0][:3]], dist_intercept=float(m.intercept_[0]), lane_coef=0.0,
                lane_mid_coef=float(m.coef_[0][3]), press_coef=float(m.coef_[0][4]), press_cap=float(cap), lane_trim=2.0, lane_cap=4.0, lane_trim_ball=2.0,
                grid_rule='joint log loss with the both-ends lane and the pressing distance'), g


def lomo_press(recs, S, ids, lane, press):
    """Pooled leave-one-match-out log loss and AUC of calibrate_lane_press, on all and on attacking-third passes."""
    from sklearn.metrics import roc_auc_score
    y = np.array([r['y'] for r in recs], dtype=float); dist = np.array([r['dist'] for r in recs], dtype=float)
    mt = np.array([r['match'] for r in recs]); ft = {(r['match'], r['event_id']) for r in final_third(recs)}
    is_ft = np.array([(r['match'], r['event_id']) in ft for r in recs]); p = np.zeros(len(recs))
    for m in ids:
        tr = np.where(mt != m)[0]; te = np.where(mt == m)[0]
        c, g = calibrate_lane_press(S, y, dist, lane, press, tr)
        lp = c['dist_coef'][0] * _logit(S[g, te]) + c['dist_coef'][1] * dist[te] + c['dist_coef'][2] * dist[te] ** 2 + c['dist_intercept'] + c['lane_mid_coef'] * lane[te] + c['press_coef'] * press[te]
        p[te] = 1 / (1 + np.exp(-lp))
    return {sub: dict(n=int(msk.sum()), logloss=_logloss(y[msk], p[msk]), auc=float(roc_auc_score(y[msk], p[msk])))
            for sub, msk in (('all', np.ones(len(recs), bool)), ('attacking_third', is_ft))}


def calibrate_lane(S, y, dist, lane, idx, g=None):
    """Like calibrate, with the lane distance as a fourth term fitted jointly with the logit of pitch control and the two distance
    terms. The grid set is chosen by the log loss of this joint model (not of the raw pitch control), so the control parameters are
    chosen together with the lane term. platt_a and platt_b are kept for the record (logit-only fit on the chosen set)."""
    Zg = lambda k: np.c_[_logit(S[k, idx]), dist[idx], dist[idx] ** 2, lane[idx]]
    fits = {}
    if g is None:
        best = None
        for k in range(S.shape[0]):
            m = LogisticRegression(max_iter=2000).fit(Zg(k), y[idx])
            ll = _logloss(y[idx], m.predict_proba(Zg(k))[:, 1])
            fits[k] = m
            if best is None or ll < best[0]:
                best = (ll, k)
        g = best[1]
    m = fits.get(g) or LogisticRegression(max_iter=2000).fit(Zg(g), y[idx])
    pl = LogisticRegression(max_iter=1000).fit(_logit(S[g, idx])[:, None], y[idx])
    return dict(**GRID[g], platt_a=float(pl.coef_[0, 0]), platt_b=float(pl.intercept_[0]),
                dist_coef=[float(c) for c in m.coef_[0][:3]], dist_intercept=float(m.intercept_[0]),
                lane_coef=float(m.coef_[0][3]), lane_trim=2.0, lane_cap=4.0, grid_rule="joint log loss with the lane term"), g


def success_predict(cal, S_row, dist, lane=None):
    """Success probability of passes from final_params.target-style parameters, in numpy (for the out-of-sample metrics)."""
    lp = cal["dist_coef"][0] * _logit(S_row) + cal["dist_coef"][1] * dist + cal["dist_coef"][2] * dist ** 2 + cal["dist_intercept"]
    if lane is not None and cal.get("lane_coef"):
        lp = lp + cal["lane_coef"] * lane
    if lane is not None and cal.get("lane_mid_coef"):   # lane is then the lane_mid_features distance
        lp = lp + cal["lane_mid_coef"] * lane
    return 1 / (1 + np.exp(-lp))


def lomo_metrics(recs, S, ids, lane):
    """Pooled leave-one-match-out log loss and AUC of the success model, with and without the lane term, and of a baseline without
    pitch control (logistic regression on pass distance, its forward part and distance squared), on all passes and on
    attacking-third passes. Each match is predicted by parameters fitted on the other 19."""
    from sklearn.metrics import roc_auc_score
    y = np.array([r["y"] for r in recs], dtype=float)
    dist = np.array([r["dist"] for r in recs], dtype=float)
    mt = np.array([r["match"] for r in recs])
    ft = {(r["match"], r["event_id"]) for r in final_third(recs)}
    is_ft = np.array([(r["match"], r["event_id"]) in ft for r in recs])
    fwd = np.array([r["fwd"] for r in recs], dtype=float)
    Xd = np.c_[dist, fwd, dist ** 2]   # the distance-only baseline, no pitch control at all
    pred = {"lane": np.zeros(len(recs)), "nolane": np.zeros(len(recs)), "distance": np.zeros(len(recs))}
    for m in ids:
        tr = np.where(mt != m)[0]; te = np.where(mt == m)[0]
        c1, g1 = calibrate_lane(S, y, dist, lane, tr)
        c0, g0 = calibrate(S, y, dist, tr)
        pred["lane"][te] = success_predict(c1, S[g1, te], dist[te], lane[te])
        pred["nolane"][te] = success_predict(c0, S[g0, te], dist[te])
        pred["distance"][te] = LogisticRegression(max_iter=1000).fit(Xd[tr], y[tr]).predict_proba(Xd[te])[:, 1]
    out = {}
    for k, p in pred.items():
        out[k] = {sub: dict(n=int(msk.sum()), logloss=_logloss(y[msk], p[msk]), auc=float(roc_auc_score(y[msk], p[msk])))
                  for sub, msk in (("all", np.ones(len(recs), bool)), ("attacking_third", is_ft))}
    return out


# ---------- pass choice model ----------
def _fixed(x, digits):
    """JavaScript Number.prototype.toFixed converted back to a number, rounding on the exact binary value (the JavaScript version of the analysis rounds features this way)."""
    return float(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def option_features(recs, M):
    """Possible receivers of each pass as [id, logit success, threat, distance, forward component, chosen]. Passes whose actual target is judged offside are skipped."""
    o_idx = np.empty(MAXP, dtype=np.int64)
    o_lp = np.empty(MAXP); o_p = np.empty(MAXP); o_V = np.empty(MAXP); o_d = np.empty(MAXP); o_fwd = np.empty(MAXP)
    rows, n_skip = [], 0
    for r in recs:
        sc = scene_from_record(r)
        n = options(sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V,
                    o_idx, o_lp, o_p, o_V, o_d, o_fwd)
        ids = [int(sc.att_ids[o_idx[k]]) for k in range(n)]
        if r["target"] not in ids:
            n_skip += 1
            continue
        rows.append(dict(match=r["match"], event_id=r["event_id"],
                         opts=[[ids[k], _fixed(o_lp[k], 4), _fixed(o_V[k], 5), _fixed(o_d[k], 2), _fixed(o_fwd[k], 2),
                                int(ids[k] == r["target"])] for k in range(n)]))
    return rows, n_skip


def _nll(b, X, Y, idx):
    s = 0.0; g = np.zeros(4)
    for i in idx:
        u = X[i] @ b; u -= u.max(); e = np.exp(u); pi = e / e.sum()
        s -= np.log(pi[Y[i]] + 1e-300)
        g -= X[i][Y[i]] - pi @ X[i]
    return s / len(idx), g / len(idx)


def fit_choice(rows, cv=False):
    """Conditional logit coefficients. If cv is true, also run leave-one-match-out cross-validation and give the same diagnostics as params/choice_model.json."""
    X = [np.array([o[1:5] for o in r["opts"]], float) for r in rows]
    Y = [int(np.argmax([o[5] for o in r["opts"]])) for r in rows]
    Mt = np.array([r["match"] for r in rows])

    def fit(idx):
        return minimize(_nll, np.zeros(4), args=(X, Y, idx), jac=True, method="L-BFGS-B").x

    def top1(b, idx):
        return np.mean([np.argmax(X[i] @ b) == Y[i] for i in idx])

    def rule(idx, f):
        return np.mean([np.argmax(f(X[i])) == Y[i] for i in idx])

    allidx = np.arange(len(rows))
    res = dict(n_passes=len(rows), mean_options=float(np.mean([len(x) for x in X])))
    if cv:
        acc, ll = [], []
        for m in np.unique(Mt):
            tr = np.where(Mt != m)[0]; te = np.where(Mt == m)[0]
            b = fit(tr); acc.append((top1(b, te), len(te))); ll.append(_nll(b, X, Y, te)[0] * len(te))
        n = sum(a[1] for a in acc)
        res.update(cv_top1=sum(a[0] * a[1] for a in acc) / n, cv_nll=sum(ll) / n,
                   uniform_nll=float(np.mean([np.log(len(x)) for x in X])),
                   rule_max_p=rule(allidx, lambda x: x[:, 0]), rule_nearest=rule(allidx, lambda x: -x[:, 2]),
                   rule_max_pV=rule(allidx, lambda x: 1 / (1 + np.exp(-x[:, 0])) * x[:, 1]),
                   uniform_top1=float(np.mean([1 / len(x) for x in X])))
    res["coef"] = fit(allidx).tolist()
    res["features"] = FEATURES
    return res


# ---------- all three together ----------
def fit_params(recs, S, ids, out_dir, root=None, cv=False):
    """Fit the three on the passes and events of the matches in ids and write to out_dir. recs and S correspond column by column."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    keep = set(ids)
    idx = np.array([i for i, r in enumerate(recs) if r["match"] in keep])
    y = np.array([r["y"] for r in recs], dtype=float)
    dist = np.array([r["dist"] for r in recs], dtype=float)
    ts = threat_surface(sorted(keep), root)
    cal, g = calibrate(S.astype(float), y, dist, idx)
    if _LANE is not None:
        cal, g = calibrate_lane(S.astype(float), y, dist, _LANE, idx)   # the model with the lane term replaces the plain one
        if LANE_MODE == 'mid':
            cal = as_mid(cal)
    M = make_model(cal, ts)
    rows, n_skip = option_features([recs[i] for i in idx], M)
    ch = fit_choice(rows, cv=cv)
    (out_dir / "threat_surface.json").write_text(json.dumps(ts))
    (out_dir / "calibration_metrics.json").write_text(json.dumps(dict(
        final_params=dict(target=cal), grid_index=g, n_passes=int(len(idx)), matches=sorted(int(m) for m in keep),
        logloss_selected=_logloss(y[idx], S[g, idx].astype(float))), indent=1))
    (out_dir / "choice_model.json").write_text(json.dumps(dict(**ch, target_offside_skipped=n_skip), ensure_ascii=False, indent=1))
    return cal, ts, ch


def main(argv=None):
    ap = argparse.ArgumentParser(description="Refit the threat surface, pass success calibration and pass choice model, on all matches and leave-one-match-out")
    ap.add_argument("--passes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-lomo", action="store_true")
    ap.add_argument("--metrics-only", action="store_true", help="read the stored control grid and write lomo_metrics.json again, nothing else")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs = load_passes(a.passes)
    ids = [m for m in match_ids() if m in {r["match"] for r in recs}]   # the matches of the passes file (all 20, or those of MATCHES in reproduce.sh)
    sp = out / "scores_target.f32"
    if sp.exists():
        S = np.fromfile(sp, dtype=np.float32).reshape(len(GRID), len(recs))
        n_off = int(json.loads((out / "scores_meta.json").read_text())["target_offside"])
        print(f"read existing control grid {sp}", flush=True)
    else:
        print(f"{len(recs)} passes, {len(GRID)} control parameter sets, {a.workers} processes", flush=True)
        S, n_off = score_grid(a.passes, a.workers)
        S.tofile(sp)
        (out / "scores_meta.json").write_text(json.dumps(dict(n=len(recs), grid=GRID, target_offside=n_off,
                                                              event_ids=[f"{r['match']}:{r['event_id']}" for r in recs])))
    print(f"control grid done, {n_off} passes with offside target, {time.time() - t0:.0f} s", flush=True)
    global _LANE
    _LANE = lane_features(recs)
    if LANE_MODE == 'mid':
        _LANE = lane_mid_features(recs)
    print(f"lane distances done, {int((_LANE < 1).sum())} passes with a defender within 1 m of the lane, {time.time() - t0:.0f} s", flush=True)
    if a.metrics_only:
        assert sp.exists(), f"--metrics-only needs the stored control grid {sp}"
        old = json.loads((out / "lomo_metrics.json").read_text()) if (out / "lomo_metrics.json").exists() else {}
        lm = lomo_metrics(recs, S.astype(float), ids, _LANE)
        if LANE_MODE == 'mid':
            lm['lane_trim'] = lomo_metrics(recs, S.astype(float), ids, lane_features(recs))['lane']
        same = {k: lm[k] == old.get(k) for k in old}
        (out / "lomo_metrics.json").write_text(json.dumps(lm, indent=1))
        print(f"leave-one-match-out success model {json.dumps(lm)}; unchanged against the stored file {same}, {time.time() - t0:.0f} s", flush=True)
        return
    cal, _, ch = fit_params(recs, S, ids, out / "full", cv=True)
    print(f"full fit done {time.time() - t0:.0f} s; calibration {json.dumps(cal)}; choice model coefficients {ch['coef']}", flush=True)
    if not a.skip_lomo:
        for k, m in enumerate(ids, 1):
            fit_params(recs, S, [x for x in ids if x != m], out / "lomo" / str(m))
            el = time.time() - t0
            print(f"  leave-one-out {k}/{len(ids)} (held out {m})  elapsed {el:.0f} s", flush=True)
    lm = lomo_metrics(recs, S.astype(float), ids, _LANE)
    if LANE_MODE == 'mid':   # the lane trimmed at the receiver end only, for the comparison
        lm['lane_trim'] = lomo_metrics(recs, S.astype(float), ids, lane_features(recs))['lane']
    (out / "lomo_metrics.json").write_text(json.dumps(lm, indent=1))
    print(f"leave-one-match-out success model {json.dumps(lm)}", flush=True)
    (out / "fit_info.json").write_text(json.dumps(dict(passes=str(a.passes), n_passes=len(recs), matches=ids, grid=len(GRID),
                                                        target_offside=n_off, lomo=not a.skip_lomo, workers=a.workers,
                                                        seconds=round(time.time() - t0, 1),
                                                        finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    print(f"done, written to {out}", flush=True)


if __name__ == "__main__":
    main()
