"""
danger.py, the expected danger D the defence faces now, and for each candidate receiver the success probability, threat and probability of being chosen
============================
For each candidate receiver (a teammate other than the passer who is not offside), D takes "success probability
of the pass to him times the threat at his position" and weights it by the probability of being chosen from the
pass-choice model. The parameters of all three parts are in params/; acup.fit refits them from the data and gets the same values.
  success probability  logit of the Spearman pitch control probability at the reception point, plus a linear
                       and a quadratic term in distance (final_params.target of calibration_metrics.json), plus a lane term
                       lane_mid_coef * min(lane distance, 4 m) (cf[9]). The lane distance is the smallest distance
                       from any defender (goalkeeper included) to the line from the ball to the receiver, leaving out the first 2 m
                       from the ball (a defender pressing the passer is not on every lane) and the last 2 m before the receiver
                       (pitch control already covers the reception point); a pass shorter than 4 m gets the cap (lane_dist_mid).
                       Judging a pass by the defenders near its line follows the lane control of Cascioli et al. 2025 (Cover
                       Shadows); theirs is a physical rule, ours a distance term fitted to pass outcomes
  threat               a 5 m grid threat surface estimated from event data only, the share of possessions
                       starting there that end in a shot (threat_surface.json)
  chosen probability   conditional logit, utility b0 logit(success) + b1 threat + b2 distance + b3 forward component (choice_model.json)
The order of operations is identical, step by step, to web/js/engine.js of the page.

Input  scene arrays (see acup.scene), model parameters Model
Output  danger returns D; options writes each option into arrays and returns the count

Usage
  from acup.danger import load_model, danger
  M = load_model()
  D = danger(sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V, M.work)

Variants (acup.danger_models). success_lane_trim uses lane_coef (cf[8]) with lane_dist, which trims only the receiving end;
with both lane coefficients 0 the model is the one without a lane term (success_nolane). cf[10] and cf[11] (press_coef, press_cap)
add a pressing term for the Python-only variant success_lane_mid_press; without press_coef the model is bit for bit the same.
"""
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
from numba import njit

from .fpmath import js_exp, js_hypot, js_log
from .pitch_control import at_target, make_params, offside_mask

PARAMS = Path(__file__).resolve().parent / 'params'
MAXP = 32          # maximum number of players per side, length of the work arrays

Model = namedtuple('Model', 'prm cf xe ye V')


def load_model(params_dir=PARAMS):
    """Read the three parameter files and return arrays numba can use directly. cf is [ka, kd1, kd2, kc, b0, b1, b2, b3]."""
    cal = json.loads((Path(params_dir) / 'calibration_metrics.json').read_text())['final_params']['target']
    ts = json.loads((Path(params_dir) / 'threat_surface.json').read_text())
    ch = json.loads((Path(params_dir) / 'choice_model.json').read_text())
    return make_model(cal, ts, ch['coef'])


def make_model(cal, ts, coef=(0.0, 0.0, 0.0, 0.0)):
    """Assemble Model from the calibration parameters (final_params.target), the threat surface and the choice-model coefficients. Before the choice model is fitted, coef is 0."""
    prm = make_params(tti_sigma=cal['tti_sigma'], lambda_att=cal['lambda_att'], average_ball_speed=cal['average_ball_speed'])
    cf = np.array(list(cal['dist_coef']) + [cal['dist_intercept']] + list(coef), dtype=np.float64)
    cf = np.append(cf, float(cal.get('lane_coef', 0.0)))   # cf[8], the lane coefficient (0 for parameter files without it)
    cf = np.append(cf, float(cal.get('lane_mid_coef', 0.0)))   # cf[9], coefficient of the lane distance without 2 m at each end (variant success_lane_mid of acup.danger_models, 0 otherwise)
    cf = np.append(cf, [float(cal.get('press_coef', 0.0)), float(cal.get('press_cap', 4.0))])   # cf[10], cf[11], pressing term of the variant success_lane_mid_press (Python only, 0 otherwise)
    return Model(prm, cf, np.array(ts['x_edges'], dtype=np.float64), np.array(ts['y_edges_abs'], dtype=np.float64),
                 np.array(ts['V'], dtype=np.float64))


@njit(cache=True)
def threat(x, y, xe, ye, V):
    """Threat surface lookup, x and y already converted so that the attack goes left to right."""
    ay = min(abs(y), 33.99)
    xx = min(max(x, -52.49), 52.49)
    i = 0
    while i < xe.shape[0] - 2 and xx >= xe[i + 1]:
        i += 1
    j = 0
    while j < ye.shape[0] - 2 and ay >= ye[j + 1]:
        j += 1
    return V[i, j]


@njit(cache=True)
def logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return js_log(p / (1 - p))


LANE_TRIM = 2.0    # metres of the pass line left out before the receiver
LANE_CAP = 4.0     # lane distances beyond this count as an open lane


@njit(cache=True)
def lane_dist(bx, by, tx, ty, def_):
    """Smallest distance from a defender (all rows of def_, goalkeeper included) to the pass line from (bx, by) to (tx, ty)
    without its last LANE_TRIM metres, capped at LANE_CAP. Same operations, in the same order, as laneDist in web/js/engine.js."""
    L = js_hypot(tx - bx, ty - by)
    Lt = L - LANE_TRIM
    if not (Lt > 0):
        return LANE_CAP
    ux = (tx - bx) / L
    uy = (ty - by) / L
    best = LANE_CAP
    for j in range(def_.shape[0]):
        px = def_[j, 0]
        py = def_[j, 1]
        s = (px - bx) * ux + (py - by) * uy
        c = min(max(s, 0.0), Lt)
        d = js_hypot(px - (bx + ux * c), py - (by + uy * c))
        if d < best:
            best = d
    return best


@njit(cache=True)
def lane_dist_mid(bx, by, tx, ty, def_):
    """Like lane_dist, but the first LANE_TRIM metres from the ball are left out too, so a defender pressing the passer does not
    count as on every lane. A pass shorter than 2 * LANE_TRIM gets the cap. The default lane term (cf[9], lane_mid_coef)."""
    L = js_hypot(tx - bx, ty - by)
    Lt = L - LANE_TRIM
    if not (Lt > LANE_TRIM):
        return LANE_CAP
    ux = (tx - bx) / L
    uy = (ty - by) / L
    best = LANE_CAP
    for j in range(def_.shape[0]):
        px = def_[j, 0]
        py = def_[j, 1]
        s = (px - bx) * ux + (py - by) * uy
        c = min(max(s, LANE_TRIM), Lt)
        d = js_hypot(px - (bx + ux * c), py - (by + uy * c))
        if d < best:
            best = d
    return best


@njit(cache=True)
def options(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, o_idx, o_lp, o_p, o_V, o_d, o_fwd):
    """List the candidate receivers and write them into the o_* arrays (index, logit success, success, threat, distance, forward component). Returns the count.
    passer is the index of the passer in att, -1 if none."""
    na = att.shape[0]
    off = np.empty(na, dtype=np.bool_)
    offside_mask(att, def_, def_gk, bx, by, off)
    on = np.empty(na, dtype=np.bool_)
    for k in range(na):
        on[k] = not off[k]
    tA = np.empty(MAXP); tD = np.empty(MAXP); sA = np.empty(MAXP); sD = np.empty(MAXP)
    lA = np.empty(MAXP); lD = np.empty(MAXP); pA = np.empty(MAXP); pD = np.empty(MAXP)
    ka, kd1, kd2, kc = cf[0], cf[1], cf[2], cf[3]
    kl = cf[8] if cf.shape[0] > 8 else 0.0
    km = cf[9] if cf.shape[0] > 9 else 0.0
    kp = cf[10] if cf.shape[0] > 10 else 0.0
    pr = 0.0
    if kp != 0.0:   # distance from the nearest defender (goalkeeper included) to the ball, capped; the same for every option of the pass
        pr = cf[11]
        for j in range(def_.shape[0]):
            dj = js_hypot(def_[j, 0] - bx, def_[j, 1] - by)
            if dj < pr:
                pr = dj
    n = 0
    for k in range(na):
        if k == passer or off[k]:
            continue
        x = att[k, 0]
        y = att[k, 1]
        d = js_hypot(x - bx, y - by)
        pc = at_target(x, y, att, on, def_, def_gk, bx, by, prm, tA, tD, sA, sD, lA, lD, pA, pD)
        lp = ka * logit(pc) + kd1 * d + kd2 * d * d + kc
        if kl != 0.0:
            lp = lp + kl * lane_dist(bx, by, x, y, def_)
        if km != 0.0:
            lp = lp + km * lane_dist_mid(bx, by, x, y, def_)
        if kp != 0.0:
            lp = lp + kp * pr
        o_idx[n] = k
        o_lp[n] = lp
        o_p[n] = 1 / (1 + js_exp(-lp))
        o_V[n] = threat(sgn * x, sgn * y, xe, ye, V)
        o_d[n] = d
        o_fwd[n] = sgn * (x - bx)
        n += 1
    return n


@njit(cache=True)
def utility(cf, lp, V, d, fwd):
    return cf[4] * lp + cf[5] * V + cf[6] * d + cf[7] * fwd


@njit(cache=True)
def danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V):
    """Expected danger D. It is 0 when there is no candidate receiver."""
    o_idx = np.empty(MAXP, dtype=np.int64)
    o_lp = np.empty(MAXP); o_p = np.empty(MAXP); o_V = np.empty(MAXP); o_d = np.empty(MAXP); o_fwd = np.empty(MAXP)
    n = options(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, o_idx, o_lp, o_p, o_V, o_d, o_fwd)
    if n == 0:
        return 0.0
    u = np.empty(n)
    m = -np.inf
    for k in range(n):
        u[k] = utility(cf, o_lp[k], o_V[k], o_d[k], o_fwd[k])
        if u[k] > m:
            m = u[k]
    z = 0.0
    s = 0.0
    for k in range(n):
        e = js_exp(u[k] - m)
        z += e
        s += e * o_p[k] * o_V[k]
    return s / z


@njit(cache=True)
def top_receivers(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, k_top):
    """Indices in att of the k_top receivers with the highest chosen probability, by utility from high to low (original order is kept for equal utility)."""
    o_idx = np.empty(MAXP, dtype=np.int64)
    o_lp = np.empty(MAXP); o_p = np.empty(MAXP); o_V = np.empty(MAXP); o_d = np.empty(MAXP); o_fwd = np.empty(MAXP)
    n = options(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, o_idx, o_lp, o_p, o_V, o_d, o_fwd)
    u = np.empty(n)
    for k in range(n):
        u[k] = utility(cf, o_lp[k], o_V[k], o_d[k], o_fwd[k])
    order = np.argsort(-u, kind='mergesort')
    m = min(k_top, n)
    out = np.empty(m, dtype=np.int64)
    for k in range(m):
        out[k] = o_idx[order[k]]
    return out
