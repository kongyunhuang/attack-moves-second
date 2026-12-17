"""
pitch_control.py, Spearman (2018) pitch control model, the probability that the attack gets the ball first when it is passed to a point
============================
The algorithm is from W. Spearman, "Beyond Expected Goals", MIT Sloan SSAC 2018, written in the same way as
Laurie Shaw's Metrica_PitchControl.py (Friends-of-Tracking-Data-FoTD/LaurieOnTracking). For each player it
takes the time to run in a straight line to the target point (reaction time plus top speed), the logistic
uncertainty of the arrival time and the control rate lambda, and integrates equation 3 numerically.
Offside follows Shaw's check_offsides. It takes the most advanced of the second-last defender, the ball and
the halfway line, with a tolerance of 0.2 m (OFFSIDE_TOL; the environment variable ACUP_OFFSIDE_TOL changes it for a sensitivity run,
acup.offside_tol, which needs its own NUMBA_CACHE_DIR because numba freezes the value into the compiled code; the web page keeps 0.2 m).
The order of operations is identical, step by step, to atTarget and the offside check in web/js/engine.js. exp and hypot come
from acup.fpmath, so results are bit-identical.

Input  two arrays of players (attack, defence), each row x, y, vx, vy (metres, metres per second), the goalkeeper flags of the defence, the ball position
Output  at_target returns the attack control probability; offside_mask returns whether each attacker is offside

Usage
  from acup.pitch_control import make_params, at_target, offside_mask
  prm = make_params(tti_sigma=0.3, lambda_att=3.0, average_ball_speed=10.0)
"""
import math
import os

import numpy as np
from numba import njit

from .fpmath import js_exp, js_hypot, js_log

OFFSIDE_TOL = float(os.environ.get('ACUP_OFFSIDE_TOL', '0.2'))   # metres beyond the line before an attacker counts as offside

# positions of the parameters in the array returned by make_params
REACTION, VMAX, BALL_SPEED, K_SIG, LAM_ATT, LAM_DEF, LAM_GK, TTC_ATT, TTC_DEF, INT_DT, NSTEP, TOL = range(12)


def make_params(max_player_speed=5.0, reaction_time=0.7, tti_sigma=0.45, kappa_def=1.0, lambda_att=4.3,
                average_ball_speed=15.0, int_dt=0.04, max_int_time=10.0, model_converge_tol=0.01):
    """Shaw's default_model_params, which can be overridden. Returns a float64 array for at_target."""
    lambda_def = lambda_att * kappa_def
    lambda_gk = lambda_def * 3.0
    veto = 3
    log10 = js_log(10.0)
    ttc_att = veto * log10 * (math.sqrt(3) * tti_sigma / math.pi + 1 / lambda_att)
    ttc_def = veto * log10 * (math.sqrt(3) * tti_sigma / math.pi + 1 / lambda_def)
    k_sig = math.pi / math.sqrt(3.0) / tti_sigma
    nstep = math.ceil((max_int_time + int_dt) / int_dt)   # same length as numpy.arange(btt - dt, btt + max_int_time, dt)
    return np.array([reaction_time, max_player_speed, average_ball_speed, k_sig, lambda_att, lambda_def, lambda_gk,
                     ttc_att, ttc_def, int_dt, nstep, model_converge_tol], dtype=np.float64)


@njit(cache=True)
def offside_mask(att, def_, def_gk, bx, by, out):
    """Whether each attacker is offside, written to out (boolean). With no goalkeeper nobody is offside."""
    na = att.shape[0]
    g = -1
    for j in range(def_.shape[0]):
        if def_gk[j]:
            g = j
            break
    if g < 0:
        for k in range(na):
            out[k] = False
        return
    gx = def_[g, 0]
    half = 1.0 if gx > 0 else (-1.0 if gx < 0 else gx)   # Math.sign
    xs = np.empty(def_.shape[0])
    for j in range(def_.shape[0]):
        xs[j] = half * def_[j, 0]
    xs = np.sort(xs)
    line = max(xs[xs.shape[0] - 2], half * bx, 0.0) + OFFSIDE_TOL
    for k in range(na):
        out[k] = att[k, 0] * half > line


@njit(cache=True)
def at_target(tx, ty, att, att_on, def_, def_gk, bx, by, prm, tA, tD, sA_, sD_, lA, lD, pA, pD):
    """Probability that the attack gets the ball first when it is passed to (tx, ty). att_on marks the attackers that take part (not offside).
    tA to pD are work arrays at least as long as the number of players, to avoid repeated allocation."""
    rt = prm[REACTION]
    vmax = prm[VMAX]
    btt = js_hypot(tx - bx, ty - by) / prm[BALL_SPEED]
    tauA = math.inf
    tauD = math.inf
    na = 0
    for j in range(att.shape[0]):
        if not att_on[j]:
            continue
        rx = att[j, 0] + att[j, 2] * rt
        ry = att[j, 1] + att[j, 3] * rt
        t = rt + js_hypot(tx - rx, ty - ry) / vmax
        tA[na] = t
        na += 1
        if t < tauA:
            tauA = t
    nd = 0
    for j in range(def_.shape[0]):
        rx = def_[j, 0] + def_[j, 2] * rt
        ry = def_[j, 1] + def_[j, 3] * rt
        t = rt + js_hypot(tx - rx, ty - ry) / vmax
        tD[nd] = t
        nd += 1
        if t < tauD:
            tauD = t
    ttc_att = prm[TTC_ATT]
    ttc_def = prm[TTC_DEF]
    if tauA - max(btt, tauD) >= ttc_def:
        return 0.0
    if tauD - max(btt, tauA) >= ttc_att:
        return 1.0
    ka = 0
    for j in range(na):
        if tA[j] - tauA < ttc_att:
            sA_[ka] = tA[j]
            lA[ka] = prm[LAM_ATT]
            pA[ka] = 0.0
            ka += 1
    kd = 0
    for j in range(nd):
        if tD[j] - tauD < ttc_def:
            sD_[kd] = tD[j]
            lD[kd] = prm[LAM_GK] if def_gk[j] else prm[LAM_DEF]
            pD[kd] = 0.0
            kd += 1
    K = prm[K_SIG]
    dt = prm[INT_DT]
    nstep = prm[NSTEP]
    tol = prm[TOL]
    prevA = 0.0
    prevD = 0.0
    ptot = 0.0
    i = 1
    while 1 - ptot > tol and i < nstep:
        T = btt - dt + i * dt
        rem = 1 - prevA - prevD
        sA = 0.0
        sD = 0.0
        for k in range(ka):
            f = 1 / (1 + js_exp(-K * (T - sA_[k])))
            pA[k] += rem * f * lA[k] * dt
            sA += pA[k]
        for k in range(kd):
            f = 1 / (1 + js_exp(-K * (T - sD_[k])))
            pD[k] += rem * f * lD[k] * dt
            sD += pD[k]
        prevA = sA
        prevD = sD
        ptot = sA + sD
        i += 1
    return prevA
