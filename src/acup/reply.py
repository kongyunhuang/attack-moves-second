"""
reply.py, attack best reply, and the defence static optimum and robust optimum
============================
All three pick grid points inside the reachable circle of each player (acup.reach) and take turns player by
player in coordinate descent or ascent. A player moves only if the result gets strictly better (by more than 1e-12).
  best_response  attack best reply. Given the defensive positions, the receivers with the highest chosen
                 probability each in turn pick the point that maximises the expected danger D, for rounds rounds.
  descend        joint optimum of the defence. The defenders each in turn pick the point that minimises the
                 objective, for rounds rounds. When the objective is D this is the static optimum (the attack
                 does not move). When it is D after best_response this is the robust optimum (the defence
                 positions first, the attack sees it and then moves, i.e. a Stackelberg leader).
With one defender, one round and a 1 m grid, descend is the staticOpt and robustOpt of reply.js on the web page.
The order of operations is identical, step by step, to the JavaScript reference implementation (tests/parity/js_reference.js).

Input  scene arrays, model parameters (acup.danger.Model), indices of the players to move, their centres and grid offsets
Output  the objective value; the moved positions are written to pos_out

Usage
  from acup.reply import best_response, descend
"""
import numpy as np
from numba import njit

from .danger import danger

EPS = 1e-12


@njit(cache=True)
def best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V,
                  rec, rcx, rcy, gdx, gdy, rounds, pos_out):
    """D after the attack best reply. rec holds the indices of the receivers in att (in moving order), pos_out (len(rec), 2) receives the positions after the reply.
    att is restored as it was."""
    nr = rec.shape[0]
    saved = np.empty((nr, 2))
    for q in range(nr):
        saved[q, 0] = att[rec[q], 0]
        saved[q, 1] = att[rec[q], 1]
    v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for _ in range(rounds):
        for q in range(nr):
            k = rec[q]
            px = att[k, 0]
            py = att[k, 1]
            for g in range(gdx.shape[0]):
                att[k, 0] = rcx[q] + gdx[g]
                att[k, 1] = rcy[q] + gdy[g]
                val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val > v + EPS:
                    v = val
                    px = att[k, 0]
                    py = att[k, 1]
            att[k, 0] = px
            att[k, 1] = py
    for q in range(nr):
        pos_out[q, 0] = att[rec[q], 0]
        pos_out[q, 1] = att[rec[q], 1]
        att[rec[q], 0] = saved[q, 0]
        att[rec[q], 1] = saved[q, 1]
    return v


@njit(cache=True)
def descend(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V,
            dfn, dcx, dcy, dgx, dgy, rounds, robust,
            rec, rcx, rcy, agx, agy, arounds, pos_out):
    """Joint optimum of the defence. dfn holds the indices in def_ of the defenders to move (in moving order). When robust is false the objective is D (static optimum),
    when true it is D after the attack best reply (robust optimum). Returns the objective value and writes the positions to pos_out (len(dfn), 2).
    def_ is not restored (it stays at the optimal positions), the caller restores it."""
    nd = dfn.shape[0]
    tmp = np.empty((rec.shape[0], 2))
    if robust:
        v = best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, tmp)
    else:
        v = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
    for _ in range(rounds):
        for q in range(nd):
            k = dfn[q]
            px = def_[k, 0]
            py = def_[k, 1]
            for g in range(dgx.shape[0]):
                def_[k, 0] = dcx[q] + dgx[g]
                def_[k, 1] = dcy[q] + dgy[g]
                if robust:
                    val = best_response(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V, rec, rcx, rcy, agx, agy, arounds, tmp)
                else:
                    val = danger(att, def_, def_gk, bx, by, passer, sgn, prm, cf, xe, ye, V)
                if val < v - EPS:
                    v = val
                    px = def_[k, 0]
                    py = def_[k, 1]
            def_[k, 0] = px
            def_[k, 1] = py
    for q in range(nd):
        pos_out[q, 0] = def_[dfn[q], 0]
        pos_out[q, 1] = def_[dfn[q], 1]
    return v
