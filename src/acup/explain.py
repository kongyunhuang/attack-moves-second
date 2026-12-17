"""
explain.py, split the expected danger D of one formation over the receivers, and see how much one defender prevents
============================
D is the sum of the contributions of the receivers, where contribution = choice probability w times reception probability p times threat V. "Without him" removes this defender from the pitch (the offside line is recomputed too)
and repeats the calculation; the difference in each receiver's contribution is what that defender prevents. It is the same as explain and without in web/js/engine.js of the interactive page.

Input  scene arrays (acup.scene.Scene), model parameters (acup.danger.Model)
Output  explain returns dict(D, rows=[dict(id, w, p, V, d, c)])

Usage
  from acup.explain import explain, without
  e = explain(sc, M)
  e2 = explain(without(sc, 14736), M)
"""
import dataclasses

import numpy as np

from .danger import MAXP, options, utility
from .fpmath import js_exp


def explain(sc, M):
    o = [np.empty(MAXP, dtype=np.int64)] + [np.empty(MAXP) for _ in range(5)]
    n = options(sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V, *o)
    if n == 0:
        return dict(D=0.0, rows=[])
    u = [utility(M.cf, o[1][k], o[3][k], o[4][k], o[5][k]) for k in range(n)]
    m = max(u)
    z = s = 0.0
    for k in range(n):
        e = js_exp(u[k] - m)
        z += e
        s += e * o[2][k] * o[3][k]
    rows = []
    for k in range(n):
        w = js_exp(u[k] - m) / z
        rows.append(dict(id=int(sc.att_ids[o[0][k]]), w=float(w), p=float(o[2][k]), V=float(o[3][k]), d=float(o[4][k]), c=float(w * o[2][k] * o[3][k])))
    return dict(D=float(s / z), rows=rows)


def without(sc, pid):
    """The scene with the defender numbered pid removed."""
    k = int(np.where(sc.def_ids == pid)[0][0])
    keep = np.arange(sc.def_.shape[0]) != k
    return dataclasses.replace(sc, def_=sc.def_[keep], def_ids=sc.def_ids[keep], def_gk=sc.def_gk[keep], def_det=sc.def_det[keep])
