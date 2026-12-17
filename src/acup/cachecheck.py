"""
cachecheck.py, stop a run whose compiled code is stale: the danger computed inside acup.reply must equal acup.danger.danger
============================
numba caches compiled functions next to the source and checks only the caller's own file. When a model file that other
files call into changes (danger.py, pitch_control.py), reply.best_response and reply.descend can keep the old compiled danger
while a direct call of danger() uses the new one, which would mix two success models in one engine run.
check_compiled computes the danger of one pass with nobody moving, once directly and once through each reply path (a grid with
the single offset 0, so the search changes nothing), and raises SystemExit when they differ.

Input  a model (acup.danger.load_model) and one pass record
Output nothing when the paths agree; SystemExit with what to do when they do not

Usage
  from acup.cachecheck import check_compiled
  check_compiled(M, r)            # called at the start of acup.engine.run and acup.challenge
  Fix  delete src/acup/__pycache__/*.nbi and *.nbc, or set NUMBA_CACHE_DIR to an empty directory, then rerun
"""
import numpy as np

from .danger import danger
from .reply import best_response, descend
from .scene import scene_from_record


def check_compiled(M, r):
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    d0 = danger(att, de, *args)
    rec = np.array([k for k in range(att.shape[0]) if k != sc.passer][:1], dtype=np.int64)
    dfn = np.array([k for k in range(de.shape[0]) if not sc.def_gk[k]][:1], dtype=np.int64)
    if not len(rec) or not len(dfn):
        return
    g0 = np.zeros(1)
    out = np.empty((1, 2))
    v_br = best_response(att, de, *args, rec, att[rec, 0].copy(), att[rec, 1].copy(), g0, g0, 1, out)
    keep = de[dfn, :2].copy()
    v_ds = descend(att, de, *args, dfn, de[dfn, 0].copy(), de[dfn, 1].copy(), g0, g0, 1, False, rec, att[rec, 0].copy(), att[rec, 1].copy(), g0, g0, 1, out)
    de[dfn, :2] = keep
    if not (v_br == d0 and v_ds == d0):
        raise SystemExit(f'compiled code is stale: danger() gives {d0!r}, reply.best_response {v_br!r}, reply.descend {v_ds!r} for the same '
                         f'position. Delete src/acup/__pycache__/*.nbi and *.nbc, or set NUMBA_CACHE_DIR to an empty directory, and rerun.')
