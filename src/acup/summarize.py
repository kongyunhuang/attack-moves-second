"""
summarize.py, summarise the per-pass results of the what-if engine into the main numbers, intervals by per-match bootstrap
============================
  g_static         danger removed by the static joint optimum while the attack stays still, D0 - D_S
  retained_share   share of it left after the attack replies to the same set-up, mean(BR0 - BR_S) / mean(D0 - D_S)
  robust_over_static  how many times more the robust joint optimum removes after the reply than the static optimum, mean(BR0 - BR_R) / mean(BR0 - BR_S)
  backfire_share   share of passes where the static optimum, after the attack reply, is worse than leaving the defenders in place, BR_S > BR0 + 1e-9
  def_cos_S, def_cos_R  cosine between the real displacement of a moved defender (only detected ones; centre to
                   actual position) and "centre to S" and "centre to R". Not counted if either vector is shorter than 0.3 m.
  far_closer_R     when S and R are more than 1.5 m apart, the share where the actual position is closer to R
Intervals are the 2.5th and 97.5th percentiles of 2000 per-match resamples, random seed 0. The statistics are
the same as in the JavaScript version of the analysis (tests/parity). With digits=5, values are first rounded to 5 decimals
and positions to 2 decimals, the precision that version wrote to file.
When the distance to R equals the distance to S (difference at most 1e-9) it counts 0.5 (see closer). tie_tol=0 goes back to a strict less-than.

Input  engine_passes.jsonl written by acup.engine
Output  dict, printed on the command line and written to summary.json

Usage
  python -m acup.summarize results/engine/engine_passes.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return np.nan if nu < 0.3 or nv < 0.3 else float(u @ v / (nu * nv))


TIE_TOL = 1e-9


def closer(dR, dS, tie_tol=TIE_TOL):
    """Closer to R than to S counts 1, farther counts 0. When the two distances differ by at most tie_tol they are equally close and count 0.5.
    With tie_tol 0 this is strict less-than (equal distance counts 0, as in the JavaScript version). The actual position sometimes lies exactly on the perpendicular bisector of S and R.
    The last digit of the two distances then depends on the numpy version, and without treating it as a tie two machines would differ by one player-instance."""
    if tie_tol > 0 and abs(dR - dS) <= tie_tol:
        return 0.5
    return float(dR < dS)


def summarize(rows, digits=None, n_boot=2000, seed=0, tie_tol=TIE_TOL):
    rv = (lambda x: round(x, digits)) if digits else (lambda x: x)
    rp = (lambda a: [round(v, 2) for v in a]) if digits else (lambda a: a)
    P = pd.DataFrame([{k: (rv(q[k]) if k in ('D0', 'BR0', 'D_S', 'BR_S', 'BR_R') else q[k])
                       for k in ('match', 'D0', 'BR0', 'D_S', 'BR_S', 'BR_R', 'n_def', 'n_att')} for q in rows])
    P['gS'], P['gSBR'], P['gR'] = P.D0 - P.D_S, P.BR0 - P.BR_S, P.BR0 - P.BR_R
    P['backfire'] = (P.BR_S > P.BR0 + 1e-9).astype(float)
    drs = []
    for q in rows:
        for d in q['defs']:
            if not d['det']:
                continue
            c, a, s, r = (np.array(rp(d[k])) for k in ('c', 'act', 'S', 'R'))
            drs.append(dict(match=q['match'], cosS=_cos(a - c, s - c), cosR=_cos(a - c, r - c), sr=float(np.linalg.norm(s - r)),
                            closerR=closer(float(np.linalg.norm(a - r)), float(np.linalg.norm(a - s)), tie_tol)))
    Dd = pd.DataFrame(drs)
    ms = sorted(P.match.unique())
    rng = np.random.default_rng(seed)

    def boot(df, f):
        v = []
        for _ in range(n_boot):
            pick = rng.choice(ms, len(ms))
            s = pd.concat([df[df.match == m] for m in pick])
            v.append(f(s))
        return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]

    far = Dd[Dd.sr > 1.5]
    # the same sampling order as the JavaScript version, so the intervals reproduce digit for digit under the same seed
    return dict(
        n_passes=int(len(P)), mean_def_moved=float(P.n_def.mean()), mean_att=float(P.n_att.mean()),
        D0=float(P.D0.mean()), BR0=float(P.BR0.mean()),
        g_static=float(P.gS.mean()), g_static_ci=boot(P, lambda s: s.gS.mean()),
        g_static_after_BR=float(P.gSBR.mean()), retained_share=float(P.gSBR.mean() / P.gS.mean()),
        retained_ci=boot(P, lambda s: s.gSBR.mean() / s.gS.mean()),
        g_robust=float(P.gR.mean()), robust_over_static=float(P.gR.mean() / P.gSBR.mean()),
        robust_over_static_ci=boot(P, lambda s: s.gR.mean() / s.gSBR.mean()),
        backfire_share=float(P.backfire.mean()), backfire_ci=boot(P, lambda s: s.backfire.mean()),
        def_cos_S=float(Dd.cosS.mean()), def_cos_S_ci=boot(Dd, lambda s: s.cosS.mean()),
        def_cos_R=float(Dd.cosR.mean()), def_cos_R_ci=boot(Dd, lambda s: s.cosR.mean()),
        def_cos_R_minus_S=float((Dd.cosR - Dd.cosS).mean()), def_cos_diff_ci=boot(Dd, lambda s: (s.cosR - s.cosS).mean()),
        n_far=int(len(far)), far_closer_R=float(far.closerR.mean()), far_closer_R_ci=boot(far, lambda s: s.closerR.mean()))


if __name__ == '__main__':
    p = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(p)]
    s = summarize(rows)
    (p.parent / 'summary.json').write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps(s, indent=1, ensure_ascii=False))
