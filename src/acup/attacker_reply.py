"""
attacker_reply.py, do real attackers adjust in the direction of the model's best reply in the second before release
============================
The what-if rests on the attack adjusting to the defence. This check looks only at running, not at shots. For every
detected candidate receiver of every pass it compares two displacements from his reach centre (where he would be one second
later at his earlier velocity). The real one is his position at release minus the centre; the model's is his best-reply spot
against the real defensive positions (the solver's reply of the default run, field recs.BR0) minus the centre. The control
shuffles the real displacements among the receivers of the same match (after aligning the attacking direction), so shared
tendencies such as accelerating towards goal stay in the control. Reported are the mean cosine between the two displacements,
the share whose real displacement ends closer to the model's spot than the centre is, and the projection on the model's
direction, each with an interval from resampling matches and the shuffle control; by terciles of the model reply's length;
and per match.

Input  results/engine/engine_passes.jsonl
Output results/engine/attacker_reply.json

Usage
  PYTHONPATH=src python -m acup.attacker_reply results
"""
import json
import sys
from pathlib import Path

import numpy as np

MIN_BR = 0.5          # the model's reply must be at least this long (m) to count as a direction
N_BOOT, N_SHUF = 2000, 500


def stats(da, db):
    """Cosine, whether the real displacement ends closer to the model spot than the centre, projection on the model direction (m)."""
    la, lb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
    ok = la > 1e-6
    cos = np.zeros(len(da))
    cos[ok] = (da[ok] * db[ok]).sum(1) / (la[ok] * lb[ok])
    closer = np.linalg.norm(da - db, axis=1) < lb
    return cos, closer.astype(float), (da * db).sum(1) / lb


def main(argv=None):
    R = Path((argv or sys.argv[1:] or ['results'])[0])
    rng = np.random.default_rng(20261128)
    rows = []
    for line in open(R / 'engine' / 'engine_passes.jsonl'):
        p = json.loads(line)
        for r in p['recs']:
            if r['det']:
                c, a, b = np.array(r['c']), np.array(r['act']), np.array(r['BR0'])
                rows.append((p['match'], p['sgn'], *(a - c), *(b - c)))
    X = np.array(rows, dtype=float)
    match, sgn = X[:, 0].astype(int), X[:, 1]
    d_act, d_br = X[:, 2:4] * sgn[:, None], X[:, 4:6] * sgn[:, None]
    len_br, len_act = np.linalg.norm(d_br, axis=1), np.linalg.norm(d_act, axis=1)
    keep = len_br >= MIN_BR

    def boot(v, m):
        ms = np.unique(m)
        sums = np.array([v[m == x].sum() for x in ms]); cnts = np.array([(m == x).sum() for x in ms])
        idx = rng.integers(0, len(ms), size=(N_BOOT, len(ms)))
        est = sums[idx].sum(1) / cnts[idx].sum(1)
        return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]

    def shuffle_null(da, db, m):
        out = np.zeros((N_SHUF, 3))
        for s in range(N_SHUF):
            perm = np.arange(len(da))
            for x in np.unique(m):
                ii = np.where(m == x)[0]
                perm[ii] = rng.permutation(ii)
            cos, closer, proj = stats(da[perm], db)
            out[s] = cos.mean(), closer.mean(), proj.mean()
        return out

    res = dict(n_all=int(len(X)), n_kept=int(keep.sum()), min_br_m=MIN_BR, median_real_m=float(np.median(len_act)),
               median_model_m=float(np.median(len_br)), reply_source='recs.BR0 of results/engine, the solver reply (0.5 m grid plus refinement)')
    A, B, M = d_act[keep], d_br[keep], match[keep]
    cos, closer, proj = stats(A, B)
    null = shuffle_null(A, B, M)
    for name, v, j in (('cos', cos, 0), ('closer', closer, 1), ('proj_m', proj, 2)):
        res[name] = float(v.mean()); res[name + '_ci'] = boot(v, M)
        res[name + '_null'] = float(null[:, j].mean())
        res[name + '_null_range'] = [float(np.percentile(null[:, j], 2.5)), float(np.percentile(null[:, j], 97.5))]
        res[name + '_null_share_at_or_above'] = float((null[:, j] >= v.mean()).mean())
    L = len_br[keep]
    q = np.quantile(L, [1 / 3, 2 / 3])
    res['by_reply_length_tercile'] = []
    for lo, hi, lab in ((0, q[0], 'short'), (q[0], q[1], 'middle'), (q[1], 99, 'long')):
        s = (L > lo) & (L <= hi)
        nl = shuffle_null(A[s], B[s], M[s])
        res['by_reply_length_tercile'].append(dict(tercile=lab, n=int(s.sum()), len_m=[float(L[s].min()), float(L[s].max())],
                                                   cos=float(cos[s].mean()), cos_ci=boot(cos[s], M[s]), cos_null=float(nl[:, 0].mean()),
                                                   proj_m=float(proj[s].mean()), proj_ci=boot(proj[s], M[s]), proj_null=float(nl[:, 2].mean())))
    res['by_match'] = {str(x): dict(n=int((M == x).sum()), cos=float(cos[M == x].mean())) for x in np.unique(M)}
    res['matches_cos_above_null'] = int(sum(v['cos'] > res['cos_null'] for v in res['by_match'].values()))
    res['n_matches'] = len(res['by_match'])
    (R / 'engine' / 'attacker_reply.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ('by_match', 'by_reply_length_tercile')}, indent=1))


if __name__ == '__main__':
    main()
