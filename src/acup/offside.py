"""
offside.py, how much of the static plan's gain and of its backfires comes from putting a receiver offside
============================
The static plan S may lower danger by stepping the defensive line up until a receiver is offside, sometimes by a few
centimetres. Broadcast tracking is not accurate to the centimetre, so this checks how much the main numbers depend on
it. For every simulated pass the offside rule of the engine (acup.pitch_control.offside_mask, second-last defender,
ball or halfway line, plus 0.2 m) is applied in four situations. Actual positions with the attack standing still,
S with the attack standing still, S after the attackers' best response (positions stored by the engine), and R with
the attack standing still. A pass counts as "new offside under S" when at least one non-passer is onside at the actual
positions and offside under S. The main ratios are then recomputed without these passes and on them alone, with 95%
intervals from 2000 resamples by match (seed 0). The other way round is counted too: a pass where a non-passer is offside at the
actual positions and onside under S (or under the robust plan, lam 0.5, when results/robust/blend_plan has run), with the attack
standing still, so the plan brings back an option the rule had removed; with the share of the static plan's gain (attack still)
on those passes.

Input  <results>/passes.jsonl (acup.data), <results>/engine/engine_passes.jsonl (acup.engine), <results>/robust/blend_plan/per_pass_lam0.5.jsonl
       (the robust plan's spots, optional)
Output  <results>/engine/offside.json; prints the summary

Usage
  PYTHONPATH=src python -m acup.offside results
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import final_third, load_passes
from .pitch_control import offside_mask
from .scene import scene_from_record


def _mask(att, de, gk, bx, by):
    out = np.empty(att.shape[0], dtype=np.bool_)
    offside_mask(att, de, gk, bx, by, out)
    return out


def pass_rows(passes, eng, B=None):
    """One row per simulated pass with the offside counts and the danger values. B, the robust plan's spots by pass (optional)."""
    rows = []
    for e in eng:
        r = passes[(e['match'], e['event_id'])]
        sc = scene_from_record(r)
        att, de = sc.att.copy(), sc.def_.copy()
        did = {int(i): k for k, i in enumerate(sc.def_ids)}
        aid = {int(i): k for k, i in enumerate(sc.att_ids)}
        m0 = _mask(att, de, sc.def_gk, sc.bx, sc.by)
        deS, deR = de.copy(), de.copy()
        for d in e['defs']:
            deS[did[d['id']], :2] = d['S']
            deR[did[d['id']], :2] = d['R']
        mS = _mask(att, deS, sc.def_gk, sc.bx, sc.by)
        mR = _mask(att, deR, sc.def_gk, sc.bx, sc.by)
        attS = att.copy()
        for q in e['recs']:
            attS[aid[q['id']], :2] = q['BR_S']
        mSr = _mask(attS, deS, sc.def_gk, sc.bx, sc.by)
        notp = np.arange(att.shape[0]) != sc.passer
        new = (~m0) & mS & notp
        b = B.get((e['match'], e['event_id'])) if B else None
        if b is not None:
            deB = de.copy()
            for d, xy in zip(e['defs'], b['spots']):
                deB[did[d['id']], :2] = xy
            mB = _mask(att, deB, sc.def_gk, sc.bx, sc.by)
        rows.append(dict(match=e['match'], ev=e['event_id'], D0=e['D0'], BR0=e['BR0'], D_S=e['D_S'], BR_S=e['BR_S'], BR_R=e['BR_R'],
                         n_new=int(new.sum()), n_back=int((new & ~mSr).sum()), n_new_R=int(((~m0) & mR & notp).sum()),
                         n_onside_S=int((m0 & ~mS & notp).sum()), n_onside_B=int((m0 & ~mB & notp).sum()) if b is not None else None))
    D = pd.DataFrame(rows)
    D['new'] = D.n_new > 0
    D['new_R'] = D.n_new_R > 0
    D['onside_S'] = D.n_onside_S > 0
    D['onside_B'] = D.n_onside_B.fillna(0) > 0
    D['backfire'] = D.BR_S > D.BR0 + 1e-12
    D['gS'], D['gSBR'], D['gR'] = D.D0 - D.D_S, D.BR0 - D.BR_S, D.BR0 - D.BR_R
    return D


def ratios(d):
    return dict(n=int(len(d)), retained=float(d.gSBR.sum() / d.gS.sum()), robust_over_static=float(d.gR.sum() / d.gSBR.sum()),
                backfire=float(d.backfire.mean()))


def summary(D, n_boot=2000, seed=0):
    ms = sorted(D.match.unique())
    rng = np.random.default_rng(seed)

    def boot(d, key):
        v = []
        for _ in range(n_boot):
            s = pd.concat([d[d.match == m] for m in rng.choice(ms, len(ms))])
            if len(s):
                v.append(ratios(s)[key])
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    keys = ('retained', 'robust_over_static', 'backfire')
    out = dict(n=int(len(D)), n_new_offside=int(D.new.sum()), share_new_offside=float(D.new.mean()),
               new_attackers=int(D.n_new.sum()), back_onside_after_reply=int(D.n_back.sum()),
               share_back=float(D.n_back.sum() / max(1, D.n_new.sum())),
               share_of_static_gain_from_new=float(D[D.new].gS.sum() / D.gS.sum()),
               backfire_total=int(D.backfire.sum()), backfire_with_new=int((D.backfire & D.new).sum()),
               share_backfire_with_new=float((D.backfire & D.new).sum() / max(1, D.backfire.sum())),
               n_new_offside_R=int(D.new_R.sum()), share_new_offside_R=float(D.new_R.mean()),
               n_onside_S=int(D.onside_S.sum()), share_onside_S=float(D.onside_S.mean()), onside_attackers_S=int(D.n_onside_S.sum()),
               share_of_static_gain_from_onside=float(D[D.onside_S].gS.sum() / D.gS.sum()),
               n_onside_robust=int(D.onside_B.sum()) if D.n_onside_B.notna().any() else None,
               share_onside_robust=float(D.onside_B.mean()) if D.n_onside_B.notna().any() else None,
               n_onside_both=int((D.onside_S & D.onside_B).sum()) if D.n_onside_B.notna().any() else None,
               all=ratios(D), without_new_offside=ratios(D[~D.new]), with_new_offside=ratios(D[D.new]))
    out['without_new_ci'] = {k: boot(D[~D.new], k) for k in keys}
    out['with_new_ci'] = {k: boot(D[D.new], k) for k in keys}
    return out


def main(argv=None):
    R = Path(argv[0] if argv else 'results')
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(line) for line in open(R / 'engine' / 'engine_passes.jsonl')]
    bp = R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'
    B = {(b['match'], b['event_id']): b for b in map(json.loads, open(bp))} if bp.exists() else None
    D = pass_rows(passes, eng, B)
    s = summary(D)
    s['examples_new_offside'] = [f'{m} {e}' for m, e in D[D.new][['match', 'ev']].itertuples(index=False)]
    s['examples_onside_S'] = [f'{m} {e}' for m, e in D[D.onside_S][['match', 'ev']].itertuples(index=False)]
    (R / 'engine' / 'offside.json').write_text(json.dumps(s, indent=1))
    show = {k: v for k, v in s.items() if not k.startswith('examples_')}
    print(json.dumps(show, indent=1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
