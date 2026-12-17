"""
cases.py, case library, picks typical passes (goals conceded, high-danger moments) where the static optimum is worse and the robust optimum recovers most
============================
Reads the full what-if results and adds match information to each pass (fixture, half, match time, names of passer and receiver, whether the possession led to a shot or goal), in five classes.
  goal          passes in the attacking third that ended in a goal (dynamic event lead_to_goal), all listed
  backfire      the static optimum is worse than staying in place after the attackers react (BR_S > BR0), sorted by how much worse
  robust_gain   the robust optimum lowers the danger after the reaction more than the static optimum (BR_S - BR_R), sorted by the difference
  high_danger   highest danger BR0 after the attackers react when defenders stay in place
  default       candidates for the default scene of the interactive page; among passes that led to a shot or goal, the static optimum is worse and the robust optimum recovers most,
                and the moved defenders and receivers were all detected at the moment of the pass (visible in the broadcast frame)
  featured      passes fixed by hand in FEATURED whatever their rank (the first is the pass of the 3-minute video and the technical report's Figure 1); add rows there for more
                each also gets swap_one, the danger after the reply when a single defender takes the other plan's spot (add_swap_one, uses the engine)
Except for goal, the top k passes of each class are kept (default 20), each with the full what-if result (actual position of each player, S, R, reaction positions), which the interactive page can use directly.

Input  engine_passes.jsonl (acup.engine), passes.jsonl (acup.data), match.json and the dynamic events under <data dir>/matches/<id>/
Output  <out dir>/cases.json, cases.md (one table per class)

Usage
  PYTHONPATH=src python -m acup.cases results/engine/engine_passes.jsonl results/passes.jsonl results/evidence
  (set ACUP_DATA to use another data directory)
"""
import json
import sys
from pathlib import Path

import pandas as pd

from .data import data_root, final_third, load_match, load_passes

FEATURED = [(1996435, '8_828'), (2010085, '8_693'), (1959846, '8_835')]   # (match, event_id) kept in the class featured whatever their rank, in this order; the first is the main example of the README and the page


def _meta(ids, root):
    """Fixture and player names of each match, and the match time and lead_to_goal of each event."""
    info, ev = {}, {}
    for m in ids:
        mj = load_match(m, root)
        info[m] = dict(home=mj['home_team']['short_name'], away=mj['away_team']['short_name'],
                       home_id=mj['home_team']['id'], date=mj['date_time'],
                       names={p['id']: p['short_name'] for p in mj['players']},
                       teams={p['id']: p['team_id'] for p in mj['players']})
        e = pd.read_csv(Path(root) / 'matches' / str(m) / f'{m}_dynamic_events.csv', low_memory=False,
                        usecols=['event_id', 'time_start', 'minute_start', 'lead_to_goal', 'team_shortname'])
        for r in e.itertuples():
            ev[(m, r.event_id)] = dict(time=r.time_start, minute=int(r.minute_start), goal=bool(r.lead_to_goal is True),
                                       team=r.team_shortname)
    return info, ev


def build(rows, passes_path, root=None, k=20):
    root = Path(root or data_root())
    ft = final_third(load_passes(passes_path))
    info, ev = _meta(sorted({q['match'] for q in rows}), root)
    items = []
    for q in rows:
        r = ft[q['idx']]
        mi, e = info[q['match']], ev[(q['match'], q['event_id'])]
        items.append(dict(
            match=q['match'], fixture=f"{mi['home']} v {mi['away']}", date=mi['date'], period=q['period'], time=e['time'],
            minute=e['minute'], attacking=e['team'], event_id=q['event_id'], frame=q['frame'],
            passer=mi['names'].get(r['passer']), target=mi['names'].get(r['target']), pass_success=bool(r['y']),
            lead_to_shot=bool(q['lead_to_shot']), lead_to_goal=e['goal'],
            all_detected=all(d['det'] for d in q['defs']) and all(x['det'] for x in q['recs']),
            D0=q['D0'], BR0=q['BR0'], D_S=q['D_S'], BR_S=q['BR_S'], BR_R=q['BR_R'], D_R=q['D_R'], BR_Ua=q.get('BR_Ua'), D_Ua=q.get('D_Ua'),
            backfire=q['BR_S'] - q['BR0'], robust_gain=q['BR_S'] - q['BR_R'], reply_gain=q['BR0'] - q['D0'],
            defenders=[dict(d, name=mi['names'].get(d['id'])) for d in q['defs']],
            receivers=[dict(x, name=mi['names'].get(x['id'])) for x in q['recs']]))
    P = pd.DataFrame(items)
    cat = {
        'goal': P[P.lead_to_goal].sort_values('robust_gain', ascending=False),
        'backfire': P[P.backfire > 1e-9].sort_values('backfire', ascending=False).head(k),
        'robust_gain': P.sort_values('robust_gain', ascending=False).head(k),
        'high_danger': P.sort_values('BR0', ascending=False).head(k),
        'default': P[(P.lead_to_shot | P.lead_to_goal) & (P.backfire > 1e-9) & P.all_detected].sort_values('robust_gain', ascending=False).head(k),
        'featured': P[[(m, e) in FEATURED for m, e in zip(P.match, P.event_id)]].assign(_o=lambda d: [FEATURED.index((m, e)) for m, e in zip(d.match, d.event_id)]).sort_values('_o').drop(columns='_o'),
    }
    counts = dict(n_passes=int(len(P)), n_goal=int(P.lead_to_goal.sum()), n_shot=int(P.lead_to_shot.sum()),
                  n_backfire=int((P.backfire > 1e-9).sum()),
                  n_backfire_in_shot_or_goal=int(((P.lead_to_shot | P.lead_to_goal) & (P.backfire > 1e-9)).sum()),
                  n_shot_or_goal=int((P.lead_to_shot | P.lead_to_goal).sum()),
                  mean_robust_gain_goal=float(P[P.lead_to_goal].robust_gain.mean()),
                  mean_robust_gain_all=float(P.robust_gain.mean()))
    return {c: df.to_dict('records') for c, df in cat.items()}, counts


def add_swap_one(cases, rows, passes_path, blend_path=None):
    """For each featured pass, the danger after the reply when one defender whose two plans differ takes the other plan's spot and the rest stay
    (into_S, the static plan with only him at his fixed-reach spot; into_R, the fixed-reach plan with only him at his static spot; into_S_Ua, the
    static plan with only him at his reaction-only spot; into_S_B, the static plan with only him at his spot under the robust plan, from
    results/robust/blend_plan/per_pass_lam0.5.jsonl beside the engine file). Shows which defender carries the gap. The reply is the judge of acup.converged, the larger of the
    solver reply (0.5 m grid plus refinement) and the reply on a grid of step rad / 28."""
    import numpy as np
    from .cachecheck import check_compiled
    from .converged import JUDGE_DIV, steps, _NO
    from .danger import load_model
    from .engine import Config
    from .grid_converge import CAP, reply
    from .reach import disc_grid
    from .scene import scene_from_record
    if not cases.get('featured'):
        return
    ft = final_third(load_passes(passes_path))
    M, cfg = load_model(), Config()
    agx, agy, ox, oy = steps(cfg.rad)
    fgx, fgy = disc_grid(cfg.rad / JUDGE_DIV, cfg.rad)
    by_key = {(q['match'], q['event_id']): q for q in rows}
    BL = {}
    if blend_path is not None and Path(blend_path).exists():
        BL = {(q['match'], q['event_id']): q['spots'] for q in map(json.loads, open(blend_path))}
    check_compiled(M, ft[by_key[(cases['featured'][0]['match'], cases['featured'][0]['event_id'])]['idx']])
    for f in cases['featured']:
        q = by_key[(f['match'], f['event_id'])]
        sc = scene_from_record(ft[q['idx']])
        att, de = sc.att, sc.def_
        args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
        ids, aids = [int(i) for i in sc.def_ids], [int(i) for i in sc.att_ids]
        rec = np.array([aids.index(x['id']) for x in q['recs']], dtype=np.int64)
        rcx, rcy = np.array([x['c'][0] for x in q['recs']]), np.array([x['c'][1] for x in q['recs']])

        def br(pos):
            d2 = de.copy()
            for i, (x, y) in pos.items():
                d2[ids.index(i), 0], d2[ids.index(i), 1] = x, y
            tmp, st = np.empty((len(rec), 2)), np.zeros(2, dtype=np.int64)
            own = reply(att, d2, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st)
            fine = reply(att, d2, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, _NO, _NO, cfg.rad, CAP, tmp, st)
            return float(max(own, fine))
        S, R = {d['id']: d['S'] for d in q['defs']}, {d['id']: d['R'] for d in q['defs']}
        U = {d['id']: d['Ua'] for d in q['defs']}
        if br(S) != q['BR_S'] or br(R) != q['BR_R']:
            raise SystemExit(f"cases: the stored plans of {f['match']} {f['event_id']} do not reproduce BR_S and BR_R; rerun acup.engine with the same parameters")
        names = {d['id']: d['name'] for d in f['defenders']}
        Bk = BL.get((f['match'], f['event_id']))
        Bd = {d['id']: xy for d, xy in zip(q['defs'], Bk)} if Bk else None
        f['swap_one'] = [dict(id=i, name=names[i], into_S=br({**S, i: R[i]}), into_R=br({**R, i: S[i]}), into_S_Ua=br({**S, i: U[i]}),
                              **({'into_S_B': br({**S, i: Bd[i]})} if Bd else {})) for i in S if S[i] != R[i] or (Bd and S[i] != Bd[i])]


COLS = ['fixture', 'period', 'time', 'attacking', 'passer', 'target', 'lead_to_shot', 'lead_to_goal', 'D0', 'BR0', 'BR_S', 'BR_R', 'BR_Ua',
        'backfire', 'robust_gain', 'all_detected', 'match', 'event_id']


def to_md(cases, counts):
    out = [f"Passes {counts['n_passes']}, shots {counts['n_shot']}, goals {counts['n_goal']}; the static plan backfires on {counts['n_backfire']} passes, "
           f"of which {counts['n_backfire_in_shot_or_goal']} led to a shot or goal (out of {counts['n_shot_or_goal']} passes that led to a shot or goal).", '']
    for c, recs in cases.items():
        out.append(f'## {c} ({len(recs)} passes)')
        out.append('')
        out.append('| ' + ' | '.join(COLS) + ' |')
        out.append('|' + '---|' * len(COLS))
        for r in recs:
            out.append('| ' + ' | '.join(f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k]) for k in COLS) + ' |')
        out.append('')
    return '\n'.join(out)


if __name__ == '__main__':
    rows = [json.loads(l) for l in open(sys.argv[1])]
    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    cases, counts = build(rows, sys.argv[2])
    add_swap_one(cases, rows, sys.argv[2], Path(sys.argv[1]).resolve().parents[1] / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl')
    (out / 'cases.json').write_text(json.dumps(dict(counts=counts, cases=cases), ensure_ascii=False, indent=1))
    (out / 'cases.md').write_text(to_md(cases, counts))
    print(json.dumps(counts, ensure_ascii=False, indent=1))
