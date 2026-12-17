"""
converged_cases.py, candidates for the main example at the converged resolution, and the passes where R ends worse than staying put
============================
Reads the converged engine run (acup.converged) and its finer judge (judged_fine_div28.jsonl). It applies this rule for choosing
the main example. The static plan S does not put a new attacker offside (a non-passer onside at the actual positions and
offside under S with the attack standing still, as acup.offside), the possession led to a shot within 10 seconds
(lead_to_shot), and S ends at least 3 points worse than staying put after the reply (finer judge). For each candidate it
lists the three levels after the reply (finer judge, and the solver's own), the defenders whose S and R spots differ, the
key receiver (the one whose contribution to D rises most from staying put to S, both after the finer reply), the key
defender (the single defender whose move from his S spot to his R spot lowers the danger after the finer reply most), the
single swap of each differing defender, whether the key players were detected at release, and whether the real pass went to
the key receiver. A second list has the passes where R ends worse than staying put under the finer judge, with the gap and
whether a receiver of the finer reply under R stands within 0.25 m of being offside (a jump at the offside line).

Input  results/passes.jsonl, results/converged/engine/{engine_passes.jsonl, judged_fine_div28.jsonl}, match files in ACUP_DATA
Output <out>/candidates.json and candidates.md

Usage
  ACUP_DATA=~/Data/sports_data_media/skillcorner_opendata PYTHONPATH=src python -m acup.converged_cases --out results/converged/cases
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .cases import _meta
from .converged import JUDGE_DIV, fine_reply, movers
from .danger import danger, load_model
from .data import data_root, final_third, load_passes
from .engine import Config
from .explain import explain
from .pitch_control import offside_mask

TOL = 1e-9


def _mask(att, de, sc):
    m = np.empty(att.shape[0], dtype=np.bool_)
    offside_mask(att, de, sc.def_gk, sc.bx, sc.by, m)
    return m


def new_offside(r, row):
    """Non-passers onside at the actual positions and offside under S with the attack standing still (acup.offside)."""
    from .scene import scene_from_record
    sc = scene_from_record(r)
    did = {int(i): k for k, i in enumerate(sc.def_ids)}
    deS = sc.def_.copy()
    for d in row['defs']:
        deS[did[d['id']], :2] = d['S']
    notp = np.arange(sc.att.shape[0]) != sc.passer
    return int(((~_mask(sc.att, sc.def_, sc)) & _mask(sc.att, deS, sc) & notp).sum())


class Pass:
    """One pass with its movers, able to judge any set of defensive spots with the finer reply."""
    def __init__(self, r, M, row):
        self.r, self.M, self.row = r, M, row
        self.cfg = Config()
        self.sc, self.args, self.dfn, self.rec, self.dcx, self.dcy, self.rcx, self.rcy = movers(r, M, self.cfg)
        self.ids = [int(self.sc.def_ids[k]) for k in self.dfn]
        assert self.ids == [d['id'] for d in row['defs']]
        self.act = self.sc.def_[self.dfn, :2].copy()
        self.S = np.array([d['S'] for d in row['defs']]); self.R = np.array([d['R'] for d in row['defs']])

    def judge(self, pos):
        """Danger after the finer reply with the moved defenders at pos, and the receivers' reply positions."""
        sc = self.sc
        de = sc.def_
        de[self.dfn, :2] = pos
        tmp = np.empty((len(self.rec), 2)); st = np.zeros(2, dtype=np.int64)
        v = fine_reply(sc.att, de, self.args, self.rec, self.rcx, self.rcy, self.cfg.rad, self.cfg.att_rounds, JUDGE_DIV, tmp, st)
        de[self.dfn, :2] = self.act
        return v, tmp

    def contributions(self, pos, reply_pos):
        """Each receiver's contribution to D with the defenders at pos and the receivers at reply_pos."""
        sc = self.sc
        att0 = sc.att.copy(); de0 = sc.def_.copy()
        sc.def_[self.dfn, :2] = pos
        sc.att[self.rec, :2] = reply_pos
        e = explain(sc, self.M)
        sc.att[:] = att0; sc.def_[:] = de0
        return {x['id']: x['c'] for x in e['rows']}

    def offside_jump(self, pos, reply_pos):
        """Receivers of the reply who are onside but would be offside 0.25 m further towards goal."""
        sc = self.sc
        att0 = sc.att.copy(); de0 = sc.def_.copy()
        sc.def_[self.dfn, :2] = pos
        sc.att[self.rec, :2] = reply_pos
        m0 = _mask(sc.att, sc.def_, sc)
        out = []
        for q, k in enumerate(self.rec):
            if m0[k]:
                continue
            sc.att[k, 0] += 0.25 * sc.sgn
            if _mask(sc.att, sc.def_, sc)[k]:
                out.append(int(sc.att_ids[k]))
            sc.att[k, 0] -= 0.25 * sc.sgn
        sc.att[:] = att0; sc.def_[:] = de0
        return out


def candidate(p, fine, meta, names):
    row = p.row
    v0, rp0 = p.judge(p.act); vS, rpS = p.judge(p.S); vR, rpR = p.judge(p.R)
    assert v0 == fine['BR0_f'] and vS == fine['BR_S_f'] and vR == fine['BR_R_f']
    diff = [i for i, d in enumerate(row['defs']) if np.hypot(d['S'][0] - d['R'][0], d['S'][1] - d['R'][1]) > 1e-9]
    swaps = []
    for i in diff:
        pos = p.S.copy(); pos[i] = p.R[i]
        v, _ = p.judge(pos)
        swaps.append(dict(id=row['defs'][i]['id'], name=names.get(row['defs'][i]['id']), det=row['defs'][i]['det'],
                          moved_m=float(np.hypot(*(p.S[i] - p.R[i]))), BR_after_swap=v, below_stay=bool(v <= v0 + TOL)))
    key_def = min(swaps, key=lambda s: s['BR_after_swap']) if swaps else None
    c0 = p.contributions(p.act, rp0); cS = p.contributions(p.S, rpS)
    rise = {i: cS.get(i, 0.0) - c0.get(i, 0.0) for i in set(c0) | set(cS)}
    key_rec = max(rise, key=rise.get)
    recs = {x['id']: x for x in row['recs']}
    target = p.r['target']
    return dict(match=row['match'], event_id=row['event_id'], fixture=meta['fixture'], minute=meta['minute'], period=row['period'],
                stay_f=v0, S_f=vS, R_f=vR, backfire_f_pp=(vS - v0) * 100, stay_own=row['BR0'], S_own=row['BR_S'], R_own=row['BR_R'],
                backfire_max_pp=(max(vS, row['BR_S']) - max(v0, row['BR0'])) * 100,
                D0=row['D0'], D_S=row['D_S'], n_defs=len(row['defs']), n_defs_S_ne_R=len(diff),
                key_receiver=dict(id=key_rec, name=names.get(key_rec), rise_pp=rise[key_rec] * 100,
                                  det=bool(recs[key_rec]['det']) if key_rec in recs else None, among_movers=key_rec in recs),
                key_defender=key_def, swaps=swaps,
                passer=dict(id=p.r['passer'], name=names.get(p.r['passer'])),
                real_target=dict(id=target, name=names.get(target)), real_pass_to_key_receiver=bool(target == key_rec),
                pass_success=bool(p.r['y']), all_detected=all(d['det'] for d in row['defs']) and all(x['det'] for x in row['recs']))


def r_worse(p, fine, names):
    v0, rp0 = p.judge(p.act); vR, rpR = p.judge(p.R)
    assert v0 == fine['BR0_f'] and vR == fine['BR_R_f']
    jumps_R = p.offside_jump(p.R, rpR); jumps_0 = p.offside_jump(p.act, rp0)
    moved = [i for i in range(len(p.rec)) if np.hypot(*(rpR[i] - np.array(p.row['recs'][i]['BR_R']))) > 1e-9]
    return dict(match=p.row['match'], event_id=p.row['event_id'], stay_f=v0, R_f=vR, gap_pp=(vR - v0) * 100,
                gap_max_pp=(max(vR, p.row['BR_R']) - max(v0, p.row['BR0'])) * 100,
                stay_own=p.row['BR0'], R_own=p.row['BR_R'], S_f=fine['BR_S_f'],
                receivers_near_offside_line_under_R=[dict(id=i, name=names.get(i)) for i in jumps_R],
                receivers_near_offside_line_staying=[dict(id=i, name=names.get(i)) for i in jumps_0],
                receivers_whose_fine_reply_differs_from_own=len(moved))


def to_md(c, w):
    L = ['# Main example candidates at the converged resolution', '',
         'Rule. No new offside under S, shot within 10 s, S at least 3 points worse than staying put after the finer reply.',
         'Levels are the danger after the reply (finer judge, rad / 28), in percent; own is the solver\'s own reply. Both replies are local',
         'searches, so for a few passes the solver\'s own reply finds more than the finer one; max is the larger of the two, the strongest judge at hand.', '',
         '| pass | fixture, minute | stay | S | R | S - stay | S - stay (max) | own stay, S, R | defenders S != R | key defender (swap alone, below stay) | key receiver (rise) | real pass to him | all detected |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for q in c:
        kd = q['key_defender']
        kds = f"{kd['name']} {'seen' if kd['det'] else 'not seen'}, {kd['BR_after_swap'] * 100:.1f}, {'yes' if kd['below_stay'] else 'no'}" if kd else '-'
        kr = q['key_receiver']
        L.append(f"| {q['match']} {q['event_id']} | {q['fixture']}, {q['minute']}' | {q['stay_f'] * 100:.1f} | {q['S_f'] * 100:.1f} | {q['R_f'] * 100:.1f} | "
                 f"{q['backfire_f_pp']:.1f} | {q['backfire_max_pp']:.1f} | {q['stay_own'] * 100:.1f}, {q['S_own'] * 100:.1f}, {q['R_own'] * 100:.1f} | {q['n_defs_S_ne_R']} of {q['n_defs']} | {kds} | "
                 f"{kr['name']} {'seen' if kr['det'] else 'not seen' if kr['det'] is not None else '(not a mover)'} (+{kr['rise_pp']:.1f}) | "
                 f"{'yes' if q['real_pass_to_key_receiver'] else 'no, ' + str(q['real_target']['name'])} | {'yes' if q['all_detected'] else 'no'} |")
    L += ['', '# Passes where R ends worse than staying put (finer judge)', '',
          '| pass | stay | R | gap | gap (max) | own stay, R | receivers within 0.25 m of offside under R | same when staying |', '|---|---|---|---|---|---|---|---|']
    for q in w:
        L.append(f"| {q['match']} {q['event_id']} | {q['stay_f'] * 100:.2f} | {q['R_f'] * 100:.2f} | {q['gap_pp']:.2f} | {q['gap_max_pp']:.2f} | {q['stay_own'] * 100:.2f}, {q['R_own'] * 100:.2f} | "
                 f"{', '.join(x['name'] or str(x['id']) for x in q['receivers_near_offside_line_under_R']) or '-'} | "
                 f"{', '.join(x['name'] or str(x['id']) for x in q['receivers_near_offside_line_staying']) or '-'} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--engine', default='results/converged/engine')
    ap.add_argument('--out', default='results/converged/cases'); ap.add_argument('--min-backfire', type=float, default=0.03)
    a = ap.parse_args()
    R, E, out = Path(a.results), Path(a.engine), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(E / 'engine_passes.jsonl')]
    fine = {(q['match'], q['event_id']): q for q in map(json.loads, open(E / f'judged_fine_div{JUDGE_DIV}.jsonl'))}
    M = load_model()
    pick = [q for q in rows if q['lead_to_shot'] and fine[(q['match'], q['event_id'])]['BR_S_f'] - fine[(q['match'], q['event_id'])]['BR0_f'] >= a.min_backfire]
    n_shot_bf = len(pick)
    pick = [q for q in pick if new_offside(passes[(q['match'], q['event_id'])], q) == 0]
    worse = [q for q in rows if fine[(q['match'], q['event_id'])]['BR_R_f'] - fine[(q['match'], q['event_id'])]['BR0_f'] > TOL]
    info, ev = _meta(sorted({q['match'] for q in pick + worse}), data_root())
    cands = []
    for q in pick:
        k = (q['match'], q['event_id'])
        mi, e = info[q['match']], ev[k]
        cands.append(candidate(Pass(passes[k], M, q), fine[k], dict(fixture=f"{mi['home']} v {mi['away']}", minute=e['minute']), mi['names']))
    cands.sort(key=lambda c: (c['n_defs_S_ne_R'], -c['backfire_f_pp']))
    wl = [r_worse(Pass(passes[(q['match'], q['event_id'])], M, q), fine[(q['match'], q['event_id'])], info[q['match']]['names']) for q in worse]
    wl.sort(key=lambda w: -w['gap_pp'])
    res = dict(rule=dict(lead_to_shot=True, new_offside_under_S=0, min_backfire_fine=a.min_backfire, judge=f'rad / {JUDGE_DIV}'),
               n_shot_and_backfire=n_shot_bf, n_candidates=len(cands), candidates=cands, n_R_worse=len(wl), R_worse=wl)
    (out / 'candidates.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (out / 'candidates.md').write_text(to_md(cands, wl))
    print(f'shot and backfire >= {a.min_backfire * 100:.0f} points: {n_shot_bf}; without new offside: {len(cands)}; R worse than staying: {len(wl)}')
    print((out / 'candidates.md').read_text())


if __name__ == '__main__':
    main()
