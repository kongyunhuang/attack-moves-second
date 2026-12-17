"""
promote.py, make the converged results the default engine output that the evidence, the case library and the page read
============================
The default what-if results now come from the converged search (acup.converged: defence 2 m grid plus 0.25 m refinement,
attack 0.5 m grid plus refinement) with three plans, the static plan S, the robust plan R solved against the 3.5 m reply,
and the recommended plan Ua (no assumption on the attackers' reach, the plain mean over the attack standing still and
replies within 0.875, 1.75 and 3.5 m). Every value after the reply is the larger of the solver's own reply and the finer
reply (grid rad / 28): both are local searches, so the larger is the tighter lower bound on the attack's best reply.
This step joins the converged engine run, its judge, the full Ua run and its judge into one file with the field names the
downstream code already uses. BR0, BR_S and BR_R hold the judged values (the solver's own are kept as *_own, the finer
reply's as *_fine), each defender gets its Ua spot, each pass gets D_Ua, BR_Ua and the four plans at every true radius.
Nothing is solved again; the 3.5 m values of the Ua run must equal the engine run's, checked pass by pass.
The rows are written in the order of src/acup/params/draw_order.json, which fixes the draws of real movement of the later steps
(each pass's seed and the order of its match's pool), so the published numbers come out the same on every run. The passes of the
run must be exactly the 3,407 of that file, otherwise the step stops (--subset accepts a run over some of the matches, whose passes
then draw as in the full run); --no-order keeps the run's own order (for another data set).

Input  <src>/engine/ (engine_passes.jsonl, judged_fine_div28.jsonl), <src>/reach_uncertainty_full/ (judged.jsonl,
       judged_fine_div28.jsonl), results/passes.jsonl (for idx, the position in the attacking-third list)
Output <out>/engine_passes.jsonl, <out>/run_info.json, <out>/summary.json (acup.summarize on the judged values)

Usage
  PYTHONPATH=src python -m acup.promote --src results/converged --out results/engine
  PYTHONPATH=src python -m acup.promote --src <dir>/converged --out <dir>/engine --passes <dir>/passes.jsonl --subset
"""
import argparse
import json
import time
from pathlib import Path

from .converged import JUDGE_DIV, PLAN_RADII, TRUE_RADII
from .data import final_third, load_passes
from .real_moves import draw_order
from .summarize import summarize

K35 = TRUE_RADII.index(3.5)


def build(src, passes_path):
    src = Path(src)
    idx = {(r['match'], r['event_id']): i for i, r in enumerate(final_third(load_passes(passes_path)))}   # position in the attacking-third list, as acup.engine writes it
    key = lambda q: (q['match'], q['event_id'])
    eng = [json.loads(l) for l in open(src / 'engine' / 'engine_passes.jsonl')]
    ef = {key(q): q for q in map(json.loads, open(src / 'engine' / f'judged_fine_div{JUDGE_DIV}.jsonl'))}
    uo = {key(q): q for q in map(json.loads, open(src / 'reach_uncertainty_full' / 'judged.jsonl'))}
    uf = {key(q): q for q in map(json.loads, open(src / 'reach_uncertainty_full' / f'judged_fine_div{JUDGE_DIV}.jsonl'))}
    assert set(ef) == set(uo) == set(uf) == {key(q) for q in eng}
    rows = []
    for q in eng:
        k = key(q); f = ef[k]; o = uo[k]['judged']; g = uf[k]['judged']
        r = dict(q, idx=idx[k])
        for b in ('BR0', 'BR_S', 'BR_R'):
            r[b + '_own'], r[b + '_fine'] = q[b], f[b + '_f']
            r[b] = max(q[b], f[b + '_f'])
        for n, b in (('stay', 'BR0'), ('S', 'BR_S'), ('R', 'BR_R')):
            assert o[n][K35] == q[b] and g[n][K35] == f[b + '_f']
        assert o['stay'][0] == q['D0'] and o['S'][0] == q['D_S'] and o['R'][0] == q['D_R']
        r['D_Ua'], r['BR_Ua_own'], r['BR_Ua_fine'] = o['Ua'][0], o['Ua'][K35], g['Ua'][K35]
        r['BR_Ua'] = max(r['BR_Ua_own'], r['BR_Ua_fine'])
        r['true_radii'] = list(TRUE_RADII)
        r['by_radius'] = {n: [max(a, b) for a, b in zip(o[n], g[n])] for n in ('stay', 'S', 'R', 'Ua')}
        r['Ua_cap'] = uo[k]['Ua_cap']
        ua = uo[k]['Ua']
        r['defs'] = [dict(d, Ua=ua[str(d['id'])]) for d in q['defs']]
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='results/converged'); ap.add_argument('--out', default='results/engine')
    ap.add_argument('--passes', default='results/passes.jsonl')
    ap.add_argument('--no-order', action='store_true', help='keep the order of the run instead of params/draw_order.json')
    ap.add_argument('--subset', action='store_true', help='a run over some of the matches: its passes need only be in the file')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = build(a.src, a.passes)
    if not a.no_order:   # the order that seeds the draws of real movement downstream
        order = draw_order()
        got = {(q['match'], q['event_id']) for q in rows}
        if got != set(order) and not (a.subset and got <= set(order)):
            raise SystemExit(f'the run has {len(got)} passes, params/draw_order.json {len(order)}; {len(got - set(order))} not in the file, '
                             f'{len(set(order) - got)} missing. The draws of real movement would differ from the published ones, so the step stops.')
        rows.sort(key=lambda q: order[(q['match'], q['event_id'])])
    with open(out / 'engine_passes.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    s = summarize(rows)
    (out / 'summary.json').write_text(json.dumps(s, indent=1, ensure_ascii=False))
    (out / 'run_info.json').write_text(json.dumps(dict(
        source=str(a.src), n_rows=len(rows), built=time.strftime('%Y-%m-%d %H:%M:%S'), config=json.loads((Path(a.src) / 'engine' / 'run_info.json').read_text())['config'],
        search=dict(defence='2 m grid in the 3.5 m reach circle, two sweeps, then a 0.25 m lattice within 1 m until nobody moves (at most 30 rounds)',
                    attack='0.5 m grid, two sweeps, then a 0.25 m lattice within 1 m around the landing points until nobody moves'),
        judge=f'the larger of the solver reply and the reply on a grid of step rad / {JUDGE_DIV} (two sweeps, no refinement)',
        plans=dict(S='static, minimises D with the attack standing still', R='robust, minimises D after the 3.5 m reply',
                   Ua=f'recommended, minimises the plain mean of D with the attack still and after replies within {", ".join(str(x) for x in PLAN_RADII)} m'),
        fields=dict(BR0='staying put, judged', BR_S='S, judged', BR_R='R, judged', BR_Ua='Ua, judged', D_Ua='Ua with the attack still',
                    by_radius='each plan judged at true_radii (radius 0 is D)', own='suffix _own, the solver reply', fine=f'suffix _fine, the rad / {JUDGE_DIV} reply')),
        indent=1))
    print(f'{len(rows)} passes written to {out / "engine_passes.jsonl"}; BR0 {s["BR0"]:.4f}, robust_over_static {s["robust_over_static"]:.4f}, backfire {s["backfire_share"]:.4f}')


if __name__ == '__main__':
    main()
