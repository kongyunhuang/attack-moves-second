"""
real_linebreak.py, in the real matches, are passes made while a centre-back has stepped up alone, with an attacker on the deepest
defender's line, followed by a shot more often
============================
A check on what happened rather than on the model. The definition is fixed first, then four sets of
thresholds test how much hangs on it. At the release, one of the defending centre-backs (CB, LCB or RCB in match.json) stands at
least STEP m nearer the ball than the deepest outfield defender (and no more than 12 m, so pressing the ball does not count), while an
attacker (not the passer, not the goalkeeper) stands within LEVEL m of that deepest defender's line, beyond the centre-back and within
10 m of him across the pitch. The outcome is lead_to_shot (the possession ended in a shot); the passes to that attacker and how many
arrived are a side note. The comparison is the other final-third passes of the analysis, by the ball's place at the release in nine
cells (three bands deep by three wide), weighted to the flagged passes' cells; the interval resamples the 20 matches (2,000 times for
the main definition, 1,000 for the others, seed 7). A player's role is read from the match it is in.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl (the 3,407 passes), match.json of each match in the data folder (roles)
Output  results/robust/real_linebreak/summary.json (acup.evidence reads it into numbers.json, keys real_linebreak.*)

Usage
  PYTHONPATH=src python -m acup.real_linebreak --results results
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import data_root

CB = {'CB', 'LCB', 'RCB'}
MAIN = (1.5, 1.0)                                         # the analyst's definition: STEP, LEVEL in metres
OTHERS = ((1.0, 1.0), (2.0, 1.0), (1.5, 0.5), (1.5, 1.5))


def cell(r):
    """The ball's place at the release in nine cells, three bands deep (27.5 and 37.5 m from the centre line) by three wide (10 and 20 m)."""
    bx, by = r['sgn'] * r['ball'][0], abs(r['ball'][1])
    return 3 * (0 if bx < 27.5 else 1 if bx < 37.5 else 2) + (0 if by < 10 else 1 if by < 20 else 2)


def flag(r, roles, step, level):
    s = r['sgn']
    defs = [(p[0], s * p[1], s * p[2]) for p in r['players'] if p[5] == 0 and p[6] == 0]
    atts = [(p[0], s * p[1], s * p[2]) for p in r['players'] if p[5] == 1 and p[6] == 0 and p[0] != r['passer']]
    if not defs:
        return False, set()
    xd = max(x for _, x, _ in defs)
    who = set()
    for pid, x, y in defs:
        if roles.get((r['match'], pid)) in CB and xd - 12 <= x <= xd - step:
            for aid, ax, ay in atts:
                if abs(ax - xd) <= level and abs(ay - y) <= 10 and ax > x:
                    who.add(aid)
    return bool(who), who


def estimate(rows):
    """The flagged passes' shot rate minus the others', cell by cell, weighted by the flagged passes' cells."""
    a = defaultdict(lambda: [0, 0]); b = defaultdict(lambda: [0, 0])
    for x in rows:
        (a if x['f'] else b)[x['c']][0] += x['shot']
        (a if x['f'] else b)[x['c']][1] += 1
    n = sum(v[1] for c, v in a.items() if b[c][1] > 0)
    if n == 0:
        return None, None, 0
    d = sum(v[1] * (v[0] / v[1] - b[c][0] / b[c][1]) for c, v in a.items() if b[c][1] > 0) / n
    return d, sum(v[0] for c, v in a.items() if b[c][1] > 0) / n, n


def run(recs, roles, step, level, nboot):
    rows = []
    for r in recs:
        f, who = flag(r, roles, step, level)
        rows.append(dict(m=r['match'], c=cell(r), f=f, shot=int(r['lead_to_shot']), tgt=r['target'] in who, y=int(r['y'])))
    ms = sorted({x['m'] for x in rows}); bym = defaultdict(list)
    for x in rows:
        bym[x['m']].append(x)
    d, rate, n = estimate(rows)
    rng = random.Random(7); bs = []
    for _ in range(nboot):
        v = estimate([x for m in (rng.choice(ms) for _ in ms) for x in bym[m]])[0]
        if v is not None:
            bs.append(v)
    bs.sort()
    tg = [x for x in rows if x['f'] and x['tgt']]
    return dict(step_m=step, level_m=level, n_flagged=int(sum(x['f'] for x in rows)), n_matches=int(sum(1 for m in ms if any(x['f'] for x in bym[m]))),
                shot_rate_flagged=rate, diff=d, diff_ci=[bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]], n_boot=nboot,
                n_passes_to_that_attacker=len(tg), success_to_that_attacker=(sum(x['y'] for x in tg) / len(tg)) if tg else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    a = ap.parse_args(argv)
    R = Path(a.results)
    keys = {(e['match'], e['event_id']) for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    roles = {}
    for m in sorted({k[0] for k in keys}):
        mj = json.loads((data_root() / 'matches' / str(m) / f'{m}_match.json').read_text())
        for p in mj['players']:
            roles[(m, p['id'])] = p['player_role']['acronym']   # the role in this match (a player can be a centre-back in one match and a full-back in another)
    recs = [r for r in map(json.loads, open(R / 'passes.jsonl')) if (r['match'], r['event_id']) in keys]
    out = dict(n_passes=len(recs), shot_rate_all=sum(int(r['lead_to_shot']) for r in recs) / len(recs), main=run(recs, roles, *MAIN, 2000),
               others={f'step{s:g}_level{l:g}': run(recs, roles, s, l, 1000) for s, l in OTHERS})
    d = R / 'robust' / 'real_linebreak'; d.mkdir(parents=True, exist_ok=True)
    (d / 'summary.json').write_text(json.dumps(out, indent=1))
    for name, e in [('main', out['main'])] + list(out['others'].items()):
        print(f"{name:18s} flagged {e['n_flagged']} passes in {e['n_matches']} matches, shot rate {e['shot_rate_flagged']:.3f}, "
              f"difference from the others in the same cells {e['diff']:+.3f} [{e['diff_ci'][0]:+.3f}, {e['diff_ci'][1]:+.3f}]", flush=True)
    print('written', d / 'summary.json')


if __name__ == '__main__':
    main()
