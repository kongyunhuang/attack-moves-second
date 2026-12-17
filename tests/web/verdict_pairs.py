"""
verdict_pairs.py, how often two drops 0.3 m apart get different verdicts, with the page's old ruler and the new one
============================
Reads the judged drops of verdict_drops.py. For every pair (a drop and its neighbour 0.3 m away) it applies the end frame's verdict as the
page computed it before its 2 December change (playCompare and playCompareHolds: half a point to the plan, a point to the tool, two to staying
put, no snapping) and as it computes it now (playVerdict: two points against every reference, and a drop within SNAP_M of the tool's
spot counts as the tool's spot, with its numbers). Two levels are compared: the sentence (grouped by what it
says, so 'counts as the tool's spot and falls into its trap' and 'fell into the same trap' are one) and the result card's count (won or not).

Input   <dv.json> [snap metres, default 1.0]
Output  prints the shares per zone and moment; writes <dv>_pairs.json next to it

Usage
  python3 tests/web/verdict_pairs.py results/web/verdict_drops.json 1.0
"""
import json
import math
import sys
from pathlib import Path

DV = Path(sys.argv[1])
SNAP = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
TIE = 0.02
M = json.loads(DV.read_text())


def old(v, holds):
    if not holds:
        if v['mine'] < v['r'] - 0.005: k = 'beatPlan'
        elif abs(v['mine'] - v['r']) <= 0.005: k = 'robust'
        elif v['mine'] < v['stay'] - 0.02: k = 'better'
        elif abs(v['mine'] - v['stay']) <= 0.02: k = 'stay'
        elif abs(v['mine'] - v['s']) <= 0.01: k = 'tool' if v['mf'] < v['d0'] - 0.0005 else 'asBadTool'
        else: k = 'between' if v['mine'] < v['s'] else 'worse'
        return k, k in ('beatPlan', 'robust', 'better', 'stay', 'between')
    if v['mine'] < v['r'] - 0.005: k = 'beatPlan'
    elif v['mine'] <= v['s'] + 0.01: k = 'hTrust'
    elif v['mine'] < v['stay'] - 0.02: k = 'hBetterStay'
    else: k = 'hDoubt'
    return k, k in ('beatPlan', 'hTrust')


def new(v, holds):
    c = lambda a, b: -1 if a < b - TIE else 1 if a > b + TIE else 0   # noqa: E731
    vT, vS, vP = c(v['mine'], v['s']), c(v['mine'], v['stay']), c(v['mine'], v['r'])
    kept = v.get('at') == 'stay'
    at = v.get('at') if v.get('atD') is not None and v['atD'] >= 0.05 else None   # the sentence says 'counts as that spot' only for a drop near it, not on it
    if not holds:
        if kept: k = 'kept' if vT < 0 else 'keptSame'
        elif vT >= 0: k = 'tool' if at == 'S' and vT == 0 else 'worse' if vT > 0 else 'tool' if v['mf'] < v['d0'] - 0.0005 else 'asBadTool'
        elif at == 'R': k = 'robust'
        else: k = 'beatPlan' if vP < 0 else 'robust' if vP == 0 else 'better' if vS < 0 else 'stay' if vS == 0 else 'between'
        return k, vT < 0
    if kept: k = 'hKept' if vT > 0 else 'hKeptSame'
    elif vT <= 0 and at == 'S': k = 'hTrust'
    elif vT <= 0 and at == 'R': k = 'hAtPlan'
    else: k = 'beatPlan' if vT <= 0 and vP < 0 else 'hBetter' if vT < 0 else 'hTrust' if vT == 0 else 'hBetterStay' if vS < 0 else 'hWorseStay' if vS > 0 else 'hDoubt'
    return k, vT <= 0


def point(m, pt, snap):
    x, y, fz, val = pt
    v = dict(mine=val, mf=fz, stay=m['stay'], s=m['s'], r=m['r'], d0=m['D0'], at=None, dS=math.hypot(x - m['S'][0], y - m['S'][1]))
    if snap > 0:
        if v['dS'] <= snap:   # the tool's spot only (playSnap)
            v.update(at='S', atD=v['dS'], mine=m['s'])   # judged with the tool's value after the reply (playVerdict); the frozen value stays the drop's own, as the page keeps it
    return v


def run(snap, verbose):
    out = dict(zones={}, moments=[])
    tot = {}
    for m in M:
        holds = m['kind'] == 'holds'
        row = dict(round=m['round'], m=m['m'], kind=m['kind'])
        for z in ('disc', 'S', 'B', 'stay', 'ringS', 'edgeS'):
            pairs = m['pairs'] if z in ('ringS', 'edgeS') else [p for p in m['pairs'] if p['zone'] == z]
            res = dict(n=0, old_k=0, old_w=0, new_k=0, new_w=0)
            for p in pairs:
                a0, b0 = point(m, p['p'], 0), point(m, p['q'], 0)
                if z == 'ringS' and not (a0['dS'] <= snap and b0['dS'] <= snap):
                    continue
                if z == 'edgeS' and not ((a0['dS'] <= snap) != (b0['dS'] <= snap)):
                    continue
                a1, b1 = point(m, p['p'], snap), point(m, p['q'], snap)
                (ka, wa), (kb, wb) = old(a0, holds), old(b0, holds)
                (na, va), (nb, vb) = new(a1, holds), new(b1, holds)
                res['n'] += 1; res['old_k'] += ka != kb; res['old_w'] += wa != wb; res['new_k'] += na != nb; res['new_w'] += va != vb
            row[z] = res
            t = tot.setdefault(z, dict(n=0, old_k=0, old_w=0, new_k=0, new_w=0))
            for k in t: t[k] += res[k]
        out['moments'].append(row)
    out['zones'] = tot
    if verbose:
        names = dict(disc='uniform over the disc', S='within 1.5 m of the tool\'s spot', B='within 1.5 m of the plan\'s spot', stay='within 1.5 m of where he stood',
                     ringS=f'both drops within {snap:g} m of the tool\'s spot', edgeS=f'one drop inside {snap:g} m of the tool\'s spot, one outside')
        print(f'snap {snap:g} m, tie {TIE * 100:g} points')
        for z, t in tot.items():
            n = max(t['n'], 1)
            print(f"  {names[z]:48s} n {t['n']:4d}  sentence differs  old {100 * t['old_k'] / n:5.1f}%  new {100 * t['new_k'] / n:5.1f}%   won or not differs  old {100 * t['old_w'] / n:5.1f}%  new {100 * t['new_w'] / n:5.1f}%")
    return out


if __name__ == '__main__':
    res = run(SNAP, True)
    for s in (0.5, 0.75, 1.25, 1.5):
        r = run(s, False)['zones']
        print(f"  snap {s:g} m: disc sentence new {100 * r['disc']['new_k'] / max(r['disc']['n'], 1):.1f}%, won new {100 * r['disc']['new_w'] / max(r['disc']['n'], 1):.1f}%; across its edge won new {100 * r['edgeS']['new_w'] / max(r['edgeS']['n'], 1):.1f}% (n {r['edgeS']['n']})")
    # how far the value moves from the tool's number within d of the tool's spot (all sampled drops)
    print('value minus the tool\'s value, by distance from the tool\'s spot (points; median and largest absolute)')
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.25), (1.25, 1.5)):
        d = sorted(abs(pt[3] - m['s']) * 100 for m in M for p in m['pairs'] for pt in (p['p'], p['q']) if lo <= math.hypot(pt[0] - m['S'][0], pt[1] - m['S'][1]) < hi)
        if d:
            print(f'  {lo:.2f} to {hi:.2f} m  n {len(d):4d}  median {d[len(d) // 2]:4.1f}  90th {d[int(len(d) * 0.9)]:4.1f}  max {d[-1]:4.1f}')
    # a visitor's two drops in round 2 moment 1 (desktop and phone)
    m = next(x for x in M if x['ev'] == '8_618')
    print('relations per moment: s-stay, stay-r, s-r (points)')
    for x in M:
        print(f"  r{x['round']}m{x['m']} {x['ev']} {x['kind']:8s} s-stay {100 * (x['s'] - x['stay']):6.1f}  stay-r {100 * (x['stay'] - x['r']):6.1f}  s-r {100 * (x['s'] - x['r']):6.1f}  |S-B| {math.hypot(x['S'][0] - x['B'][0], x['S'][1] - x['B'][1]):.2f} m  |S-act| {math.hypot(x['S'][0] - x['act'][0], x['S'][1] - x['act'][1]):.2f} m  |B-act| {math.hypot(x['B'][0] - x['act'][0], x['B'][1] - x['act'][1]):.2f} m")
    (DV.parent / (DV.stem + '_pairs.json')).write_text(json.dumps(res, indent=1))
