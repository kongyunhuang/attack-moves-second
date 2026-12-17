"""
sc_agree.py, our per-receiver pass success, threat and choice against SkillCorner's own passing-option values
============================
SkillCorner's dynamic events hold, for every passing option of a player possession (whether the pass went to him or not), its own
models' values, xpass_completion (pass completion model), xthreat (chance of a goal within 10 s if he received a completed pass) and
passing_option_score (receiver model, how likely he is the target). Our model splits the danger of a pass over the receivers the same
way, reception probability p, threat V and choice probability w (acup.explain). This puts the two side by side on the analysed passes
(results/engine), with the defence where it stood, as an outside yardstick that we did not fit to.
Each passing option of the pass's possession (associated_player_possession_event_id = the pass's event_id) is paired with our row
for the same player at the release frame; a player we do not list (offside, or the passer) has no pair. SkillCorner computes a served
option's values at the pass and an unserved option's at its own most likely passing moment (peak_passing_option_frame, Dynamic Events
CSV Specifications 2025-02-16, "Passing Moment Frame Selection"), so the gap to our release frame is reported and every number is
given again for the pairs within FRAME_NEAR frames (0.5 s).
For each pair of measures (p and xpass_completion, V and xthreat, w and passing_option_score)
  overall   Spearman correlation over all pairs, with a match bootstrap interval (2,000 draws, seed 7, as acup.evidence)
  within    on passes with at least three pairs, Kendall's tau-b between the two orderings of that pass's options, averaged within
            each match and then over the matches (bootstrap over matches), and how often both put the same option first
  distance  both sides depend on the distance from the ball, so the partial Spearman given that distance (ranks regressed linearly
            on the rank of the distance, residuals correlated) and the Spearman inside distance bands; and given the receiver's place
            (distance from the ball, how far up the pitch, how far from the long axis), which leaves what the defence and the
            other attackers change. A linear fit on ranks leaves some of the place in, so the place is also taken out flexibly, each
            rank minus its mean over the KNN nearest other pairs in (x, y, distance), residuals correlated (knn_place; residuals
            computed once, the bootstrap over matches on them). Our threat is a function of the place alone, so its knn_place is
            the check of how much place this leaves in. knn_pass does the same with the ball's place and the receiver's held fixed
            together (four dimensions, (ball x, ball y, receiver x, receiver y) in the attacking direction, the KNN nearest pairs), so
            the pass's length and direction are fixed too and what is left comes mainly from where the other players are and how
            they move
Our threat is a surface of the receiver's place only and does not move with the defence; our p and w do.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, <ACUP_DATA>/matches/<match>/<match>_dynamic_events.csv
Output  results/robust/sc_agree/pairs.jsonl (one row per pair) and summary.json, which acup.evidence reads into numbers.json
        (keys sc_agree.*)

Usage
  ACUP_DATA=~/Data/sports_data_media/skillcorner_opendata PYTHONPATH=src OMP_NUM_THREADS=1 python -u -m acup.sc_agree   (about a minute)
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import kendalltau, rankdata, spearmanr

from .danger import load_model
from .data import data_root, final_third, load_passes
from .explain import explain
from .scene import scene_from_record

PAIRS = (('p', 'xpass_completion', 'success'), ('V', 'xthreat', 'threat'), ('w', 'passing_option_score', 'choice'))
FRAME_NEAR = 5
KNN = 40
BANDS = ((0, 10), (10, 20), (20, 30), (30, 200))
N_BOOT, SEED = 2000, 7


def collect(R, root):
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    keys = [(e['match'], e['event_id']) for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))]
    M = load_model()
    out, counts = [], defaultdict(int)
    for mid in sorted({k[0] for k in keys}):
        ev = pd.read_csv(Path(root) / 'matches' / str(mid) / f'{mid}_dynamic_events.csv', low_memory=False,
                         usecols=['event_type', 'player_id', 'targeted', 'xpass_completion', 'xthreat', 'passing_option_score',
                                  'peak_passing_option_frame', 'associated_player_possession_event_id'])
        po = ev[ev.event_type == 'passing_option']
        by = {k: g for k, g in po.groupby('associated_player_possession_event_id')}
        for k in [k for k in keys if k[0] == mid]:
            r = passes[k]
            sc = scene_from_record(r)
            rows = {q['id']: q for q in explain(sc, M)['rows']}
            place = {int(i): (float(sc.sgn * a[0]), float(sc.sgn * a[1])) for i, a in zip(sc.att_ids, sc.att)}   # turned to the attacking direction
            g = by.get(k[1])
            counts['passes'] += 1
            if g is None:
                counts['passes_without_options'] += 1
                continue
            for o in g.itertuples(index=False):
                counts['options'] += 1
                q = rows.get(int(o.player_id))
                if q is None:
                    counts['options_not_ours'] += 1
                    continue
                if any(pd.isna(x) for x in (o.xpass_completion, o.xthreat, o.passing_option_score)):
                    counts['options_empty'] += 1
                    continue
                gap = None if pd.isna(o.peak_passing_option_frame) else int(r['frame'] - o.peak_passing_option_frame)
                out.append(dict(match=mid, event_id=k[1], player=int(o.player_id), targeted=bool(o.targeted), frame_gap=gap,
                                p=q['p'], V=q['V'], w=q['w'], d=q['d'], x=place[int(o.player_id)][0], y=place[int(o.player_id)][1], bx=float(sc.sgn * sc.bx), by=float(sc.sgn * sc.by),
                                xpass_completion=float(o.xpass_completion), xthreat=float(o.xthreat), passing_option_score=float(o.passing_option_score)))
            counts['our_rows'] += len(rows)
        print(f'  match {mid}: {len(out)} pairs so far', flush=True)
    return out, dict(counts)


def _boot_matches(ms, rng):
    return [rng.choice(len(ms), len(ms)) for _ in range(N_BOOT)]


def _ci(v):
    v = [x for x in v if np.isfinite(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


def partial_spearman(x, y, z):
    """Spearman correlation of x and y given z (one array or a list of arrays), the ranks of x and y each regressed linearly on the
    ranks of z, residuals correlated."""
    rx, ry = rankdata(x), rankdata(y)
    zs = z if isinstance(z, list) else [z]
    A = np.column_stack([np.ones(len(rx))] + [rankdata(v) for v in zs])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def knn_resid(v, Z, k=KNN):
    """v minus its mean over the k nearest other pairs in Z (leave one out), what the receiver's place does not explain."""
    _, nb = cKDTree(Z).query(Z, k=k + 1)
    return v - v[nb[:, 1:]].mean(1)


def block(P):
    """The three comparisons on a list of pairs."""
    match = np.array([q['match'] for q in P]); ms = sorted(set(match.tolist()))
    idx = {m: np.where(match == m)[0] for m in ms}
    rng = np.random.default_rng(SEED); draws = _boot_matches(ms, rng)
    d = np.array([q['d'] for q in P]); px = np.array([q['x'] for q in P]); py = np.array([q['y'] for q in P])
    by_pass = defaultdict(list)
    for i, q in enumerate(P):
        by_pass[(q['match'], q['event_id'])].append(i)
    multi = {k: v for k, v in by_pass.items() if len(v) >= 3}
    Z = np.column_stack([px, py, d])   # the receiver's place (metres, attacking direction) and his distance from the ball
    Zp = np.column_stack([[q['bx'] for q in P], [q['by'] for q in P], px, py])   # the ball's place and the receiver's: the pass itself held fixed
    out = dict(n_pairs=len(P), n_passes=len(by_pass), n_matches=len(ms), n_passes_3plus=len(multi),
               distance_median_m=float(np.median(d)))
    for ours, theirs, name in PAIRS:
        x = np.array([q[ours] for q in P]); y = np.array([q[theirs] for q in P])
        e = dict(spearman=float(spearmanr(x, y)[0]))
        e['spearman_ci'] = _ci([spearmanr(x[np.concatenate([idx[ms[j]] for j in b])], y[np.concatenate([idx[ms[j]] for j in b])])[0] for b in draws])
        # within a pass: the two orderings of the same options at the same moment
        taus = defaultdict(list); top_same = []
        for k, ii in multi.items():
            t = kendalltau(x[ii], y[ii])[0]
            if np.isfinite(t):
                taus[k[0]].append(t)
            top_same.append(int(np.argmax(x[ii]) == np.argmax(y[ii])))
        mm = [m for m in ms if taus[m]]
        per_match = np.array([np.mean(taus[m]) for m in mm])
        e['within_tau'] = float(per_match.mean()) if len(mm) else None
        e['within_tau_ci'] = _ci([per_match[rng.choice(len(mm), len(mm))].mean() for _ in range(N_BOOT)]) if len(mm) else None
        e['within_matches_tau_above_0'] = int(np.sum(per_match > 0))
        e['within_top_same'] = float(np.mean(top_same)) if top_same else None
        e['within_top_same_chance'] = float(np.mean([1 / len(ii) for ii in multi.values()])) if multi else None
        # the part that does not come from the distance to the ball
        e['partial_spearman_given_distance'] = partial_spearman(x, y, d)
        e['partial_spearman_given_distance_ci'] = _ci([partial_spearman(x[s], y[s], d[s]) for b in draws for s in [np.concatenate([idx[ms[j]] for j in b])]])
        pl = lambda s_: [d[s_], px[s_], np.abs(py[s_])]   # noqa: E731
        e['partial_spearman_given_place'] = partial_spearman(x, y, pl(np.arange(len(P))))
        e['partial_spearman_given_place_ci'] = _ci([partial_spearman(x[s_], y[s_], pl(s_)) for b in draws for s_ in [np.concatenate([idx[ms[j]] for j in b])]])
        ex_, ey_ = knn_resid(rankdata(x), Z), knn_resid(rankdata(y), Z)
        e['knn_place'] = float(np.corrcoef(ex_, ey_)[0, 1])
        e['knn_place_ci'] = _ci([np.corrcoef(ex_[s_], ey_[s_])[0, 1] for b in draws for s_ in [np.concatenate([idx[ms[j]] for j in b])]])
        ex_, ey_ = knn_resid(rankdata(x), Zp), knn_resid(rankdata(y), Zp)
        e['knn_pass'] = float(np.corrcoef(ex_, ey_)[0, 1])
        e['knn_pass_ci'] = _ci([np.corrcoef(ex_[s_], ey_[s_])[0, 1] for b in draws for s_ in [np.concatenate([idx[ms[j]] for j in b])]])
        e['bands'] = {f'{lo}-{hi}': dict(n=int(np.sum((d >= lo) & (d < hi))), spearman=float(spearmanr(x[(d >= lo) & (d < hi)], y[(d >= lo) & (d < hi)])[0]) if np.sum((d >= lo) & (d < hi)) > 10 else None)
                      for lo, hi in BANDS}
        e['spearman_ours_with_distance'] = float(spearmanr(x, d)[0]); e['spearman_theirs_with_distance'] = float(spearmanr(y, d)[0])
        out[name] = e
    return out


def summary(P, counts):
    gaps = np.array([q['frame_gap'] for q in P if q['frame_gap'] is not None])
    tg = np.array([q['frame_gap'] for q in P if q['frame_gap'] is not None and q['targeted']])
    s = dict(counts=counts, frame_near=FRAME_NEAR,
             frame_gap=dict(n=int(len(gaps)), median_abs=float(np.median(np.abs(gaps))), share_0=float(np.mean(gaps == 0)),
                            share_within_near=float(np.mean(np.abs(gaps) <= FRAME_NEAR)), share_within_10=float(np.mean(np.abs(gaps) <= 10)),
                            targeted_share_0=float(np.mean(tg == 0)) if len(tg) else None, n_targeted=int(len(tg))),
             all=block(P), near=block([q for q in P if q['frame_gap'] is not None and abs(q['frame_gap']) <= FRAME_NEAR]),
             unserved_near=block([q for q in P if not q['targeted'] and q['frame_gap'] is not None and abs(q['frame_gap']) <= FRAME_NEAR]))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--summary', action='store_true', help='only the summary, from pairs.jsonl')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'sc_agree'; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.summary:
        P = [json.loads(l) for l in open(out / 'pairs.jsonl')]; counts = json.loads((out / 'summary.json').read_text())['counts']
    else:
        P, counts = collect(R, data_root())
        with open(out / 'pairs.jsonl', 'w') as f:
            for q in P:
                f.write(json.dumps(q) + '\n')
    s = summary(P, counts)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1)[:5000])
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
