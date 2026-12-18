"""
possession_moments.py, the one-defender advice at every second of a possession in the attacking third
============================
The moments of a real-world check that does not wait for a pass. In each of the 20 matches, one frame a second (frame numbers
that are multiples of 10) where a player_possession event of the team on the ball covers the frame (frame_start <= frame <=
frame_end, the later-starting event when two cover it), the ball is in that team's attacking third (the final_third rule of
acup.data, sgn * x > 17.5) and the frame and the frame 1 s earlier both have tracking in the same period. The player on the ball
is the passer. The scene is built as acup.data.extract_match builds the passes (positions rounded to 1 cm, velocity the
least-squares slope over the last 5 frames, speeds above 12 m/s set to 0, the state 1 s earlier setting the centre of each
reachable disc; the ball where the player on the ball stands when the tracking has no ball) through acup.api.record_from_arrays.
For each of the up to 6 outfield defenders nearest the ball that have a state 1 s earlier, acup.engine.solve_single (the page's
one-defender tool, 1 m grid, one round) gives the static spot S and the robust spot R, the other players standing where they
stood.
Labels  lead_to_shot, SkillCorner's label of the covering player_possession event (the label of the pass sample); box_3s,
whether within the next 3 s (frames + 1 to + 30) the ball is inside the penalty area being attacked (16.5 m deep, 40.32 m wide,
not past the goal line) in a frame covered by a player_possession event of the same team.

Input   the match files under ACUP_DATA (match.json, dynamic_events.csv, tracking_extrapolated.jsonl) for extract;
        results/robust/moments_h8/moments_in.jsonl for solve
Output  results/robust/moments_h8/moments_in.jsonl (one scene per moment) and extract_stats.json;
        results/robust/moments_h8/moments_h8.jsonl (one moment per line, its defenders in the format of the defs of
        results/engine, id, det, c, act, S, R) and run_info.json

Usage
  ACUP_DATA=... PYTHONPATH=src python -u -m acup.possession_moments extract [--matches 1874553]
  PYTHONPATH=src python -u -m acup.possession_moments solve --workers 12 [--matches 1874553]
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .api import record_from_arrays
from .danger import load_model
from .data import BACK, FPS, PREV, _velocity_or_zero, data_root, match_ids
from .engine import solve_single
from .scene import scene_from_record

EVERY = 10                     # one frame a second
N_DEF = 6                      # the outfield defenders nearest the ball that get advice
AHEAD = 30                     # 3 s for box_3s
BOX_DEPTH, BOX_HALF_WIDTH = 16.5, 20.16
OUT = Path('results') / 'robust' / 'moments_h8'
_M = None


def _init():
    global _M
    _M = load_model()


def scan_frames(path, full, ball_only):
    """Frames in full parsed whole; frames in ball_only kept as (x, y) of the ball (None when the tracking has none)."""
    out, balls = {}, {}
    with open(path, 'rb') as f:
        for line in f:
            i = line.find(b',')
            fr = int(line[10:i])
            if fr in full:
                out[fr] = json.loads(line)
            elif fr in ball_only:
                b = json.loads(line)['ball_data']
                balls[fr] = None if b.get('x') is None else (b['x'], b['y'])
    for fr, g in out.items():
        b = g['ball_data']
        balls[fr] = None if b.get('x') is None else (b['x'], b['y'])
    return out, balls


def extract_match(mid, root):
    d = root / 'matches' / str(mid)
    match = json.loads((d / f'{mid}_match.json').read_text())
    home = match['home_team']['id']; half = match['pitch_length'] / 2
    roles = {p['id']: dict(team='home' if p['team_id'] == home else 'away', gk=p['player_role']['acronym'] == 'GK') for p in match['players']}
    ev = pd.read_csv(d / f'{mid}_dynamic_events.csv', low_memory=False)
    for pid, tid in ev[['player_id', 'team_id']].dropna().drop_duplicates().itertuples(index=False):   # roster fill, as acup.data
        if int(pid) not in roles:
            roles[int(pid)] = dict(team='home' if int(tid) == home else 'away', gk=False)
    pp = ev[ev.event_type == 'player_possession'].sort_values('frame_start', kind='mergesort')
    cover, team_at, n_overlap = {}, {}, 0   # frame -> the covering event (the later-starting one wins), and the team on the ball
    for r in pp.itertuples():
        team = roles[int(r.player_id)]['team']
        for f in range(int(r.frame_start), int(r.frame_end) + 1):
            if f in team_at:
                n_overlap += 1
            team_at[f] = team
            if f % EVERY == 0:
                cover[f] = r
    wanted = {f + j for f in cover for j in range(-BACK - PREV, 1)}
    ahead = {f + j for f in cover for j in range(1, AHEAD + 1)} - wanted
    frames, balls = scan_frames(d / f'{mid}_tracking_extrapolated.jsonl', wanted, ahead)
    out, skip = [], dict(no_tracking=0, other_period=0, not_final_third=0, no_carrier=0)
    for f in sorted(cover):
        r = cover[f]
        g, g0 = frames.get(f), frames.get(f - PREV)
        if not g or not g0 or not g['player_data'] or not g0['player_data']:
            skip['no_tracking'] += 1; continue
        if g['period'] != g0['period'] or g['period'] != int(r.period):
            skip['other_period'] += 1; continue
        carrier = int(r.player_id); team = roles[carrier]['team']
        sgn = 1.0 if r.attacking_side == 'left_to_right' else -1.0
        pl = {p['player_id']: p for p in g['player_data'] if p['player_id'] in roles}
        if carrier not in pl:
            skip['no_carrier'] += 1; continue
        bx, by = (pl[carrier]['x'], pl[carrier]['y']) if g['ball_data'].get('x') is None else (g['ball_data']['x'], g['ball_data']['y'])
        bx, by = round(bx, 2), round(by, 2)
        if not sgn * bx > 17.5:
            skip['not_final_third'] += 1; continue

        def state(at, ids):   # x, y, vx, vy at frame at, velocity over the 5 frames up to it, as acup.data
            h = {}
            for j in range(-BACK, 1):
                q = frames.get(at + j)
                if q is None:
                    continue
                for p in q['player_data']:
                    h.setdefault(p['player_id'], []).append((j / FPS, p['x'], p['y']))
            now = {p['player_id']: p for p in frames[at]['player_data']}
            s = {}
            for pid in ids:
                if pid in now:
                    vx, vy = _velocity_or_zero(h[pid])
                    s[pid] = [round(now[pid]['x'], 2), round(now[pid]['y'], 2), round(vx, 2), round(vy, 2)]
            return s
        ids = list(pl)
        s1, s0 = state(f, ids), state(f - PREV, ids)
        att_ids = [p for p in ids if roles[p]['team'] == team]; def_ids = [p for p in ids if roles[p]['team'] != team]
        nan4 = [np.nan] * 4
        rec = record_from_arrays(
            [s1[p] for p in att_ids], [s1[p] for p in def_ids], (bx, by), att_ids.index(carrier), sgn,
            attackers_prev=[s0.get(p, nan4) for p in att_ids], defenders_prev=[s0.get(p, nan4) for p in def_ids],
            defending_keeper=next((i for i, p in enumerate(def_ids) if roles[p]['gk']), None),
            attacking_keeper=next((i for i, p in enumerate(att_ids) if roles[p]['gk']), None),
            attacker_ids=att_ids, defender_ids=def_ids, detected=[bool(pl[p]['is_detected']) for p in att_ids + def_ids],
            match=mid, event_id=f'{r.event_id}@{f}')
        rec['frame'] = f; rec['period'] = int(r.period)
        box = False
        for j in range(1, AHEAD + 1):
            b = balls.get(f + j)
            if b is not None and team_at.get(f + j) == team and half - BOX_DEPTH <= sgn * b[0] <= half and abs(b[1]) <= BOX_HALF_WIDTH:
                box = True; break
        out.append(dict(match=mid, frame=f, period=int(r.period), event_id=r.event_id, carrier=carrier, sgn=sgn, ball=rec['ball'],
                        lead_to_shot=bool(r.lead_to_shot) if pd.notna(r.lead_to_shot) else False, box_3s=box, record=rec))
    return out, dict(match=mid, covered_seconds=len(cover), moments=len(out), overlap_frames=n_overlap, **skip)


def extract(a):
    root = data_root(); out = Path(a.results) / 'robust' / 'moments_h8'; out.mkdir(parents=True, exist_ok=True)
    ids = [m for m in match_ids(root) if not a.matches or m in a.matches]
    t0 = time.time(); stats = []; n = 0
    with open(out / 'moments_in.jsonl', 'w') as fo:
        for k, mid in enumerate(ids, 1):
            rows, st = extract_match(mid, root)
            for q in rows:
                fo.write(json.dumps(q) + '\n')
            n += len(rows); stats.append(st)
            el = time.time() - t0
            print(f'[{k}/{len(ids)}] {mid} {st}  total {n}  {el:.0f} s, about {el / k * (len(ids) - k):.0f} s left', flush=True)
    (out / 'extract_stats.json').write_text(json.dumps(stats, indent=1))
    print(f'{n} moments written to {out / "moments_in.jsonl"} in {time.time() - t0:.0f} s', flush=True)


def solve_moment(m):
    r = m['record']
    sc = scene_from_record(r)
    de = sc.def_
    cand = sorted((math.hypot(de[k, 0] - sc.bx, de[k, 1] - sc.by), k) for k in range(de.shape[0]) if not sc.def_gk[k] and int(sc.def_ids[k]) in sc.prev)[:N_DEF]
    defs = []
    for dist, k in cand:
        o = solve_single(r, _M, int(sc.def_ids[k]))
        defs.append(dict(id=int(sc.def_ids[k]), det=bool(sc.def_det[k]), ball_m=float(dist), c=o['center'], act=[float(de[k, 0]), float(de[k, 1])],
                         S=o['S'][1:], R=o['R'][1:], D0=float(o['D0']), BR0=float(o['BR0']), D_S=float(o['S'][0]), BR_S=float(o['sBR']), BR_R=float(o['R'][0])))
    keep = ('match', 'frame', 'period', 'event_id', 'carrier', 'sgn', 'ball', 'lead_to_shot', 'box_3s')
    n_out = int(sum(1 for k in range(de.shape[0]) if not sc.def_gk[k]))
    return dict(**{k: m[k] for k in keep}, n_def=len(defs), n_def_outfield=n_out, defs=defs)


def solve(a):
    out = Path(a.results) / 'robust' / 'moments_h8'
    ms = [json.loads(l) for l in open(out / 'moments_in.jsonl')]
    if a.matches:
        ms = [m for m in ms if m['match'] in a.matches]
    fout = out / 'moments_h8.jsonl'; done = set()
    if fout.exists():
        for line in open(fout):
            try:
                q = json.loads(line); done.add((q['match'], q['frame']))
            except json.JSONDecodeError:
                pass
    jobs = [m for m in ms if (m['match'], m['frame']) not in done]
    print(f'{len(ms)} moments ({len(ms) - len(jobs)} already done), {a.workers} processes', flush=True)
    _init(); solve_moment(jobs[0]) if jobs else None   # compile once in the main process, the workers read the numba cache
    t0 = time.time(); n = 0; nd = 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
        futs = [ex.submit(solve_moment, m) for m in jobs]
        for fu in as_completed(futs):
            q = fu.result(); f.write(json.dumps(q) + '\n'); f.flush(); n += 1; nd += q['n_def']
            if n % 200 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} moments, {nd} defenders  {el:.0f} s, {el / n * a.workers:.2f} process-s a moment, about {el / n * (len(jobs) - n):.0f} s left', flush=True)
    rows = sum(1 for _ in open(fout))
    info = dict(moments=rows, seconds=round(time.time() - t0, 1), workers=a.workers, matches=a.matches or 'all')
    (out / ('run_info.json' if not a.matches else f'run_info_{"_".join(map(str, a.matches))}.json')).write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('extract', 'solve'))
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--matches', type=int, nargs='*')
    a = ap.parse_args()
    extract(a) if a.step == 'extract' else solve(a)


if __name__ == '__main__':
    main()
