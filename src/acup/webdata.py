"""
webdata.py, pack the tracking data, pass records and what-if results into the data files used by the interactive page
============================
The competition rules do not allow the repository to contain data, so this script generates these files locally and puts them in web/data/, which git ignores. All are .js (the page loads them with script tags,
so double-clicking index.html and opening it through file:// also works, since browsers do not allow fetch of local files under file://).
  index.js              overview of the 20 matches, every attacking-third pass that has a what-if result (one row per pass, can be picked by match and by case class), the three model parameter sets,
                        the facts the page quotes (from results/evidence/numbers.json), the six-radius table of the four set-ups, and the moments of the play page round
                        by round (ROUNDS) with their Python single-defender results, the plan of each being the robust plan for him alone, and mechanism
                        details (results/converged/moments, acup.moments; results/converged/single_blend, acup.single_blend)
  matches/<match>.js    for each pass of this match, a 10 frames per second clip from 6 s before the pass to 3 s after it (if a shot or goal follows, up to 2.5 s after the outcome, 12 s at most; overlapping clips are merged, integer centimetres), the roster, kit colours, possession events,
                        the full record of each pass (same decimals as passes.jsonl, reads back as the same float64), and the full-precision Python what-if result
  pose/<match>/<event>.js  for the two matches with pose data, 12.5 frames per second skeletons over the same time window of each pass (the official 29 joints, stored relative to the hip midpoint as int8, 1.5 cm per step)
  pitch_<length>.js     pitch drawn by mplsoccer (texture PNG and line SVG, both as data URLs), one each for pitch length 104, 105 and 106 m; --pitch-only redraws only these three
  selfcheck.js          reference values for the self-check, staying put, the tool's spots and the planned spots of 12 scenes judged in pure mode at their stored positions, which the page re-judges bit for bit
The what-if results come from results/engine (the converged search, acup.promote) and, for the robust plan, from
results/robust/blend_plan/per_pass_lam0.5.jsonl (acup.blend_plan), with the values judged again in pure mode (results/converged/
web_judged.jsonl and web_judged_lam0.5.jsonl, acup.webjudge) and the single-defender analysis of results/converged/single
(acup.converged_single). The page's 'Planned for the reaction' is the robust plan (lam 0.5) everywhere, in the six-defender view
and, for one defender, in the game's moments and with one defender moved in the full view, the robust plan for him alone
(acup.single_blend, results/converged/single_blend, every single-defender case).
The file size limits are written in LIMITS, and the script exits with an error if one is exceeded.

Pose conventions (SkillCorner data/bodypose/README.md). Pose is 25 frames per second, tracking is 10 frames per second, pose frame = 2.5 times the tracking frame. Joint xy are in pitch coordinates,
z is accurate only relative to the player's centre of mass; the joint order and the skeleton links are copied from the official src/data/pose_loading.py. This page's own handling: each pose frame has 32 people, filtered to the people on the pitch in the tracking at the same moment;
when the lowest foot joint is below the ground, the whole person is lifted so that the soles are at 0.

Placement of restarts (restarts, used only for drawing, not in any computation). In the tracking, the ball at a restart is sometimes not at the position set by the rules (of 52 corners in the clips, 27 are off by more than 1 m, 7 by more than 5 m, up to 9.8 m),
and the taker events do not record it either. For each restart in the clips this finds the kick frame (the frame where the ball goes from slow to fast), the taker (the player of the restarting team closest to the ball) and the rule position (corner arc, touchline, six-yard box, centre spot, penalty spot).
The page draws the ball and the taker at the rule position, and after the kick merges back into the tracking before the reception, and this stretch is drawn dashed. A free kick has no fixed position in the rules, so only the taker is found and the ball is not moved.
If the taker has a possession event of their own, the end of that possession is the kick, often the pass frame of a scene. The model uses the tracking at that moment and the ball is not moved, only the rule position is marked beside it with a dashed line.

Input  results/passes.jsonl, prev_states.jsonl, engine/, robust/blend_plan/per_pass_lam0.5.jsonl, converged/ (web_judged.jsonl, web_judged_lam0.5.jsonl,
       single/, single_blend/, moments/), evidence/, <data dir>/matches and bodypose/raw, src/acup/params
Output  the files above under web/data/

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.webdata --results results --out web/data
  (set ACUP_DATA to use another data directory)
"""
import argparse
import base64
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .cases import FEATURED
from .danger import load_model
from .data import data_root, final_third, load_frames, load_passes
from .fpmath import MODE

PRE, POST = 60, 30                    # 6 s before the pass, 3 s after (frames)
POST_MAX, SHOT_TAIL = 120, 25          # if a shot follows, the clip runs to 2.5 s after the shot (time for the ball to reach the goal), at most 12 s after the pass
GOAL_AFTER = ('goal_for', 'goal_against')   # values of game_interruption_after that mean a goal
# Restart before this possession. The second number 1 means this side took it, 0 means the other side took it and this side intercepted. After a goal it is a kick-off from the centre
RESTART = {f'{k}_{w}': (k, int(w == 'for')) for k in ('corner', 'free_kick', 'throw_in', 'goal_kick', 'penalty') for w in ('for', 'against')}
RESTART.update(goal_for=('kick_off', 0), goal_against=('kick_off', 1))   # goal_against means this side just conceded, so it takes the kick-off
RESTART_LOOK = 90                      # look back at most 9 s for the kick frame
RESTART_LEAD = 60                      # at most 6 s from the kick to the first reception
RESTART_LIMIT = dict(corner=12.0, throw_in=6.0, goal_kick=9.0, kick_off=9.0, penalty=7.0)     # farther than this many metres from the rule position, the kick frame is probably misidentified, so do not move
RESTART_MIN = dict(corner=1.0, throw_in=1.5, goal_kick=1.0, kick_off=1.0, penalty=1.0)         # do not move if the difference is smaller, it is normal tracking error
RESTART_REACH = 0.45                   # how far behind the ball the taker stands at the kick
NONE = -32768                         # means "none" in int16
LIMITS = dict(index=2.0, match=6.0, pose=1.5, total=350.0)       # megabytes

# Original text of the official src/data/pose_loading.py
JOINTS = ("nose", "neck", "lEye", "rEye", "lEar", "rEar",
          "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist", "rWrist",
          "lThumb", "rThumb", "lPinky", "rPinky",
          "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle",
          "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")
SKELETON = (("nose", "neck"), ("nose", "lEye"), ("nose", "rEye"),
            ("lEye", "lEar"), ("rEye", "rEar"),
            ("neck", "lShoulder"), ("neck", "rShoulder"), ("neck", "midHip"),
            ("lShoulder", "lElbow"), ("lElbow", "lWrist"),
            ("rShoulder", "rElbow"), ("rElbow", "rWrist"),
            ("lWrist", "lThumb"), ("lWrist", "lPinky"),
            ("rWrist", "rThumb"), ("rWrist", "rPinky"),
            ("midHip", "lHip"), ("midHip", "rHip"),
            ("lHip", "lKnee"), ("lKnee", "lAnkle"),
            ("rHip", "rKnee"), ("rKnee", "rAnkle"),
            ("lAnkle", "lHeel"), ("lAnkle", "lBigToe"), ("lBigToe", "lSmallToe"),
            ("rAnkle", "rHeel"), ("rAnkle", "rBigToe"), ("rBigToe", "rSmallToe"))
FEET = ("lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")
POSE_UNIT = 1.5                       # centimetres per step, int8 covers up to 1.9 m from the hip midpoint


def b64(a):
    return base64.b64encode(np.asarray(a).tobytes()).decode()


def jsdump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def write_js(path, call, *args):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'ACUP.{call}(' + ','.join(jsdump(a) for a in args) + ');\n', encoding='utf-8')
    return path.stat().st_size / 1e6


def _true(v):
    """lead_to_goal read by pandas may be a Python bool, a numpy bool or NaN."""
    return str(v) == 'True'


def segments(frames):
    """Merge sorted frame numbers into consecutive runs [[start, count], ...]."""
    out = []
    for f in frames:
        if out and f == out[-1][0] + out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([f, 1])
    return out


def clock_bases(mj):
    """[start frame, end frame, start second] of each half. The second half counts from minute 45, written the same way as time_start of the dynamic events."""
    bases = {1: 0, 2: 45 * 60, 3: 90 * 60, 4: 105 * 60}
    return [[p['start_frame'], p['end_frame'], bases.get(p['period'], 0)] for p in mj['match_periods']]


def clock_str(frame, periods):
    """Pass frame converted to mm:ss.s, computed the same way as the page clock (10 frames per second, by half start second). The scene list and the scene descriptions both use it rather than the time_start of the event,
    the start time of the dynamic event, which is a fraction of a second to a few seconds before the pass frame."""
    for f0, f1, base in periods:
        if f0 <= frame <= f1:
            s = base + (frame - f0) / 10
            m = int(s // 60)
            return f'{m}:{s - m * 60:04.1f}'
    return ''


def rule_spot(kind, x, y, L, W):
    """Kick position set by the rules. A corner is in the arc inside the corner flag, a throw-in on the touchline, a goal kick in the six-yard box, a kick-off at the centre spot, a penalty on the penalty spot. A free kick has no fixed position."""
    sx, sy = (1.0 if x >= 0 else -1.0), (1.0 if y >= 0 else -1.0)
    if kind == 'corner':
        return sx * (L / 2 - 0.6), sy * (W / 2 - 0.6)
    if kind == 'throw_in':
        return x, sy * W / 2
    if kind == 'goal_kick':
        return sx * min(L / 2 - 0.5, max(L / 2 - 5.5, abs(x))), sy * min(7.32 / 2 + 5.5, abs(y))
    if kind == 'kick_off':
        return 0.0, 0.0
    if kind == 'penalty':
        return sx * (L / 2 - 11), 0.0
    return None


def restart_rows(pp, frames, roster, rindex, L, W, wanted):
    """Restarts in the clips, one per row, used by the page to place the ball and the taker. See stageRestarts in app.js for the field order."""
    rows = []
    ends = np.sort(pp.frame_end.values.astype(int))
    for r in pp[pp.game_interruption_before.isin(list(RESTART))].itertuples():
        kind, isfor = RESTART[r.game_interruption_before]
        f1 = int(r.frame_start)
        if not any(f in wanted for f in range(f1 - RESTART_LOOK - 30, f1 + 26)):
            continue
        idx = np.arange(f1 - RESTART_LOOK, f1 + 1)
        B = np.full((len(idx), 2), np.nan)
        for k, f in enumerate(idx):
            b = frames[f]['ball_data'] if f in frames else {}
            if b.get('x') is not None:
                B[k] = b['x'], b['y']
        v = np.full(len(idx), np.nan)
        v[1:-1] = np.hypot(*(B[2:] - B[:-2]).T) / 0.2
        v[-1] = np.hypot(*(B[-1] - B[-2])) / 0.1

        # The taker has this possession himself (the ball is still, he stands beside it, and the end of this possession is the kick). This moment is often the pass frame of a scene; the model uses the tracking here, so the ball cannot be moved, and only the rule position is marked beside it
        c = lambda a: round(float(a), 2)
        fe = int(r.frame_end)
        at = {p['player_id']: p for p in frames[f1]['player_data']} if f1 in frames else {}
        me = at.get(int(r.player_id)) if not pd.isna(r.player_id) else None
        if me is not None and not np.isnan(B[-1]).any() and np.hypot(me['x'] - B[-1][0], me['y'] - B[-1][1]) <= 3.5 and np.nanmedian(v[-11:]) < 3:
            mx, my = np.nanmedian(B[-11:], axis=0)
            q = rule_spot(kind, mx, my, L, W)
            if q is not None:
                e = float(np.hypot(mx - q[0], my - q[1]))
                bfe = frames[fe]['ball_data'] if fe in frames else {}
                # It counts as a kick only if the ball stays still until he kicks it; if the ball has already gone, he is dribbling after a reception, so no mark. Also no mark if the difference is small
                still = bfe.get('x') is not None and np.hypot(bfe['x'] - mx, bfe['y'] - my) <= 2.5
                if still and 2.5 <= e <= RESTART_LIMIT[kind]:
                    rows.append([fe, f1, fe, kind, -1, c(q[0]), c(q[1]), round(e, 1), 2, f1 - 15, fe, 0, 0, 0, 0, c(mx), c(my), 0])
            continue

        # Kick frame. Look back from the reception for where the ball goes from slow to fast, and take the latest one close enough to the rule position
        kick, spot, err = None, None, 0.0
        for i in range(len(idx) - 4, 3, -1):
            prev3 = v[i - 3:i]
            if not (v[i] >= 4) or np.any(prev3 >= 4) or np.isnan(B[i]).any():
                continue
            if f1 - idx[i] > RESTART_LEAD:
                break
            j = min(i + 10, len(idx) - 1)
            if not np.nanmax(np.hypot(*(B[i:j + 1] - B[i]).T)) >= 2:
                continue
            if not np.hypot(*(B[-1] - B[i])) / max(0.1, (f1 - idx[i]) / 10) >= 3:      # average speed up to the reception is too slow, so someone is placing the ball, not kicking
                continue
            still = B[max(0, i - 20):i + 1]
            mx, my = np.nanmedian(still, axis=0)
            q = rule_spot(kind, mx, my, L, W)
            if q is None:
                kick, spot, err = i, None, 0.0
                break
            e = float(np.hypot(mx - q[0], my - q[1]))
            if e <= RESTART_LIMIT[kind]:
                kick, spot, err = i, q, e
                break
        if kick is None:
            continue
        fk = int(idx[kick])
        k0 = B[kick]
        end = B[-1] if not np.isnan(B[-1]).any() else k0

        # Taker. The player of the restarting team closest to the ball at the kick frame, excluding the receiver for now. For corners and throw-ins the goalkeeper is excluded
        side = roster[rindex[int(r.player_id)]]['team'] if not pd.isna(r.player_id) and int(r.player_id) in rindex else None
        team = side if isfor else ({'home': 'away', 'away': 'home'}.get(side))
        best = (1e9, None, None)
        for p in frames[fk]['player_data'] if fk in frames else []:
            if p['player_id'] not in rindex:
                continue
            ro = roster[rindex[p['player_id']]]
            if ro['team'] != team or p['player_id'] == r.player_id or (ro['role'] == 'GK' and kind in ('corner', 'throw_in', 'kick_off', 'penalty')):
                continue
            d = float(np.hypot(p['x'] - k0[0], p['y'] - k0[1]))
            if d < best[0]:
                best = (d, rindex[p['player_id']], (p['x'], p['y']))
        dt, taker, t0 = best

        prev_end = ends[ends < f1]
        prev_end = int(prev_end[-1]) if len(prev_end) else -10 ** 9
        room = prev_end + 1 < fk - 3
        staged = bool(spot is not None and err >= RESTART_MIN[kind] and room and f1 - fk >= 3)
        contact = np.array(spot, float) if staged else k0
        bd = contact - k0
        vec = end - contact
        dir_ = vec / max(np.hypot(*vec), 1e-6)
        act = kind != 'throw_in'
        if taker is None or dt > (14.0 if staged else 6.0) or not room or fe - fk < 3:
            taker, act = -1, False
        if kind == 'throw_in':
            td = bd if staged and taker >= 0 else np.zeros(2)
        elif taker >= 0:
            td = contact - dir_ * RESTART_REACH - np.array(t0)
        else:
            td = np.zeros(2)
        # After the kick, merge back into the tracking before the first pass. If it cannot be done in time (peak above 9 m/s), leave this player alone so that he does not slide on screen
        if taker >= 0 and np.hypot(*td) * 1.5 / max(0.1, (min(fk + 25, fe) - fk) / 10) > 9:
            taker, act, td = -1, False, np.zeros(2)
        rf = max(fk - 30, prev_end + 1)
        rt = max(fk - 15, min(fk - 1, rf + 10))
        rows.append([fk, f1, min(fk + 25, fe), kind, -1 if taker is None else taker,
                     None if spot is None else c(contact[0]), None if spot is None else c(contact[1]), round(err, 1), int(staged), rf, rt,
                     c(bd[0]), c(bd[1]), c(td[0]), c(td[1]), c(end[0]), c(end[1]), int(act)])
    return rows


def post_of(r, shots):
    """How many frames after the pass the clip of this pass runs. A pass that led to a shot runs a little past the shot so that the outcome can be seen."""
    later = [f for f, g in shots if r['frame'] <= f <= r['frame'] + POST_MAX and (r.get('lead_to_shot') or g)]
    return min(POST_MAX, max(POST, later[0] - r['frame'] + SHOT_TAIL)) if later else POST


def build_match(mid, recs, res, prev, root, cat):
    """Content of the data file of one match, and the rows of this match in index."""
    d = root / 'matches' / str(mid)
    mj = json.loads((d / f'{mid}_match.json').read_text())
    home = mj['home_team']['id']
    ev = pd.read_csv(d / f'{mid}_dynamic_events.csv', low_memory=False)
    pp = ev[ev.event_type == 'player_possession'].sort_values('frame_start')

    # The clip must reach the outcome. The outcome is a shot, or the match being interrupted by a goal after this possession (for one goal the last possession is recorded as a pass, event 789 of 1925299)
    ended = pp[(pp.end_type == 'shot') | pp.game_interruption_after.isin(GOAL_AFTER)]
    shots = sorted((int(f), g in GOAL_AFTER) for f, g in zip(ended.frame_end.values, ended.game_interruption_after.values))
    wanted = set()
    for r in recs:
        wanted.update(range(r['frame'] - PRE, r['frame'] + post_of(r, shots) + 1))
    # The kick frame of a restart has to be searched backwards, so read these extra frames, which are not in the clips
    look = set()
    for f1, fe in pp[pp.game_interruption_before.isin(list(RESTART))][['frame_start', 'frame_end']].astype(int).itertuples(index=False):
        if any(f in wanted for f in range(f1 - RESTART_LOOK - 30, f1 + 26)):
            look.update(range(f1 - RESTART_LOOK, f1 + 1))
            look.add(fe)
    frames = load_frames(d / f'{mid}_tracking_extrapolated.jsonl', wanted | look)
    fs = sorted(f for f in frames if f in wanted and (frames[f]['player_data'] or frames[f]['ball_data'].get('x') is not None))

    roster, rindex = [], {}

    def add_player(pid, name, number, role, team):
        rindex[pid] = len(roster)
        roster.append(dict(id=pid, name=name, number=number, role=role, team=team))
    for p in mj['players']:
        add_player(p['id'], p['short_name'], p['number'], p['player_role']['acronym'], 'home' if p['team_id'] == home else 'away')
    # A few players are in the events and the tracking but not in the match.json roster (acup.data handles it the same way), so use the name and team from the events
    for pid, nm, tid in ev[['player_id', 'player_name', 'team_id']].dropna().drop_duplicates().itertuples(index=False):
        if int(pid) not in rindex:
            add_player(int(pid), nm, 0, '', 'home' if int(tid) == home else 'away')
    assert len(roster) < 128, 'roster index must fit in 7 bits'

    ball, pn, pid_, pxy = [], [], [], []
    for f in fs:
        fr = frames[f]
        b = fr['ball_data']
        ball += [NONE, NONE, NONE] if b.get('x') is None else [round(b['x'] * 100), round(b['y'] * 100), NONE if b.get('z') is None else round(b['z'] * 100)]
        ball.append(int(bool(b.get('is_detected'))))
        ps = [p for p in fr['player_data'] if p['player_id'] in rindex]
        pn.append(len(ps))
        for p in ps:
            pid_.append(rindex[p['player_id']] | (128 if p['is_detected'] else 0))
            pxy += [round(p['x'] * 100), round(p['y'] * 100)]

    # Possession events, to write "who dribbles, who receives the pass" on the page, and to compute the attacking side at a given frame
    seg = segments(fs)
    keep = np.zeros(len(pp), dtype=bool)
    fsv, fev = pp.frame_start.values, pp.frame_end.values
    for s, n in seg:
        keep |= (fev >= s - 100) & (fsv <= s + n)
    pk = pp[keep]
    # Which possession was followed by a goal is read from game_interruption_after. goal_for is a goal for this side, goal_against is the ball put into its own goal (only once in all 20 matches, event 179 of 2016236, and the score matches).
    # lead_to_goal marks that this attack ended in a goal, and two shots in a row are both marked, so it cannot tell which shot scored
    poss = []
    for r in pk.itertuples():
        is_goal = {'goal_for': 1, 'goal_against': 2}.get(r.game_interruption_after, 0)
        pi = -1 if pd.isna(r.player_id) else rindex.get(int(r.player_id), -1)
        poss.append([int(r.frame_start), int(r.frame_end), pi,
                     -1 if pd.isna(r.player_targeted_id) else rindex.get(int(r.player_targeted_id), -1),
                     None if pd.isna(r.end_type) else r.end_type,
                     1.0 if r.attacking_side == 'left_to_right' else -1.0,
                     (0 if roster[pi]['team'] == 'home' else 1) if pi >= 0 else -1,
                     is_goal, int(_true(r.lead_to_goal)), *RESTART.get(r.game_interruption_before, (None, 0))])

    evm = pp.set_index('event_id')
    periods = clock_bases(mj)
    passes, rows = [], []
    for r in recs:
        q = res.get((mid, r['event_id']))
        if q is None:
            continue
        pv = prev[(mid, r['event_id'])]
        e = evm.loc[r['event_id']]
        side_home = roster[rindex[r['passer']]]['team'] == 'home'
        score = [int(e.team_score), int(e.opponent_team_score)] if side_home else [int(e.opponent_team_score), int(e.team_score)]
        flags = dict(shot=bool(r['lead_to_shot']), goal=_true(e.lead_to_goal), backfire=q['BR_S'] > q['BR0'] + 1e-9,
                     r_is_s=bool(q.get('R_is_S')), all_det=all(x['det'] for x in q['defs']) and all(x['det'] for x in q['recs']))
        rec = {k: r[k] for k in ('event_id', 'frame', 'period', 'sgn', 'ball', 'passer', 'target', 'y', 'players', 'players_prev')}
        rec['prev_states'] = {k: pv[k] for k in ('5', '15', '20')}
        passes.append(dict(rec=rec, post=post_of(r, shots), res={k: v for k, v in q.items() if k not in ('idx', 'match', 'event_id', 'frame', 'period', 'sgn', 'lead_to_shot', 'y')},
                           time=clock_str(r['frame'], periods), score=score, flags=flags))
        tags = [c for c, ids in cat.items() if (mid, r['event_id']) in ids]
        rows.append([mid, r['event_id'], r['frame'], clock_str(r['frame'], periods), rindex[r['passer']], rindex[r['target']], roster[rindex[r['passer']]]['team'],
                     round(q['D0'], 4), round(q['BR0'], 4), round(q['BR_S'], 4), round(q['BR_R'], 4),
                     int(flags['shot']), int(flags['goal']), int(flags['backfire']), int(flags['r_is_s']), tags, int(r['y'])])

    full = lambda t: t.get('name', t['short_name']).replace(' Football Club', ' FC').replace(' Soccer Club', ' SC')
    data = dict(id=mid, home=mj['home_team']['short_name'], away=mj['away_team']['short_name'], home_full=full(mj['home_team']), away_full=full(mj['away_team']),
                score=[mj['home_team_score'], mj['away_team_score']],
                date=mj['date_time'], stadium=mj['stadium']['name'] if mj.get('stadium') else None, L=mj['pitch_length'], W=mj['pitch_width'],
                kits=dict(home=dict(jersey=mj['home_team_kit']['jersey_color'], number=mj['home_team_kit']['number_color']),
                          away=dict(jersey=mj['away_team_kit']['jersey_color'], number=mj['away_team_kit']['number_color'])),
                roster=roster, periods=clock_bases(mj), seg=seg,
                ball=b64(np.array(ball, dtype=np.int16)), pn=b64(np.array(pn, dtype=np.uint8)), pid=b64(np.array(pid_, dtype=np.uint8)),
                pxy=b64(np.array(pxy, dtype=np.int16)), poss=poss, passes=passes,
                restarts=restart_rows(pp, frames, roster, rindex, mj['pitch_length'], mj['pitch_width'], wanted))
    summary = dict(id=mid, home=data['home'], away=data['away'], home_full=data['home_full'], away_full=data['away_full'], score=data['score'], date=data['date'], L=data['L'], W=data['W'],
                   kits=data['kits'], roster=[dict(name=p['name'], number=p['number'], role=p['role'], team=p['team']) for p in roster])
    return data, summary, rows


def pose_scenes(mid, data, root, out):
    """Scan the pose file of the whole match (about 3.3 GB, streamed decompression) and write a skeleton for each pass of this match."""
    t0 = time.time()
    rindex = {p['id']: k for k, p in enumerate(data['roster'])}
    need = {}
    for ps in data['passes']:
        f = ps['rec']['frame']
        pf0 = int(np.ceil(2.5 * (f - PRE)))
        need[ps['rec']['event_id']] = (pf0, int(2.5 * (f + ps['post'])))
    wanted = set()
    for lo, hi in need.values():
        wanted.update(range(lo, hi + 1, 2))
    wanted.update(p + 1 for p in list(wanted))                 # the start parity may differ between passes
    # The players on the pitch at the same moment in the tracking. Frames are stored as int16 in data, so reread pn and pid of seg directly
    pn = np.frombuffer(base64.b64decode(data['pn']), dtype=np.uint8)
    pid = np.frombuffer(base64.b64decode(data['pid']), dtype=np.uint8)
    onpitch, k, i = {}, 0, 0
    for s, n in data['seg']:
        for f in range(s, s + n):
            onpitch[f] = set(int(v) & 127 for v in pid[i:i + pn[k]])
            i += pn[k]; k += 1
    enc = {}
    idx = [JOINTS.index(j) for j in FEET]
    n_lines = n_pose = 0
    with zipfile.ZipFile(root / 'bodypose' / 'raw' / f'{mid}.jsonl.zip') as zf, zf.open(f'{mid}.jsonl') as fh:
        for line in fh:
            n_lines += 1
            pf = int(line[10:line.find(b',')])
            if n_lines % 40000 == 0:
                print(f'  {mid} pose scanned {n_lines} lines, frame {pf}, {time.time() - t0:.0f} s', flush=True)
            if pf not in wanted:
                continue
            fr = json.loads(line)
            tf = pf / 2.5
            live = onpitch.get(int(round(tf))) or onpitch.get(int(tf)) or set()
            buf = []
            for p in fr['player_data']:
                ri = rindex.get(p['player_id'])
                J = p.get('joints')
                if ri is None or ri not in live or not J or not all(k in J for k in JOINTS):
                    continue
                xyz = np.array([J[k]['xyz'] for k in JOINTS], dtype=np.float64) * 100.0
                z0 = xyz[idx, 2].min()
                if z0 < 0:
                    xyz[:, 2] -= z0
                root_ = xyz[JOINTS.index('midHip')]
                rel = np.clip(np.round((xyz - root_) / POSE_UNIT), -127, 127).astype(np.int8)
                buf.append(bytes([ri]) + np.round(root_).astype(np.int16).tobytes() + rel.tobytes())
                n_pose += 1
            enc[pf] = bytes([len(buf)]) + b''.join(buf)
    sizes = []
    for ev_id, (lo, hi) in need.items():
        fs = list(range(lo, hi + 1, 2))
        blob = b''.join(enc.get(p, b'\0') for p in fs)
        sizes.append(write_js(out / 'pose' / str(mid) / f'{ev_id}.js', 'addPose', mid, ev_id,
                              dict(pf0=lo, step=2, n=len(fs), unit=POSE_UNIT, b64=base64.b64encode(blob).decode())))
    print(f'  {mid} pose {len(need)} passes, {n_pose} player frames, largest single pass {max(sizes):.2f} MB, total {sum(sizes):.1f} MB, {time.time() - t0:.0f} s', flush=True)
    return sizes


def build_pitch(L, W, out):
    """mplsoccer skillcorner pitch (origin at the centre, y up, metres), with a 6 m margin on every side. The PNG is transparent-background lines (in 3D it is pasted on the grass the page draws itself), the SVG is for the 2D board."""
    import io

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch
    pad = 6
    SPOT = 0.012   # spots at their real size, 0.22 m across (mplsoccer's default 0.024 of the centre circle is twice that, and the zoomed play views showed it as a dot visitors took for the ball)
    PX = 30        # pixels per metre, lines only (transparent background); the grass and stripes are drawn on the canvas by the page; the 2D board zooms to about 27 pixels per metre when focused, so the lines are drawn thinner
    tex = Pitch(pitch_type='skillcorner', pitch_length=L, pitch_width=W, pad_left=pad, pad_right=pad, pad_top=pad, pad_bottom=pad,
                pitch_color='none', line_color='#eef1ea', linewidth=2.0, goal_type='line', spot_scale=SPOT)
    assert tex.dim.origin_center and not tex.dim.invert_y
    fig = plt.figure(figsize=((L + 2 * pad) * PX / 100, (W + 2 * pad) * PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); tex.draw(ax=ax); ax.set_facecolor('none'); fig.patch.set_alpha(0)
    ax.set_xlim(-L / 2 - pad, L / 2 + pad); ax.set_ylim(-W / 2 - pad, W / 2 + pad)
    b = io.BytesIO(); fig.savefig(b, dpi=100, format='png', transparent=True); plt.close(fig)
    png = 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()
    lines = Pitch(pitch_type='skillcorner', pitch_length=L, pitch_width=W, pad_left=pad, pad_right=pad, pad_top=pad, pad_bottom=pad,
                  pitch_color='none', line_color='#f4f4f0', linewidth=1.1, goal_type='box', goal_alpha=0.9, spot_scale=SPOT / 3)   # on the zoomed 2D board the spot's outline alone makes a real-size spot look like a ball, so it is a third of that
    fig = plt.figure(figsize=((L + 2 * pad) / 10, (W + 2 * pad) / 10))
    ax = fig.add_axes([0, 0, 1, 1]); lines.draw(ax=ax)
    ax.set_xlim(-L / 2 - pad, L / 2 + pad); ax.set_ylim(-W / 2 - pad, W / 2 + pad)
    b = io.BytesIO()
    with matplotlib.rc_context({'svg.hashsalt': 'acup'}):   # fixed clip-path ids and no date, so the file is the same on every run
        fig.savefig(b, format='svg', transparent=True, metadata={'Date': None})
    plt.close(fig)
    svg = 'data:image/svg+xml;base64,' + base64.b64encode(b.getvalue()).decode()
    return write_js(out / f'pitch_{L}.js', 'addPitch', L, dict(L=L, W=W, pad=pad, png=png, svg=svg))


def page_results(R):
    """What the page shows for every pass, with the values its JavaScript reproduces bit for bit (pure mode).
    The plans come from results/engine (acup.promote) and the robust plan's spots from results/robust/blend_plan/per_pass_lam0.5.jsonl,
    the values and the receivers' replies from results/converged/web_judged.jsonl and web_judged_lam0.5.jsonl (acup.webjudge), the
    single-defender analysis of every moved defender from results/converged/single (acup.converged_single) with the robust plan for
    him alone from results/converged/single_blend (acup.single_blend).
    The page's "Planned for the reaction" is the robust plan, so the robust plan is stored under the page's key R (defs R, BR_R, D_R,
    recs BR_R) and the fixed-reach plan under FR, which the page shows only behind an advanced switch. The single-defender rows hold
    the robust plan for him alone (B) under R too."""
    key = lambda q: (q['match'], q['event_id'])
    eng = {key(q): q for q in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    wj = {key(q): q for q in map(json.loads, open(R / 'converged' / 'web_judged.jsonl'))}
    fb, fs = R / 'converged' / 'web_judged_lam0.5.jsonl', R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'
    if not (fb.exists() and fs.exists()):
        raise SystemExit(f'the page needs the robust plan, {fs} and its pure-mode values {fb} (acup.webjudge --blend 0.5)')
    wb = {key(q): q for q in map(json.loads, open(fb))}
    bs = {key(q): q['spots'] for q in map(json.loads, open(fs))}
    single = {}
    sp, sbp = R / 'converged' / 'single' / 'single_cases.jsonl', R / 'converged' / 'single_blend' / 'single_blend.jsonl'
    if sp.exists():
        if not sbp.exists():
            raise SystemExit(f'the page needs the robust plan for one defender, {sbp} (acup.single_blend --all)')
        SB = {(b['match'], b['event_id'], b['defender']): b for b in map(json.loads, open(sbp))}
        for c in map(json.loads, open(sp)):
            b = SB.get((c['match'], c['event_id'], c['defender']))
            if b is None:
                raise SystemExit(f"{sbp} has no robust plan for {c['match']} {c['event_id']} defender {c['defender']}; run acup.single_blend --all")
            single.setdefault(key(c), {})[str(c['defender'])] = dict(c, B=b['B'], B_D=b['B_D'], B_max=b['B_max'])
    return {k: page_entry(q, wj[k], wb[k], bs[k], single.get(k, {})) for k, q in eng.items()}


def page_entry(q, w, wb, bspots, sg):
    """The page's record of one pass: q its row of results/engine (defs with S, R, Ua; recs), w and wb its pure-mode values
    (acup.webjudge, without and with --blend 0.5), bspots the robust plan's spots in the order of q's defs, sg its single-defender
    cases by defender id (acup.converged_single, with B, B_D and B_max of acup.single_blend). The robust plan goes under the page's key
    R, the fixed-reach plan under FR."""
    P = dict(w['plans']); P['B'] = wb['plans']['B']
    assert [x['id'] for x in q['recs']] == w['recs'] == wb['recs']
    r = dict(n_def=q['n_def'], n_att=q['n_att'], lead_to_shot=q['lead_to_shot'], y=q['y'],
             D0=P['stay']['D'], BR0=P['stay']['BR'], D_S=P['S']['D'], BR_S=P['S']['BR'], D_R=P['B']['D'], BR_R=P['B']['BR'],
             D_FR=P['R']['D'], BR_FR=P['R']['BR'], radii=w['true_radii'],
             by_radius=dict(stay=P['stay']['by_radius'], S=P['S']['by_radius'], R=P['B']['by_radius'], FR=P['R']['by_radius']),
             defs=[dict(id=d['id'], det=d['det'], c=d['c'], act=d['act'], S=d['S'], R=bspots[i], FR=d['R']) for i, d in enumerate(q['defs'])],
             recs=[dict(id=x['id'], det=x['det'], c=x['c'], act=x['act'], BR0=P['stay']['reply'][i], BR_S=P['S']['reply'][i],
                        BR_R=P['B']['reply'][i], BR_FR=P['R']['reply'][i]) for i, x in enumerate(q['recs'])])
    r['single'] = {d: dict(c=c['center'], S=c['S'], R=c['B'], FR=c['R'], recv=c['recv'], D0=c['stay_D'], BR0=c['stay_max'],
                           D_S=c['S_D'], BR_S=c['S_max'], D_R=c['B_D'], BR_R=c['B_max'], D_FR=c['R_D'], BR_FR=c['R_max'])
                   for d, c in sg.items()}
    return r


def aggregates(R):
    """The numbers the page quotes, from acup.evidence (numbers.json) and the moments file. Main result with the robust plan as
    "Planned for the reaction", the radius table for the reach slider and the strip under the result card, the model's test numbers."""
    num = json.loads((R / 'evidence' / 'numbers.json').read_text())
    radii = num['radius.true_radii']
    radius = dict(radii=radii, stay=[num[f'radius.radii.{r:g}.stay'] for r in radii], S=[num[f'radius.radii.{r:g}.S'] for r in radii],
                  R=[num[f'radius.radii.{r:g}.robust'] for r in radii], FR=[num[f'radius.radii.{r:g}.R'] for r in radii],
                  plan_over_tool=[num[f'radius.radii.{r:g}.robust_over_S'] for r in radii],
                  S_worse=[num[f'radius.radii.{r:g}.S_worse'] for r in radii], R_worse=[num[f'radius.radii.{r:g}.robust_worse'] for r in radii])   # share of passes worse than staying put, the result card's chart (README figure 2)
    keep = {k: num[k] for k in ('cases.n_passes', 'cases.n_goal', 'cases.n_shot', 'cases.n_backfire')}
    params = Path(__file__).resolve().parent / 'params'
    ch = json.loads((params / 'choice_model.json').read_text())
    keep['choice.cv_top1'] = ch.get('cv_top1'); keep['choice.uniform_top1'] = ch.get('uniform_top1')
    cal = json.loads((params / 'calibration_metrics.json').read_text())
    fin = cal['all'].get('target_lane') or cal['all'].get('target_distance_corrected')
    if fin:
        keep['arrival.auc'] = fin['auc']; keep['arrival.ece'] = fin['ece']; keep['arrival.n'] = fin['n']
    sc = json.loads((R / 'evidence' / 'shot_check.json').read_text())
    keep['shot.auc_D0'] = sc['auc']['D0']; keep['shot.auc_base'] = sc['auc']['base']; keep['shot.auc_gain'] = sc['auc_diff']['base_D0-base'][0]
    keep['shot.top_model'] = sc['deciles'][-1]['model']; keep['shot.top_actual'] = sc['deciles'][-1]['actual']
    if sc.get('deciles_lomo'):   # the calibration with each match left out of the fit, lowest and highest tenth (the Method panel)
        keep['shot.lomo_low_model'], keep['shot.lomo_low_actual'] = sc['deciles_lomo'][0]['model'], sc['deciles_lomo'][0]['actual']
        keep['shot.lomo_top_model'], keep['shot.lomo_top_actual'] = sc['deciles_lomo'][-1]['model'], sc['deciles_lomo'][-1]['actual']
    # the plan's advantage over the tool, weighted by how far real receivers move and with the full second (3.5 m), as the README states it
    keep['gain.weighted'] = num.get('radius.data_weighted.robust_over_S'); keep['gain.full'] = num.get('radius.radii.3.5.robust_over_S')
    # the result card. Levels after the reaction at 3.5 m, judged; base.* keep the names the page reads, base.g_robust is the robust plan's gain
    j = 'main.judged.'
    keep['base.BR0'] = num[j + 'stay']; keep['base.g_static'] = num[j + 'stay'] - num[j + 'S']; keep['base.g_robust'] = num[j + 'stay'] - num[j + 'robust']
    keep['base.backfire'] = num[j + 'S_worse']; keep['base.robust_over_static'] = num[j + 'robust_over_S'] + 1
    keep['base.robust_better'] = None
    mc = R / 'converged' / 'moments' / 'moment_candidates.json'
    if mc.exists():
        m = json.loads(mc.read_text())
        al = m.get('all_cases') or dict(n_cases=m['n_cases'], n_tool_worse_1pt=m['n_tool_worse_1pt'], n_tool_better_2pt=None)   # over all single-defender cases
        keep['single.n_1pt'] = al['n_tool_worse_1pt']; keep['single.n_cases'] = al['n_cases']; keep['single.n_holds'] = al['n_tool_better_2pt']
    sp = R / 'converged' / 'single' / 'single_cases.jsonl'
    if sp.exists():   # the backfire moments are picked from the cases where the tool's spot ends at least two points worse, the verdict's own ruler
        keep['single.n_2pt'] = sum(q['S_max'] - q['stay_max'] >= 0.02 for q in map(json.loads, open(sp)))
    return radius, keep


# the play's rounds (match, event, moved defender, kind), chosen from results/converged/moments (acup.moments with the one-defender robust
# plan of acup.single_blend). Round 1 has two moments where the tool's spot backfires. From round 2 on a round holds two backfires, two
# controls (the tool's advice holds) or one of each, in the sequence backfire and control, control and backfire, two controls, two
# backfires, control and backfire, backfire and control, which repeats no run of three rounds (a visitor guessed a three-round
# cycle by round 4), with at least one backfire in every two rounds in a row, the cycle back from round 7 to 2 included. Every backfire
# moment's tool spot ends at least two points worse than staying put, the verdict's own ruler, and in every moment a drop within
# 0.5 m of the tool's spot or of the plan's spot is judged within LOCAL_PP points of that spot (checked in challenge() against
# results/web/verdict_drops.json when it is there). A control flagged leftman is one where the tool leaves the man the defender was
# marking and is still right.
# LOCAL_PP is 6: over the drop samples the moments without a step stay within 5.4 points of their spot (2.0 to 5.4 near the plan's
# spot of 1959846 8_618), while a moment whose tool spot puts an offside attacker back onside jumped 34 points 6 cm away (2011166
# 8_226, now excluded by acup.moments); 6 keeps a margin over the first and far below the second.
LOCAL_PP, LOCAL_M = 6.0, 0.5
ROUNDS = [[(2010085, '8_478', 795508, 'backfire'), (2006229, '8_714', 51006, 'backfire')],
          [(1959846, '8_618', 23922, 'backfire'), (1925299, '8_744', 50982, 'holds')],
          [(2013725, '8_154', 51045, 'holds'), (1874553, '8_404', 809759, 'backfire')],
          [(1886347, '8_902', 735573, 'holds'), (1927964, '8_526', 51664, 'holds')],
          [(1959846, '8_152', 51013, 'backfire'), (1899585, '8_447', 51015, 'backfire')],
          [(1996436, '8_110', 38673, 'holds'), (1874553, '8_742', 50949, 'backfire')],
          [(2006229, '8_638', 51655, 'backfire'), (2007448, '8_374', 51007, 'holds')]]
LEFTMAN = {(2007448, '8_374', 51007)}
AGREE_M, AGREE_PP = 0.3, 0.01   # a control where the plan's spot is within 0.3 m of the tool's and within a point after the reply: the plan agrees


def challenge(R, res):
    """The moments of the play page, round by round (ROUNDS), with their single-defender results: staying put and the tool's spot from
    acup.converged_single, the plan's spot from acup.single_blend (the robust plan for him alone), the mechanism details from acup.moments."""
    mc, sb = R / 'converged' / 'moments' / 'moment_candidates.json', R / 'converged' / 'single_blend' / 'single_blend.jsonl'
    vdp = R / 'web' / 'verdict_drops.json'
    VD = {(q['match'], q['ev'], q['defender']): q for q in json.loads(vdp.read_text())} if vdp.exists() else None
    if not mc.exists() or not sb.exists():
        return []
    cand = {(m['match'], m['event_id'], m['defender']): m for m in json.loads(mc.read_text())['candidates']}
    SB = {(b['match'], b['event_id'], b['defender']): b for b in map(json.loads, open(sb))}
    out = []
    for rnd, pair in enumerate(ROUNDS, 1):
        for match, ev, d, kind in pair:
            k = (match, ev, d)
            if k not in cand or k not in SB or k[:2] not in res:   # a run over some of the matches only
                continue
            m, b, s = cand[k], SB[k], res[k[:2]]['single'][str(d)]
            assert m['kind'] == kind and m['plan'] == 'B', (k, m['kind'], m['plan'])
            assert kind != 'backfire' or s['BR_S'] - s['BR0'] >= 0.02, (k, 'a backfire moment must end at least two points worse than staying put')
            assert m.get('back_onside_tool', 0) == 0 and m.get('back_onside_robust', 0) == 0, (k, 'a moment must not hang on an offside attacker brought back onside')
            if VD is not None:   # the drop samples of tests/web/verdict_drops.py: near each spot the judged value stays near that spot's
                v = VD.get(k); assert v is not None, (k, 'no drop samples for this moment; run tests/web/verdict_drops.py again')
                pts = [pt for pq in v['pairs'] for pt in (pq['p'], pq['q'])]
                for nm, c, ref in (('tool', v['S'], v['s']), ('plan', v['B'], v['r'])):
                    near = [abs(pt[3] - ref) * 100 for pt in pts if math.hypot(pt[0] - c[0], pt[1] - c[1]) <= LOCAL_M]
                    assert not near or max(near) <= LOCAL_PP, (k, f'a drop within {LOCAL_M} m of the {nm} spot is judged {max(near):.1f} points away from it')
            agree = kind == 'holds' and math.hypot(b['B'][0] - s['S'][0], b['B'][1] - s['S'][1]) <= AGREE_M and abs(b['B_max'] - s['BR_S']) <= AGREE_PP
            out.append(dict(match=match, ev=ev, **{'def': d}, round=rnd, kind=kind, agree=agree, leftman=k in LEFTMAN,
                            ref=dict(D0=s['D0'], BR0=s['BR0'], S=[s['D_S'], *s['S']], sBR=s['BR_S'], R=[b['B_max'], *b['B']]), plan=dict(R=[b['B_max'], *b['B']], DR=b['B_D']),
                            mech=m['mech'], mech_detail=dict(gainer=m['gainer'], d_act=m['gainer_to_defender_actual_m'], d_S=m['gainer_to_tool_spot_m'],
                                                             **{x: m[x] for x in ('w_stay', 'w_S', 'p_stay', 'p_S', 'loser', 'loser_loss', 'loser_w_stay', 'loser_w_S',
                                                                                  'loser_p_stay', 'loser_p_S', 'r_cover', 'r_cover_drop', 'r_top', 's_top', 'lane_actual_m', 'lane_tool_m')})))
    return out


def selfcheck(recs_by_key, res, cases):
    """Scenes for the page's self-check and the values it must reproduce bit for bit, staying put, the static plan and the robust plan
    at their stored spots with the attack still and judged after the reply (pure mode, acup.webjudge). The list covers the default
    scenes, goals, static backfire, robust recovery and high danger, the top 3 of each."""
    assert MODE == 'pure', 'the self-check reference values must be computed in pure mode, set ACUP_FPMATH=pure when running'
    pick = []

    def add(m, e, why):
        if (m, e) in res and all(p[:2] != [m, e] for p in pick):
            pick.append([m, e, why])
    for q in cases['default'][:3]:
        add(q['match'], q['event_id'], 'default')
    for c in ('goal', 'backfire', 'robust_gain', 'high_danger'):
        for q in cases[c][:3]:
            add(q['match'], q['event_id'], c)
    ref = [{k: res[(m, e)][k] for k in ('D0', 'BR0', 'D_S', 'BR_S', 'D_R', 'BR_R')} for m, e, _ in pick]
    return dict(scenes=pick, ref=ref)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Pack the data files of the interactive page')
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='web/data')
    ap.add_argument('--matches', type=int, nargs='*', default=None, help='pack only these matches (for debugging)')
    ap.add_argument('--no-pose', action='store_true')
    ap.add_argument('--pitch-only', action='store_true', help='redraw only the three pitch textures (use when changing colours)')
    a = ap.parse_args(argv)
    R, out = Path(a.results), Path(a.out)
    if a.pitch_only:
        for L in (104, 105, 106):
            print(f'pitch_{L}.js  {build_pitch(L, 68, out):.2f} MB', flush=True)
        return
    root = data_root()
    t0 = time.time()
    allr = final_third(load_passes(R / 'passes.jsonl'))
    prev_rows = load_passes(R / 'prev_states.jsonl')
    prev = {(q['match'], q['event_id']): q for q in prev_rows}
    res = page_results(R)
    cases = json.loads((R / 'evidence' / 'cases.json').read_text())['cases']
    cat = {c: {(q['match'], q['event_id']) for q in rs} for c, rs in cases.items()}
    cat['default'] = cat.get('default', set()) | cat.get('featured', set())   # the selector's "Featured scenes" also lists the featured passes, so the page opens on the main example without switching to All
    for q in cases.get('featured', []):   # a featured pass opens on its key defender, the one whose move alone from the static to the robust spot lowers the danger most (the case library)
        k = (q['match'], q['event_id'])
        if k in res and q.get('swap_one'):
            res[k]['key_def'] = min(q['swap_one'], key=lambda s: s.get('into_S_B', s['into_S_Ua']))['id']
    by_match = {}
    for r in allr:
        r['prev_states'] = {k: prev[(r['match'], r['event_id'])][k] for k in ('5', '15', '20')}
        by_match.setdefault(r['match'], []).append(r)
    ids = a.matches or [m['id'] for m in json.loads((root / 'matches.json').read_text()) if m['id'] in by_match]   # the matches that have passes (all 20, or those of MATCHES)
    out.mkdir(parents=True, exist_ok=True)
    pose_dir = root / 'bodypose' / 'raw'
    pose_ids = [m for m in ids if (pose_dir / f'{m}.jsonl.zip').exists()]
    matches, rows, sizes = [], [], []
    for k, mid in enumerate(ids, 1):
        data, summary, rw = build_match(mid, by_match[mid], res, prev, root, cat)
        mb = write_js(out / 'matches' / f'{mid}.js', 'addMatch', data)
        sizes.append(('match', mid, mb))
        summary['pose'] = mid in pose_ids
        matches.append(summary); rows += rw
        print(f'[{k}/{len(ids)}] {mid} {data["home"]} v {data["away"]}; {len(rw)} passes, {sum(n for _, n in data["seg"])} frames, {mb:.2f} MB, elapsed {time.time() - t0:.0f} s', flush=True)
        if mid in pose_ids and not a.no_pose:
            sizes += [('pose', mid, s) for s in pose_scenes(mid, data, root, out)]
    for L in sorted({m['L'] for m in matches}):
        sizes.append(('pitch', L, build_pitch(L, 68, out)))
    params = Path(__file__).resolve().parent / 'params'
    model = dict(cal=json.loads((params / 'calibration_metrics.json').read_text())['final_params']['target'],
                 threat=json.loads((params / 'threat_surface.json').read_text()), choice=json.loads((params / 'choice_model.json').read_text()))
    model['threat'] = {k: model['threat'][k] for k in ('x_edges', 'y_edges_abs', 'V')}
    model['choice'] = dict(coef=model['choice']['coef'])
    agg, facts = aggregates(R)
    default_list = [[q['match'], q['event_id']] for q in cases['default'][:20]]
    MAIN = list(FEATURED[0])   # the main example of the README and the video opens the full view when it has an engine result
    if (MAIN[0], MAIN[1]) in res:
        default_list = [MAIN] + [d for d in default_list if d != MAIN][:19]
    sizes.append(('index', 0, write_js(out / 'index.js', 'addIndex', dict(matches=matches, rows=rows, model=model, reach=agg, facts=facts, defaults=default_list, challenge=challenge(R, res),
                                                                     joints=JOINTS, skeleton=[[JOINTS.index(x), JOINTS.index(y)] for x, y in SKELETON], pre=PRE, post=POST))))
    recs_by_key = {(r['match'], r['event_id']): r for r in allr}
    sc = selfcheck(recs_by_key, res, cases)
    write_js(out / 'selfcheck.js', 'addSelfcheck', sc)
    total = sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6
    print(f'total {total:.1f} MB, {len(rows)} passes, took {time.time() - t0:.0f} s', flush=True)
    bad = [s for s in sizes if s[0] in LIMITS and s[2] > LIMITS[s[0]]]
    if total > LIMITS['total']:
        bad.append(('total', 0, total))
    if bad:
        print('over the size limit', bad[:20], LIMITS, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
