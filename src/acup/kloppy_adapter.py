"""
kloppy_adapter.py, a pass record of this package from one frame of a kloppy TrackingDataset
============================
kloppy (github.com/PySport/kloppy) reads the tracking data of many providers into one TrackingDataset. record_from_kloppy turns one
frame of such a dataset, with the frames of the second before it, into the record that acup.api.plan, stress_test and explain take
(built by acup.api.record_from_arrays), so a moment from any provider kloppy reads goes through the same tests.

record_from_kloppy(dataset, frame)   the record of that frame (a kloppy Frame of the dataset, or its frame_id; index= takes its
                                     position in dataset.frames instead)

How each field is filled
  positions          the frame's, turned by kloppy's own DatasetTransformer into kloppy's SkillCornerCoordinateSystem (metres,
                     origin at the centre spot, x along the length, y from bottom to top), the frame acup.data reads the SkillCorner
                     data in. The pitch size is the dataset's (metadata.coordinate_system, where kloppy falls back to 105 by 68 m
                     when the provider gives none), or pitch_length and pitch_width. A dataset whose orientation follows possession
                     (BALL_OWNING_TEAM, ACTION_EXECUTING_TEAM) is first turned to STATIC_HOME_AWAY so the frames of that second line up.
                     A SkillCorner dataset loaded with coordinates='skillcorner' passes through unchanged.
  velocities         least-squares slope of each player's positions over the frame and the 0.4 s before it, with speeds above
                     12 m/s set to 0, the rule and the function of acup.data (5 frames at SkillCorner's 10 fps). kloppy's speed
                     field is not used, so every provider goes through the same rule.
  one second earlier the frame 1 s before (the nearest within half a frame, same period) and its velocity by the same rule; a player
                     missing there has no earlier state and does not move, as in acup.data.
  attacking team     frame.ball_owning_team, or attacking_team= (a kloppy Team, its team_id, 'home' or 'away')
  attack direction   kloppy's AttackingDirection.from_orientation for the frame's period, read for the attacking team, +1 when it
                     attacks towards +x, else -1. attack_direction= overrides it and is needed when the orientation is NOT_SET.
  passer             the attacker nearest the ball, or passer= (a player id or a kloppy Player)
  ball               frame.ball_coordinates; when missing, the passer's position, as acup.data
  goalkeepers        the players whose position at the frame (else starting position) is kloppy's PositionType.Goalkeeper
  player ids         int(player_id) when every id is a number (SkillCorner's are), else 1.. for attackers and 1001.. for
                     defenders, with record['kloppy_ids'] mapping them back to kloppy's ids
  detected           all True. kloppy does not carry SkillCorner's is_detected flag, so config movers_detected moves everyone.
decimals=2 rounds positions and velocities to the centimetre, as acup.data writes results/passes.jsonl.

kloppy is optional. It is imported inside the functions, which raise ImportError with the line to install it when it is missing;
nothing else in the package imports this module (tests/test_kloppy_adapter.py skips itself without kloppy).

Input  a kloppy TrackingDataset and one of its frames
Output a pass record (dict, the format of results/passes.jsonl) for acup.api.plan, stress_test and explain

Usage
  pip install kloppy          (tested with kloppy 3.19.1)
  from kloppy import skillcorner
  from acup.kloppy_adapter import record_from_kloppy
  from acup.api import stress_test
  ds = skillcorner.load(meta_data='1996435_match.json', raw_data='1996435_tracking_extrapolated.jsonl', coordinates='skillcorner')
  record = record_from_kloppy(ds, 45253, match=1996435, event_id='8_828')
  stress_test(record, {51045: [39.9, -14.8]})
"""
import numbers

import numpy as np

from .api import record_from_arrays
from .data import BACK, FPS, PREV, _velocity_or_zero

VEL_WINDOW = BACK / FPS   # 0.4 s, the frames of the velocity before the moment (acup.data)
LAG = PREV / FPS          # 1 s, the earlier state that sets the centre of each player's reachable disc (acup.data)


def _kloppy():
    try:
        import kloppy   # noqa: F401
    except ImportError as e:
        raise ImportError('acup.kloppy_adapter needs kloppy, which the package does not install. '
                          'Install it with pip install kloppy (tested with 3.19.1)') from e


def _index(frames, frame, index):
    """Position of the frame in dataset.frames."""
    if index is not None:
        return int(index)
    if frame is None:
        raise ValueError('give frame (a Frame of the dataset, or its frame_id) or index')
    if isinstance(frame, numbers.Integral):
        for k, f in enumerate(frames):
            if f.frame_id == frame:
                return k
        raise ValueError(f'no frame with frame_id {frame} in the dataset')
    for k, f in enumerate(frames):
        if f is frame:
            return k
    for k, f in enumerate(frames):   # a copy of a frame of the dataset
        if f.frame_id == frame.frame_id and f.period.id == frame.period.id:
            return k
    raise ValueError('the frame is not in the dataset')


def _frame_rate(dataset, frames, i):
    fr = getattr(dataset.metadata, 'frame_rate', None)
    if fr:
        return float(fr)
    dts = [(frames[k].timestamp - frames[k - 1].timestamp).total_seconds() for k in range(max(1, i - 10), i + 1)
           if frames[k].period.id == frames[k - 1].period.id]
    dts = [d for d in dts if d > 0]
    if not dts:
        raise ValueError('cannot tell the frame rate, the dataset has no metadata.frame_rate')
    return 1.0 / float(np.median(dts))


def _team(teams, t):
    from kloppy.domain import Ground
    if t is None:
        return None
    if hasattr(t, 'ground'):
        return t
    if str(t).lower() in ('home', 'away'):
        g = Ground.HOME if str(t).lower() == 'home' else Ground.AWAY
        return next(tm for tm in teams if tm.ground == g)
    for tm in teams:
        if str(tm.team_id) == str(t):
            return tm
    raise ValueError(f'no team {t!r} in the dataset')


def _is_keeper(player, frame):
    from kloppy.domain import PositionType
    pos = None
    try:
        pos = player.positions.value_at(frame.time)
    except (KeyError, AttributeError, TypeError):
        pos = None
    if pos is None:
        pos = player.starting_position
    return pos is not None and (pos == PositionType.Goalkeeper or pos.is_subtype_of(PositionType.Goalkeeper))


def record_from_kloppy(dataset, frame=None, index=None, passer=None, attacking_team=None, attack_direction=None,
                       pitch_length=None, pitch_width=None, match=None, event_id=None, decimals=None):
    """The pass record of one frame of a kloppy TrackingDataset, for acup.api.plan, stress_test and explain.
    frame             a Frame of the dataset or its frame_id (or index=, its position in dataset.frames)
    passer            player id or kloppy Player of the passer; default the attacker nearest the ball
    attacking_team    the team in possession, a kloppy Team, its team_id, 'home' or 'away'; default frame.ball_owning_team
    attack_direction  +1 or -1 to override the direction read from the dataset's orientation
    pitch_length, pitch_width  metres of the pitch the record is written in; default the dataset's
    match, event_id   labels of the record (default the dataset's game_id when it is a number, else 0, and frame_<frame_id>)
    decimals          round positions and velocities, 2 as acup.data writes them; default no rounding
    Positions are in metres from the centre spot with x along the length (kloppy's SkillCornerCoordinateSystem); velocities and
    the state one second earlier follow acup.data. The module docstring says how each field is filled."""
    _kloppy()
    from kloppy.domain import AttackingDirection, DatasetTransformer, Ground, Orientation, SkillCornerCoordinateSystem
    from kloppy.exceptions import OrientationError

    frames = dataset.frames
    i = _index(frames, frame, index)
    f0 = frames[i]
    md = dataset.metadata
    fps = _frame_rate(dataset, frames, i)
    half = 0.5 / fps

    # coordinates, kloppy's own transformer into its SkillCorner coordinate system (metres, origin at the centre spot)
    cs = md.coordinate_system
    L = float(pitch_length if pitch_length is not None else cs.pitch_length)
    W = float(pitch_width if pitch_width is not None else cs.pitch_width)
    target = SkillCornerCoordinateSystem(pitch_length=L, pitch_width=W)
    orientation = md.orientation
    turn = {}
    if orientation in (Orientation.BALL_OWNING_TEAM, Orientation.ACTION_EXECUTING_TEAM):
        turn = dict(from_orientation=orientation, to_orientation=Orientation.STATIC_HOME_AWAY)
        orientation = Orientation.STATIC_HOME_AWAY
    tr = DatasetTransformer(from_coordinate_system=cs, to_coordinate_system=target, **turn)

    # the frames of the last LAG + VEL_WINDOW seconds in the same period, as (seconds from the frame, frame in metres)
    window = []
    k = i
    while k >= 0 and frames[k].period.id == f0.period.id:
        dt = (frames[k].timestamp - f0.timestamp).total_seconds()
        if dt < -(LAG + VEL_WINDOW) - half:
            break
        window.append((dt, tr.transform_frame(frames[k])))
        k -= 1
    window.reverse()
    now = window[-1][1]

    def xy(fr):
        return {p: (float(d.coordinates.x), float(d.coordinates.y)) for p, d in fr.players_data.items()
                if d is not None and d.coordinates is not None}

    pos = [(dt, xy(fr)) for dt, fr in window]
    here = pos[-1][1]
    earlier = [(dt, P) for dt, P in pos if abs(dt + LAG) <= half]
    t_prev, at_prev = min(earlier, key=lambda e: abs(e[0] + LAG)) if earlier else (None, {})

    def velocity(p, t_end):
        h = [(dt, *P[p]) for dt, P in pos if t_end - VEL_WINDOW - half <= dt <= t_end + 1e-9 and p in P]
        return _velocity_or_zero(h)

    # who attacks, and which way
    team = _team(md.teams, attacking_team) or f0.ball_owning_team
    if team is None:
        raise ValueError('the frame has no ball_owning_team; give attacking_team= (a Team, its team_id, home or away)')
    if attack_direction is None:
        try:
            home = AttackingDirection.from_orientation(orientation, period=f0.period, ball_owning_team=team)
        except OrientationError:
            home = AttackingDirection.NOT_SET
        if home == AttackingDirection.NOT_SET:
            raise ValueError(f'the dataset orientation ({md.orientation}) does not say which way the teams attack in period '
                             f'{f0.period.id}; give attack_direction=+1 or -1')
        attack_direction = 1.0 if (home == AttackingDirection.LTR) == (team.ground == Ground.HOME) else -1.0
    elif attack_direction not in (1, -1, 1.0, -1.0):
        raise ValueError('attack_direction must be +1 or -1')

    att = [p for p in here if p.team == team]
    de = [p for p in here if p.team != team]
    if not att or not de:
        raise ValueError('the frame needs players of both teams')

    rnd = (lambda v: round(v, decimals)) if decimals is not None else (lambda v: v)

    def state(p, P, t):
        vx, vy = velocity(p, t)
        return [rnd(P[p][0]), rnd(P[p][1]), rnd(vx), rnd(vy)]

    A = np.array([state(p, here, 0.0) for p in att]); D = np.array([state(p, here, 0.0) for p in de])
    nan = [np.nan] * 4
    PA = np.array([state(p, at_prev, t_prev) if p in at_prev else nan for p in att])
    PD = np.array([state(p, at_prev, t_prev) if p in at_prev else nan for p in de])

    if passer is not None:
        pid = str(getattr(passer, 'player_id', passer))
        hits = [q for q, p in enumerate(att) if str(p.player_id) == pid]
        if not hits:
            raise ValueError(f'passer {pid} is not a player of the attacking team in this frame')
        pi = hits[0]
    ball = now.ball_coordinates
    if ball is None or ball.x is None or ball.y is None:
        if passer is None:
            raise ValueError('the frame has no ball position; give passer= so the ball is taken at his feet')
        bx, by = A[pi, 0], A[pi, 1]
    else:
        bx, by = rnd(float(ball.x)), rnd(float(ball.y))
        if passer is None:
            pi = int(np.argmin(np.hypot(A[:, 0] - bx, A[:, 1] - by)))

    ids = [str(p.player_id) for p in att + de]
    if all(s.lstrip('-').isdigit() for s in ids) and len(set(int(s) for s in ids)) == len(ids):
        aid, did, back = [int(str(p.player_id)) for p in att], [int(str(p.player_id)) for p in de], None
    else:
        aid, did = list(range(1, len(att) + 1)), list(range(1001, 1001 + len(de)))
        back = {n: str(p.player_id) for n, p in zip(aid + did, att + de)}
    gk_a = next((q for q, p in enumerate(att) if _is_keeper(p, f0)), None)
    gk_d = next((q for q, p in enumerate(de) if _is_keeper(p, f0)), None)
    if match is None:
        gid = str(getattr(md, 'game_id', '') or '')
        match = int(gid) if gid.isdigit() else 0
    rec = record_from_arrays(A, D, (bx, by), pi, attack_direction=float(attack_direction), attackers_prev=PA, defenders_prev=PD,
                             defending_keeper=gk_d, attacking_keeper=gk_a, attacker_ids=aid, defender_ids=did,
                             match=match, event_id=event_id if event_id is not None else f'frame_{f0.frame_id}')
    rec['frame'], rec['period'] = int(f0.frame_id), int(f0.period.id)
    if back is not None:
        rec['kloppy_ids'] = back
    return rec
