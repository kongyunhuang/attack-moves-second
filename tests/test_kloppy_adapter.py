"""
test_kloppy_adapter.py, record_from_kloppy on kloppy datasets built in code from drawn scenes, and on SkillCorner data when it is there
============================
Without kloppy the adapter raises ImportError with the line to install it, and the rest is skipped (exit code 0, or a pytest skip).
With it, each synthetic record of tests/fixtures/synthetic.json (drawn scenes, no match data) is turned into a kloppy TrackingDataset
built here in code, 15 frames at 10 fps over the 1.4 s before the pass, each player moving at his velocity over the last 0.4 s and at
his earlier velocity around the moment one second before, so the record can be read back. record_from_kloppy must give back the
record (positions, velocities, the state one second earlier, ball, passer, attack direction, goalkeepers) exactly with decimals=2 and
within 1e-9 without rounding, and stress_test must equal the original's bit for bit. Checked in SkillCorner's coordinate system, in
kloppy's normalised default, with possession-based orientation (BALL_OWNING_TEAM), with the attack towards -x in the second period,
with ids that are not numbers, and with an orientation that is NOT_SET (refused without attack_direction=).
When the SkillCorner open data of match 1996435 is in the data directory (scripts/download_data.py, or ACUP_DATA), kloppy's own
SkillCorner loader reads it and the record of frame 45253 (pass 8_828) must equal the one acup.data extracts, and stress_test on both
must agree bit for bit; otherwise that part is skipped.

Input  tests/fixtures/synthetic.json; optionally the SkillCorner open data of match 1996435
Output prints each check, exits non-zero on a failure

Usage
  pip install kloppy            (optional, tested with 3.19.1)
  python -u tests/test_kloppy_adapter.py      (about a minute; also collected by pytest)
"""
import importlib.util
import json
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from acup import kloppy_adapter as ka   # noqa: E402
from acup.api import stress_test   # noqa: E402

PASSES = json.loads((ROOT / 'tests' / 'fixtures' / 'synthetic.json').read_text())['passes']
SCENES = [next(r for r in PASSES if r['sgn'] > 0), next(r for r in PASSES if r['sgn'] < 0)]
T0 = 600.0   # seconds into the period at the moment of the pass


def _have():
    try:
        return importlib.util.find_spec('kloppy') is not None
    except (ImportError, ValueError):
        return False


HAVE = _have()


def dataset(r, attacking='home', period=2, orientation=None, ids=str):
    """A kloppy TrackingDataset (SkillCorner's coordinate system, 105 by 68 m) whose last frame is the moment of record r."""
    from kloppy.domain import (BallState, DatasetFlag, Frame, Ground, Metadata, Orientation, Period, Player, PlayerData, Point,
                               Point3D, PositionType, Provider, SkillCornerCoordinateSystem, Team, TrackingDataset)
    home = Team(team_id='1', name='home', ground=Ground.HOME); away = Team(team_id='2', name='away', ground=Ground.AWAY)
    att_team, def_team = (home, away) if attacking == 'home' else (away, home)
    prev = {p[0]: p[1:5] for p in r['players_prev']}
    players, track = {}, {}
    for pid, x, y, vx, vy, is_att, gk, _det in r['players']:
        team = att_team if is_att else def_team
        pl = Player(player_id=ids(pid), team=team, jersey_no=len(team.players) + 1, starting=True,
                    starting_position=PositionType.Goalkeeper if gk else PositionType.CenterMidfield)
        team.players.append(pl); players[pid] = pl

        def at(t, x=x, y=y, vx=vx, vy=vy, q=prev.get(pid)):
            if t >= -0.4 - 1e-9:
                return x + vx * t, y + vy * t
            if q is None:
                return None
            if t <= -1.0 + 1e-9:
                return q[0] + q[2] * (t + 1), q[1] + q[3] * (t + 1)
            a, b = (q[0], q[1]), (x - 0.4 * vx, y - 0.4 * vy)   # between the two, along a straight line
            w = (t + 1.0) / 0.6
            return a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])
        track[pid] = at
    periods = [Period(id=1, start_timestamp=timedelta(0), end_timestamp=timedelta(seconds=2700)),
               Period(id=2, start_timestamp=timedelta(seconds=2700), end_timestamp=timedelta(seconds=5400))]
    frames = []
    for j in range(-14, 1):
        t = j / 10
        pdata = {}
        for pid, at in track.items():
            xy = at(t)
            if xy is not None:
                pdata[players[pid]] = PlayerData(coordinates=Point(x=float(xy[0]), y=float(xy[1])))
        ball = Point3D(x=float(r['ball'][0]), y=float(r['ball'][1]), z=0.0) if j == 0 else None
        frames.append(Frame(frame_id=6000 + j, timestamp=timedelta(seconds=T0) + timedelta(milliseconds=100 * j),
                            period=periods[period - 1], statistics=[], ball_owning_team=att_team, ball_state=BallState.ALIVE,
                            players_data=pdata, other_data={}, ball_coordinates=ball))
    cs = SkillCornerCoordinateSystem(pitch_length=105, pitch_width=68)
    md = Metadata(teams=[home, away], periods=periods, coordinate_system=cs, pitch_dimensions=cs.pitch_dimensions,
                  orientation=orientation or Orientation.HOME_AWAY, flags=DatasetFlag.BALL_OWNING_TEAM | DatasetFlag.BALL_STATE,
                  provider=Provider.OTHER, frame_rate=10)
    return TrackingDataset(records=frames, metadata=md)


def same_record(a, b, tol):
    """Players (id, x, y, vx, vy, attacking, goalkeeper), the earlier states, ball, passer and sign agree within tol."""
    pa = {p[0]: p for p in a['players']}; pb = {p[0]: p for p in b['players']}
    qa = {p[0]: p for p in a['players_prev']}; qb = {p[0]: p for p in b['players_prev']}
    if sorted(pa) != sorted(pb) or sorted(qa) != sorted(qb):
        return False, 'players differ'
    d = max([abs(pa[i][j] - pb[i][j]) for i in pa for j in range(1, 5)] + [abs(qa[i][j] - qb[i][j]) for i in qa for j in range(1, 5)]
            + [abs(a['ball'][j] - b['ball'][j]) for j in range(2)])
    flags = all(pa[i][5] == pb[i][5] and pa[i][6] == pb[i][6] for i in pa)
    ok = d <= tol and flags and a['passer'] == b['passer'] and a['sgn'] == b['sgn']
    return ok, dict(max_abs=d, flags=flags, passer=(a['passer'], b['passer']), sgn=(a['sgn'], b['sgn']))


def run():
    fails = 0

    def check(name, ok, detail=''):
        nonlocal fails
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ('' if ok else f'  {detail}'), flush=True)
        fails += not ok
    saved = sys.modules.get('kloppy')
    sys.modules['kloppy'] = None          # as if kloppy were not installed
    try:
        ka.record_from_kloppy(None, 0)
        check('without kloppy the adapter raises ImportError', False)
    except ImportError as e:
        check('without kloppy the adapter raises ImportError naming pip install kloppy', 'pip install kloppy' in str(e), e)
    finally:
        if saved is None:
            del sys.modules['kloppy']
        else:
            sys.modules['kloppy'] = saved
    if not HAVE:
        print('skipped the rest, kloppy is not installed (pip install kloppy)', flush=True)
        print(f'{fails} failures')
        return fails

    from kloppy.domain import Orientation, Provider
    for r in SCENES:
        # attack towards +x by home in period 1 (HOME_AWAY has home left to right), towards -x by home in period 2
        period = 1 if r['sgn'] > 0 else 2
        name = f"{r['event_id']} (attack towards {'+' if r['sgn'] > 0 else '-'}x, period {period})"
        ds = dataset(r, 'home', period)
        de = [p for p in r['players'] if not p[5] and not p[6] and any(q[0] == p[0] for q in r['players_prev'])]
        spots = {de[0][0]: [de[0][1] + 1.0, de[0][2]]}
        base = stress_test(r, spots)
        for label, d in (('SkillCorner coordinates', ds), ('kloppy normalised coordinates', ds.transform(to_coordinate_system=Provider.KLOPPY))):
            k2 = ka.record_from_kloppy(d, 6000, decimals=2, match=r['match'], event_id=r['event_id'])
            ok, det = same_record(k2, r, 0.0)
            check(f'{name} {label}, decimals=2 gives back the record exactly', ok, det)
            k = ka.record_from_kloppy(d, d.frames[-1])
            ok, det = same_record(k, r, 1e-9)
            check(f'{name} {label}, without rounding within 1e-9, labels frame_6000 and period {period}',
                  ok and k['event_id'] == 'frame_6000' and k['frame'] == 6000 and k['period'] == period, det)
            st = stress_test(k2, spots)
            check(f'{name} {label}, stress_test equals the original bit for bit', st['staying_put'] == base['staying_put'] and st['set_up'] == base['set_up'], (st, base))
        k = ka.record_from_kloppy(ds, index=len(ds.frames) - 1, passer=r['passer'], attacking_team='home', decimals=2)
        check(f'{name} index=, passer= and attacking_team= give the same record', same_record(k, r, 0.0)[0])

    r = SCENES[1]   # attack towards -x by the away team in period 1, then the frames turned to possession-based orientation
    ds = dataset(r, 'away', 1).transform(to_orientation=Orientation.BALL_OWNING_TEAM)
    flipped = ds.frames[-1].ball_coordinates.x
    k = ka.record_from_kloppy(ds, 6000, decimals=2)
    ok, det = same_record(k, r, 0.0)
    check('BALL_OWNING_TEAM orientation (the away attack shown left to right) is turned back, attack towards -x',
          ok and abs(flipped + r['ball'][0]) < 1e-9, det)

    r = SCENES[0]
    ds = dataset(r, 'home', 1, ids=lambda pid: f'p{pid}')
    k = ka.record_from_kloppy(ds, 6000, decimals=2)
    back = {n: s for n, s in k['kloppy_ids'].items()}
    renamed = dict(k, players=[[int(back[p[0]][1:]), *p[1:]] for p in k['players']],
                   players_prev=[[int(back[p[0]][1:]), *p[1:]] for p in k['players_prev']], passer=int(back[k['passer']][1:]))
    ok, det = same_record(renamed, r, 0.0)
    check('ids that are not numbers become 1.. and 1001.., mapped back by record["kloppy_ids"]',
          ok and sorted(p[0] for p in k['players'] if p[5])[0] == 1 and sorted(p[0] for p in k['players'] if not p[5])[0] == 1001, det)

    ds = dataset(r, 'home', 1, orientation=Orientation.NOT_SET)
    try:
        ka.record_from_kloppy(ds, 6000)
        check('orientation NOT_SET is refused without attack_direction', False)
    except ValueError:
        check('orientation NOT_SET is refused without attack_direction', True)
    check('orientation NOT_SET with attack_direction=+1 gives the record', same_record(ka.record_from_kloppy(ds, 6000, attack_direction=1, decimals=2), r, 0.0)[0])
    fails += skillcorner(check)
    print(f'{fails} failures')
    return fails


def skillcorner(check):
    """Match 1996435 of the SkillCorner open data through kloppy's own loader, against acup.data. Returns 0 (check counts failures)."""
    from acup.data import data_root, extract_match, final_third, load_passes
    d = data_root() / 'matches' / '1996435'
    meta, raw = d / '1996435_match.json', d / '1996435_tracking_extrapolated.jsonl'
    if not (meta.exists() and raw.exists()):
        print('skipped the SkillCorner part, match 1996435 is not in the data directory (scripts/download_data.py)', flush=True)
        return 0
    from kloppy import skillcorner as sk
    files = [f for f in (ROOT / 'results' / 'passes.jsonl', ROOT / 'results' / 'quickstart' / 'passes.jsonl') if f.exists()]
    recs = [r for r in load_passes(files[0]) if r['match'] == 1996435] if files else extract_match(1996435)[0]
    match = final_third(recs)
    r = next(x for x in match if x['event_id'] == '8_828')
    ds = sk.load(meta_data=str(meta), raw_data=str(raw), coordinates='skillcorner')
    k = ka.record_from_kloppy(ds, r['frame'], decimals=2, match=1996435, event_id='8_828')
    ok, det = same_record(k, r, 0.0)
    check('SkillCorner 1996435 8_828 read by kloppy equals the record of acup.data (decimals=2)', ok, det)
    spots = {51045: [39.9, -14.8]}
    a, b = stress_test(k, spots, real=dict(records=match)), stress_test(r, spots, real=dict(records=match))
    check('SkillCorner 1996435 8_828 stress_test (replies and real movement) equal bit for bit', a == b, (a, b))
    return 0


def test_kloppy_adapter():
    import pytest
    if not HAVE:
        pytest.skip('kloppy is not installed (pip install kloppy)')
    assert run() == 0


if __name__ == '__main__':
    sys.exit(1 if run() else 0)
