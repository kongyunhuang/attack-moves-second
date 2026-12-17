"""
test_databallpy_adapter.py, the bridge to DataBallPy's frame optimisation, on drawn scenes with no match data
============================
Without DataBallPy the adapter raises ImportError with the line to install it, and the rest is skipped (exit code 0, or a pytest
skip). With it, on the synthetic records of tests/fixtures/synthetic.json (one attacking towards +x, one towards -x): the one-frame
Game holds every player's position and velocity as in the record, the attacking team is home when it attacks towards +x and away
otherwise (DataBallPy's home team attacks towards +x); the spots read back from the unoptimised frame are where the defenders stand,
and stress_test on them equals staying put bit for bit; databallpy_spots moves only outfield defenders (or the ones asked for), gives
the same spots twice with the same random_state, keeps every spot within DataBallPy's own time-to-intercept constraint, refuses an id
that is not a defender, and its spots go through stress_test. Runs on the parameters shipped in src/acup/params.

Input  tests/fixtures/synthetic.json
Output prints each check, exits non-zero on a failure

Usage
  pip install databallpy            (optional, tested with 0.8.1)
  python -u tests/test_databallpy_adapter.py      (under a minute; also collected by pytest)
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from acup import databallpy_adapter as dba   # noqa: E402
from acup.api import stress_test   # noqa: E402

PASSES = json.loads((ROOT / 'tests' / 'fixtures' / 'synthetic.json').read_text())['passes']
SCENES = [next(r for r in PASSES if r['sgn'] > 0), next(r for r in PASSES if r['sgn'] < 0)]


def _have():
    try:
        return importlib.util.find_spec('databallpy') is not None
    except (ImportError, ValueError):
        return False


HAVE = _have()


def run():
    fails = 0

    def check(name, ok, detail=''):
        nonlocal fails
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ('' if ok else f'  {detail}'), flush=True)
        fails += not ok
    saved = sys.modules.get('databallpy')
    sys.modules['databallpy'] = None          # as if DataBallPy were not installed
    try:
        dba.record_to_game(SCENES[0])
        check('without DataBallPy the adapter raises ImportError', False)
    except ImportError as e:
        check('without DataBallPy the adapter raises ImportError naming pip install databallpy', 'pip install databallpy' in str(e), e)
    finally:
        if saved is None:
            del sys.modules['databallpy']
        else:
            sys.modules['databallpy'] = saved
    if not HAVE:
        print('skipped the rest, DataBallPy is not installed (pip install databallpy)', flush=True)
        print(f'{fails} failures')
        return fails

    from databallpy.optimization.constraints import TTIConstraint
    for r in SCENES:
        name = f"{r['event_id']} (attack towards {'+' if r['sgn'] > 0 else '-'}x)"
        game, idx, cols = dba.record_to_game(r)
        frame = game.tracking_data.loc[idx]
        attack = 'home' if r['sgn'] > 0 else 'away'
        same = all(frame[f'{c}_x'] == p[1] and frame[f'{c}_y'] == p[2] and frame[f'{c}_vx'] == p[3] and frame[f'{c}_vy'] == p[4]
                   for c, pid in cols.items() for p in r['players'] if p[0] == pid)
        check(f'{name} the Game frame holds every player as in the record', same and sorted(cols.values()) == sorted(p[0] for p in r['players']))
        sides = {pid: c.split('_')[0] for c, pid in cols.items()}
        check(f'{name} the attacking team is {attack}, the side DataBallPy has attack this way', frame['team_possession'] == attack
              and all((sides[p[0]] == attack) == bool(p[5]) for p in r['players']))
        outfield = sorted(p[0] for p in r['players'] if not p[5] and not p[6])
        stay = dba.spots_from_frame(frame, cols, record=r)
        st = stress_test(r, stay)
        check(f'{name} spots read from the unoptimised frame are where the defenders stand, and stress_test equals staying put',
              sorted(stay) == outfield and st['set_up'] == st['staying_put'], st)
        spots, res, g = dba.databallpy_spots(r, num_iterations=300, full=True)
        again = dba.databallpy_spots(r, num_iterations=300)
        check(f'{name} databallpy_spots moves outfield defenders only, the same way twice', sorted(spots) == outfield and spots == again)
        tti = TTIConstraint(game, frame, max_time_to_intercept_seconds=1, reaction_time=0.1)
        by_id = {pid: c for c, pid in cols.items()}
        moved = [pid for pid in spots if spots[pid] != stay[pid]]
        check(f'{name} some defenders move, each within DataBallPy\'s time-to-intercept constraint',
              moved and all(tti.check(res.best_frame, by_id[pid]) for pid in moved), moved)
        one = outfield[0]
        s1 = dba.databallpy_spots(r, defenders=[one], num_iterations=100)
        check(f'{name} defenders= limits who may move', list(s1) == [one], s1)
        try:
            dba.databallpy_spots(r, defenders=[r['passer']], num_iterations=10)
            check(f'{name} an attacker in defenders= is refused', False)
        except ValueError:
            check(f'{name} an attacker in defenders= is refused', True)
        out = stress_test(r, spots)
        check(f'{name} its spots go through stress_test', len(out['set_up']) == len(out['radii']) == 4, out)
    print(f'{fails} failures')
    return fails


def test_databallpy_adapter():
    import pytest
    if not HAVE:
        pytest.skip('DataBallPy is not installed (pip install databallpy)')
    assert run() == 0


if __name__ == '__main__':
    sys.exit(1 if run() else 0)
