"""
databallpy_adapter.py, hand a pass to DataBallPy's frame optimisation and its defenders' new spots to stress_test
============================
DataBallPy (github.com/Alek050/databallpy) can move the defenders of one tracking frame to maximise an objective of its own
(databallpy.optimization, simulated annealing). This module turns a pass record of this package into the one-frame databallpy Game
that the optimisation needs, runs it, and reads the optimised defenders back as spots {player id: [x, y]}, the form
acup.api.stress_test takes. stress_test then holds that set-up to the same tests as the package's own plans.

record_to_game(record)            a one-frame databallpy Game of the pass, the index of its frame, and {column id: player id}
spots_from_frame(frame, columns)  the defenders' spots {player id: [x, y]} in an optimised frame (OptimizationResult.best_frame)
databallpy_spots(record)          both steps around databallpy's optimize_tracking_frame, with the set-up of DataBallPy's own
                                  optimisation tutorial unless told otherwise

Conventions. Both packages use metres with the origin at the centre spot and x along the length, and velocities in metres per second,
so positions pass through unchanged. DataBallPy has the home team attack towards +x, so the attacking team of the pass is called home
when it attacks towards +x (record['sgn'] = 1) and away otherwise. Column ids are home_<n> and away_<n>, numbered in the order of
record['players']; the returned map gives each one's player id. The pitch size is read from the match file of the SkillCorner data
when the record is a pass of the data and the file is there, otherwise 105 by 68 m.

databallpy is optional. It is imported inside the functions, and without it they raise ImportError with the line to install it;
nothing else in the package imports this module, so the results, verify and the other tests do not need it
(tests/test_databallpy_adapter.py skips itself without it).

Input  a pass record (a line of results/passes.jsonl, or record_from_arrays)
Output a databallpy Game, an OptimizationResult, spots {player id: [x, y]}

Usage
  pip install databallpy          (tested with databallpy 0.8.1)
  from acup.databallpy_adapter import databallpy_spots
  from acup.api import stress_test
  spots = databallpy_spots(record, random_state=0)
  stress_test(record, spots)
"""
DEFAULT_PITCH = (105.0, 68.0)   # metres, when the match file is not there


def _databallpy():
    try:
        import databallpy   # noqa: F401
    except ImportError as e:
        raise ImportError('acup.databallpy_adapter needs DataBallPy, which the package does not install. '
                          'Install it with pip install databallpy (tested with 0.8.1)') from e


def _pitch(record, pitch_dimensions):
    if pitch_dimensions is not None:
        return [float(pitch_dimensions[0]), float(pitch_dimensions[1])]
    try:
        from .data import load_match
        m = load_match(int(record['match']))
        return [float(m['pitch_length']), float(m['pitch_width'])]
    except (OSError, KeyError, ValueError, TypeError):
        return list(DEFAULT_PITCH)


def record_to_game(record, pitch_dimensions=None):
    """A databallpy Game holding the moment of release of one pass as its only frame.
    pitch_dimensions  (length, width) in metres; by default the match file's, else 105 by 68.
    Returns (game, idx, columns), idx the index of the frame in game.tracking_data (the record's frame number) and columns
    {column id: player id}. The Game is built without DataBallPy's input checks, which are meant for whole matches."""
    _databallpy()
    import pandas as pd
    from databallpy.game import Game
    from databallpy.schemas import EventData, TrackingData
    from databallpy.utils.constants import MISSING_INT

    attack = 'home' if float(record['sgn']) > 0 else 'away'
    defence = 'away' if attack == 'home' else 'home'
    idx = int(record.get('frame') or 0)
    row = dict(frame=idx, ball_x=float(record['ball'][0]), ball_y=float(record['ball'][1]), ball_z=0.0, ball_status='alive',
               team_possession=attack)
    teams, columns = {'home': [], 'away': []}, {}
    for pid, x, y, vx, vy, is_att, gk, _det in record['players']:
        side = attack if is_att else defence
        n = len(teams[side]) + 1
        col = f'{side}_{n}'
        teams[side].append(dict(id=int(pid), full_name=str(int(pid)), shirt_num=n, position='goalkeeper' if gk else 'unspecified',
                                start_frame=MISSING_INT, end_frame=MISSING_INT, starter=True))
        row.update({f'{col}_x': float(x), f'{col}_y': float(y), f'{col}_vx': float(vx), f'{col}_vy': float(vy)})
        columns[col] = int(pid)
    td = TrackingData(pd.DataFrame([row], index=[idx]), provider='skillcorner', frame_rate=10)
    names = {attack: 'attack', defence: 'defence'}
    game = Game(tracking_data=td, event_data=EventData(pd.DataFrame()), pitch_dimensions=_pitch(record, pitch_dimensions),
                periods=pd.DataFrame(dict(period_id=[int(record.get('period') or 1)])),
                home_team_id=1, home_team_name=names['home'], home_players=pd.DataFrame(teams['home']), home_score=0, home_formation='',
                away_team_id=2, away_team_name=names['away'], away_players=pd.DataFrame(teams['away']), away_score=0, away_formation='',
                country=None, shot_events=pd.DataFrame(), dribble_events=pd.DataFrame(), pass_events=pd.DataFrame(),
                _check_inputs_=False)
    return game, idx, columns


def _defender_columns(record, columns, defenders):
    """Column ids of the defenders DataBallPy may move, by default every defender of the pass but the goalkeeper."""
    by_id = {pid: col for col, pid in columns.items()}
    rows = {int(p[0]): p for p in record['players']}
    if defenders is None:
        ids = [pid for pid, p in rows.items() if not p[5] and not p[6]]
    else:
        ids = [int(d) for d in defenders]
        bad = [d for d in ids if d not in rows or rows[d][5]]
        if bad:
            raise ValueError(f'not defenders of this pass: {bad}')
    return [by_id[d] for d in ids]


def spots_from_frame(frame, columns, defenders=None, record=None):
    """The spots {player id: [x, y]} of the defenders in a frame (a row of game.tracking_data, such as OptimizationResult.best_frame).
    columns is the map returned by record_to_game. defenders limits them to these player ids; with record instead, every defender of
    the pass but the goalkeeper; with neither, every player of the team without the ball."""
    if record is not None:
        cols = _defender_columns(record, columns, defenders)
    elif defenders is not None:
        want = {int(d) for d in defenders}
        cols = [c for c, pid in columns.items() if pid in want]
    else:
        side = 'away' if frame['team_possession'] == 'home' else 'home'
        cols = [c for c in columns if c.startswith(side + '_')]
    return {columns[c]: [float(frame[f'{c}_x']), float(frame[f'{c}_y'])] for c in cols}


def tutorial_setup(game, frame):
    """The objective and constraint of DataBallPy's optimisation tutorial (docs/features/optimization.ipynb of its repository):
    xT-weighted pitch control plus pressure on the attacking team, weights 1 and 1, and the time-to-intercept constraint of 1 s
    with a reaction time of 0.1 s. Returns (objective_terms, weights, constraints)."""
    from databallpy.optimization.constraints import TTIConstraint
    from databallpy.optimization.objectives import PressureObjective, WeightedPitchControlObjective
    terms = [WeightedPitchControlObjective(game=game, frame=frame), PressureObjective(game=game, frame=frame, players_to_press=None)]
    return terms, [1, 1], [TTIConstraint(game, frame, max_time_to_intercept_seconds=1, reaction_time=0.1)]


def databallpy_spots(record, defenders=None, setup=None, pitch_dimensions=None, full=False, **annealing):
    """Run DataBallPy's frame optimisation on the moment of release of a pass and return the defenders' new spots
    {player id: [x, y]}, ready for acup.api.stress_test(record, spots).
    defenders  player ids DataBallPy may move (default every defender of the pass but the goalkeeper, whom the package's plans
               never move either)
    setup      a function (game, frame) -> (objective_terms, weights, constraints) built from databallpy.optimization;
               default tutorial_setup, the set-up of DataBallPy's own tutorial
    annealing  keyword arguments of databallpy's SimulatedAnnealing; the defaults here are the tutorial's num_iterations=2000 and
               patience=200, with random_state=0 and verbose=False
    full       also return the OptimizationResult and the Game, as (spots, result, game)"""
    _databallpy()
    from databallpy.optimization.optimization import optimize_tracking_frame
    from databallpy.optimization.simulated_annealing import SimulatedAnnealing

    game, idx, columns = record_to_game(record, pitch_dimensions)
    frame = game.tracking_data.loc[idx]
    cols = _defender_columns(record, columns, defenders)
    terms, weights, constraints = (setup or tutorial_setup)(game, frame)
    kw = dict(num_iterations=2000, patience=200, random_state=0, verbose=False)
    kw.update(annealing)
    result = optimize_tracking_frame(game=game, selected_frame_idx=idx, objective_terms=terms, weights=weights,
                                     constraints=constraints, algorithm=SimulatedAnnealing, defending_players_to_optimize=cols, **kw)
    spots = spots_from_frame(result.best_frame, columns, [columns[c] for c in cols])
    return (spots, result, game) if full else spots
