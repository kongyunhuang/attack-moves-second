# Using the package

Install once from the repository root with Python 3.10. `pip install -r requirements.txt -e .` installs the package and the exact versions the results were computed with. The command line then runs from any folder. It reads the passes from `results/passes.jsonl` of the repository (written by `scripts/reproduce.sh`), or from `results/quickstart/passes.jsonl` (written by `scripts/quickstart.sh`, one match) when that is all there is. It looks for `results/engine` in the repository first and then in the current folder. Paths given in Python are relative to the current folder, as usual.

Three entry points in `acup.api`. Each takes one pass record, a line of `results/passes.jsonl` written by `acup.data` (positions and velocities of the 22 players at release and one second before, the ball, the passer). Coordinates are SkillCorner's pitch frame in metres, origin at the centre spot.

| Function | What it answers | Time per pass |
|---|---|---|
| `plan(record)` | Where should the defenders stand? Returns each moved defender's spot under the static plan, the fixed-reach plan, the robust plan (recommended) and the reaction-only plan, with each plan's chance of a shot with the attack standing still and after its reaction. | 3 to 6 min on one laptop core (the robust plan is about half of it) |
| `stress_test(record, spots)` | How does this set-up hold up? Takes spots for any defenders (from this package or from any other tool) and returns the chance of a shot with the attack still and after reactions within rad / 4, rad / 2 and rad, next to staying put, and whether it ends worse. With `real=True` it also runs the other test, real movement. | seconds |
| `explain(record)` | Why does the static plan backfire here? It explains the static plan only. Names the receiver who gains most from it and the defender whose single move to his robust spot fixes most of the damage. | seconds (plus `plan` if no plans are given) |

The plans differ in what they assume about the attackers after the pass is played. The static plan assumes they stay where they stand at the release. The fixed-reach plan assumes they react within exactly 3.5 m (one second at 7 m/s²) and is kept as a comparison. We recommend the robust plan, which weighs two tests equally. One is real movement, the mean chance of a shot over 20 draws in which each reacting receiver ends at the centre of his run plus the deviation of a real receiver from another pass of the same match. The other is the attack's best reaction, the mean after reactions within 0.875, 1.75 and 3.5 m. The reaction-only plan uses only the second test, with the attack standing still in place of the draws, and is kept for comparison. Results use the keys `staying_put`, `static`, `fixed_reach`, `robust` and `robust_reaction_only`. Every value after a reaction is the larger of two searches of the attack's best reaction (a 0.5 m grid with local refinement, and a grid of step rad / 28), the tighter of two lower bounds on the true best reaction. In a reaction within r each of the four reacting receivers either stays where he stands at the release or moves to a point within r of the centre of his run (his position one second before the release plus his velocity then, times one second), so he can end more than r from where he stood.

The table maps the keys in the results to the words the README uses and to the names in the code, the docs and the technical report.

| Key in the results | In the README | In the code and the docs |
|---|---|---|
| `staying_put` | standing still, the defenders where they stood | staying put, `stay` |
| `static` | standard advice, the spots that are best if nobody reacts | the static plan, `S` |
| `robust` | reply-aware advice, the spots that stay good once the attackers react (half over realistic reactions and half over worst cases of three sizes, 0.9, 1.75 and 3.5 m) | the robust plan, `robust` (the blend with lam 0.5, `B` in the per-pass table) |
| `fixed_reach` | not in the README; the plan searched against the worst case of 3.5 m only, kept as a comparison | the fixed-reach plan, `R` |
| `robust_reaction_only` | not in the README; the plan searched against the worst cases alone, kept as a comparison | the reaction-only plan, `Ua` |
| `still` | attackers who never react, every attacker where he stands at the release | attack still, radius 0 (`D`) |
| `after_reply` | after a worst case of 3.5 m, the worst-case reaction at its full reach |
| `real_movement` (from `stress_test(..., real=...)`) | after a realistic reaction, the mean over the 20 test draws (real movement in the docs) |

```python
from acup.api import plan, stress_test, explain
from acup.data import final_third, load_passes

# results/quickstart/passes.jsonl after scripts/quickstart.sh, results/passes.jsonl after the full pipeline
match = [r for r in final_third(load_passes('results/quickstart/passes.jsonl')) if r['match'] == 1996435]
record = next(r for r in match if r['event_id'] == '8_828')

p = plan(record, records=match)    # records, the passes of the match the draws of real movement come from
print(p['after_reply'])            # {'staying_put': ..., 'static': ..., 'fixed_reach': ..., 'robust_reaction_only': ..., 'robust': ...}

mine = {d['id']: d['robust'] for d in p['defenders']}
mine[51045] = [mine[51045][0] + 1.0, mine[51045][1]]     # move one defender (A. Cáceres) a metre
print(stress_test(record, mine)['set_up'])               # attack still, rad/4, rad/2, rad
print(stress_test(record, mine, real=dict(records=match))['real_movement'])   # mean over the 20 test draws, next to staying put

print(explain(record, plans=p)['key_defender'])          # without plans=, give records=match so plan can rebuild the draws
```

### From the command line

```bash
python -m acup.api plan --match 1996435 --event 8_828
python -m acup.api plan --match 1996435 --event 8_828 --reaction-only    # without the robust plan, about two minutes
python -m acup.api stress_test --match 1996435 --event 8_828 --spots spots.json
python -m acup.api stress_test --match 1996435 --event 8_828 --spots spots.json --real    # adds real movement
python -m acup.api explain --match 1996435 --event 8_828
```

`spots.json` maps defender ids to `[x, y]`, for example `{"51045": [39.9, -14.8]}` (A. Cáceres at his robust spot). Ids that are not defenders of the pass are rejected. The command line takes only final-third passes at the moment of release, the ones the study covers (`--passes` points it at another passes file); from Python any record works.

`stress_test(record, spots, real=...)` adds the test of real movement under the key `real_movement`. It gives the mean chance of a shot over 20 draws for the set-up and for staying put, and whether the set-up ends worse. In each draw every reacting receiver stands at the centre of his run plus the deviation of a real receiver from another pass of the same match. `real=True` (or `real=dict(records=match)` when `results/engine` is not there) uses the published test draws of a pass of the data, seeded by 1000 plus its place in `src/acup/params/draw_order.json`, the draws every plan is judged on; for the stored robust spots it gives back the stored value. For a scene from elsewhere give `real=dict(pool=..., seed=...)`, with `pool` an array of (dx, dy) deviations in the attacking direction.

### Your own danger function

`stress_test(record, spots, danger=fn)` judges the set-up with a danger function of yours instead of ours. `fn` gets a dict with `attackers` and `defenders` (`{id: (x, y)}`), their velocities (`attacker_velocity`, `defender_velocity`), `goalkeeper`, `ball`, `passer` and `attack_sign`, and returns a number the attack wants high. The same receivers then reply on the same grid in plain Python, without our refinement and finer search, so it takes longer and the reply is a little weaker; `real` is not available with it.

```python
import math
from acup.api import stress_test

def open_receivers(v):   # mean distance from each attacker to the nearest outfield defender, capped at 10 m
    de = [xy for i, xy in v['defenders'].items() if i != v['goalkeeper']]
    gaps = [min(10, min(math.dist(a, d) for d in de)) for i, a in v['attackers'].items() if i != v['passer']]
    return sum(gaps) / len(gaps)

print(stress_test(record, mine, danger=open_receivers)['worse_than_staying_put'])
```

`tests/test_custom_danger.py` checks it on drawn scenes, with no match data.

### Spots from DataBallPy

`acup.databallpy_adapter` hands a pass to the frame optimisation of [DataBallPy](https://github.com/Alek050/databallpy) (`databallpy.optimization`), which moves the defenders of one tracking frame towards an objective of its own, and hands the defenders' new spots to `stress_test`. DataBallPy is optional and not in `requirements.txt`. Install it with `pip install databallpy` (tested with 0.8.1), or `pip install -e ".[databallpy]"` from the repository root.

```python
from acup.api import stress_test
from acup.databallpy_adapter import databallpy_spots

spots = databallpy_spots(record, random_state=0)   # {player id: [x, y]} for every defender but the goalkeeper, a few seconds
print(stress_test(record, spots)['set_up'])
```

`databallpy_spots` builds a one-frame DataBallPy `Game` from the record and runs `optimize_tracking_frame` with simulated annealing. By default it uses the set-up of DataBallPy's optimisation tutorial (xT-weighted pitch control plus pressure on the attackers, weights 1 and 1, a time-to-intercept limit of 1 s, 2000 iterations). `defenders=` lists the ids it may move, `setup=` takes a function `(game, frame) -> (objective_terms, weights, constraints)` for other objectives, and other keyword arguments go to DataBallPy's `SimulatedAnnealing`. To run DataBallPy yourself, start from the `Game`.

```python
from databallpy.optimization.optimization import optimize_tracking_frame
from databallpy.optimization.simulated_annealing import SimulatedAnnealing
from acup.databallpy_adapter import record_to_game, spots_from_frame, tutorial_setup

game, idx, columns = record_to_game(record)      # columns maps DataBallPy's column ids (home_1, away_3, ...) to player ids
terms, weights, constraints = tutorial_setup(game, game.tracking_data.loc[idx])
result = optimize_tracking_frame(game, idx, terms, weights, constraints, SimulatedAnnealing, random_state=0, verbose=False)
print(stress_test(record, spots_from_frame(result.best_frame, columns))['set_up'])   # every defender DataBallPy placed
```

Positions pass through unchanged, since both packages use metres from the centre spot with x along the length. DataBallPy has the home team attack towards +x, so the attacking team of the pass is its home team when it attacks towards +x and its away team otherwise. The pitch size comes from the match file when the record is a pass of the data, else 105 by 68 m. `tests/test_databallpy_adapter.py` checks the round trip on drawn scenes and skips itself when DataBallPy is not installed.

`acup.databallpy_run` runs this on the 341 passes of the danger model variant runs, with the tutorial set-up and the defenders the package's plans move, and judges DataBallPy's spots with `stress_test` (the attack still, the six radii of the reply and the test draws of real movement). `PYTHONPATH=src python -u -m acup.databallpy_run run` writes one line per pass to `results/databallpy/per_pass.jsonl` (about an hour on one core of a laptop, and it resumes), and `PYTHONPATH=src python -m acup.databallpy_run summary` writes `results/databallpy/summary.json`, beside staying put, the static plan and the robust plan on the same passes. `acup.evidence` reads it into `numbers.json` (keys `databallpy.*`), and `acup.verify numbers` recomputes those keys from the per-pass table. `scripts/reproduce.sh` runs it when DataBallPy is installed.

### A reply-aware objective for DataBallPy

`docs/databallpy_reply_aware.patch` adds `ReplyAwarePitchControlObjective` to DataBallPy's `databallpy/optimization/objectives.py`, with six tests in its `tests/optimization/test_objectives.py` and a line in its CHANGELOG. The term scores xT-weighted pitch control as `WeightedPitchControlObjective` does, but after the attackers' best reply to each proposed frame. The `n_replying` attackers nearest the ball (default 4, the nearest one left out as the ball carrier), or the ones listed in `replying_players`, each in turn move to the point within `reply_radius` metres of where they stand (default 3.5, about one second of running) that lowers the defending team's score most, on a grid of step `reply_step` (default 1 m). With `reply_radius=0` it scores exactly as `WeightedPitchControlObjective`. The patch applies to DataBallPy's main branch at commit a2ab78c.

```bash
git clone https://github.com/Alek050/databallpy && cd databallpy
git am /path/to/this/repository/docs/databallpy_reply_aware.patch
pip install -e .
```

The term goes to DataBallPy's simulated annealing like any other objective term, for example through the `setup=` of `databallpy_spots`.

```python
from databallpy.optimization.constraints import TTIConstraint
from databallpy.optimization.objectives import ReplyAwarePitchControlObjective
from acup.api import stress_test
from acup.databallpy_adapter import databallpy_spots

def reply_aware(game, frame):
    terms = [ReplyAwarePitchControlObjective(game=game, frame=frame, reply_radius=3.5)]
    return terms, [1], [TTIConstraint(game, frame, max_time_to_intercept_seconds=1, reaction_time=0.1)]

spots = databallpy_spots(record, setup=reply_aware, random_state=0)
print(stress_test(record, spots)['set_up'])
```

## Your own data

`record_from_arrays` builds a record from plain arrays, so a moment from another provider or a drawn scene can go through the same three functions.

| Argument | What it is |
|---|---|
| `attackers`, `defenders` | arrays of shape (n, 4): x, y, vx, vy at the moment of the pass, in metres and metres per second, origin at the centre spot, x along the length |
| `ball` | (x, y) of the ball |
| `passer` | index of the passer in `attackers` |
| `attack_direction` | +1 when the attack goes towards +x, -1 towards -x |
| `attackers_prev`, `defenders_prev` | the same arrays one second earlier. They set the centre of each player's reachable disc, where his run was taking him. Left out, each player is taken to have kept his velocity over that second, so the centre of his disc is where he stands at the pass; a row of NaN marks a player with no earlier state, who then does not move |
| `defending_keeper`, `attacking_keeper` | index of each goalkeeper; the defending keeper never moves and counts for offside |
| `attacker_ids`, `defender_ids` | player ids (default 1.. and 1001..), the keys of `spots` |
| `detected` | whether each player was seen by the camera (default all) |

The record it returns has the fields of a line of `results/passes.jsonl`.

| Field | Meaning |
|---|---|
| `players` | one row per player: id, x, y, vx, vy, attacking (1) or defending (0), goalkeeper, detected |
| `players_prev` | id, x, y, vx, vy one second earlier, for the players that have it |
| `ball`, `passer`, `sgn` | ball position, passer id, attack direction |
| `match`, `event_id`, `frame`, `period`, `target`, `y`, `lead_to_shot` | labels (free for your own moments; `target` and `y` are not used by the three functions) |

`plan`, `stress_test` and `explain` take `config`, a dict that changes `rad` (the reachable radius, 3.5 m by default; the robust plan then assumes rad / 4, rad / 2 and rad, and `stress_test` judges there), `n_def` and `n_att` (how many defenders near the ball and likely receivers move, 6 and 4), `max_def_dist` (30 m) or `T` (1 s). The model's parameters are the ones fitted on the 20 A-League matches and shipped in `src/acup/params`.

The robust plan's draws of real movement for a pass of the data are those of the published results. They are seeded by the pass's place in `src/acup/params/draw_order.json` and drawn from the detected receivers of the other final-third passes of its match, in that order. `plan` reads them from `results/engine` when it is there and otherwise rebuilds them from `records`, the passes of the match (the command line takes them from `--passes`). For a scene from elsewhere, give `robust=dict(pool=..., seed=...)`, with `pool` an array of (dx, dy) deviations in the attacking direction. `robust=dict(lam=...)` changes the weight of real movement (0.5), and `robust=False` skips the robust plan and recommends the reaction-only plan. The robust plan's search starts from the best, on its own objective, of where the defenders stood, the reaction-only spots and the plan made for real movement alone; `p['robust_plan']` says which, with the seed and the size of the pool.

```python
import numpy as np
from acup.api import record_from_arrays, stress_test

att = np.array([[20.0, 5.0, 3.0, 0.0], [30.0, -8.0, 2.0, 1.0], [35.0, 12.0, 1.0, -1.0], [-40.0, 0.0, 0.0, 0.0]])   # x, y, vx, vy
de = np.array([[45.0, 0.0, 0.0, 0.0], [28.0, 2.0, -1.0, 0.0], [33.0, -6.0, -1.0, 0.5], [34.0, 9.0, 0.0, -1.0]])
r = record_from_arrays(att, de, ball=(20.5, 5.0), passer=0, attacking_keeper=3, defending_keeper=0)
print(stress_test(r, {1002: [26.0, 3.0]}, config=dict(n_def=3, n_att=2)))
```

`python scripts/synthetic_example.py` does the same on a drawn 11 against 11 scene from `tests/fixtures/synthetic.json`, with no match data; the first run compiles the model (numba), later runs take a couple of seconds. `tests/test_synthetic_api.py` checks that a record rebuilt from its arrays gives the same values bit for bit.

The checks are in `tests/test_api.py` (`--quick` skips `plan`). `plan` reproduces the stored results (the static, fixed-reach and reaction-only plans bit for bit, the robust plan's spots as stored to 1e-4 m and its values within 1e-12), the pool rebuilt from the passes of a match equals the one in `results/engine`, `stress_test` gives back the stored values for the stored spots (after the reactions and, with `real`, under the test draws), and `explain` names the same key defender as the case library.

### Tracking data read by kloppy

`acup.kloppy_adapter.record_from_kloppy` builds a record from one frame of a [kloppy](https://github.com/PySport/kloppy) `TrackingDataset`, so tracking data of any provider kloppy reads goes through `plan`, `stress_test` and `explain`. kloppy is optional and not in `requirements.txt`. Install it with `pip install kloppy` (tested with 3.19.1), or `pip install -e ".[kloppy]"` from the repository root.

```python
from kloppy import skillcorner
from acup.api import stress_test
from acup.kloppy_adapter import record_from_kloppy

ds = skillcorner.load(meta_data='data/matches/1996435/1996435_match.json',
                      raw_data='data/matches/1996435/1996435_tracking_extrapolated.jsonl', coordinates='skillcorner')
record = record_from_kloppy(ds, 45253)          # the frame with frame_id 45253, the release of pass 8_828
print(stress_test(record, {51045: [39.9, -14.8]})['set_up'])
```

| What | Where it comes from |
|---|---|
| positions | the frame, turned by kloppy's own transformer into its `SkillCornerCoordinateSystem` (metres, origin at the centre spot, x along the length), the frame this package works in, with the dataset's pitch size or `pitch_length` and `pitch_width`. A dataset whose orientation follows possession is first turned to `STATIC_HOME_AWAY` |
| velocities, the state one second earlier | the frames before it, by the rule of `acup.data` (least-squares slope over the frame and the 0.4 s before it, speeds above 12 m/s set to 0, and the frame 1 s earlier for the centre of each reachable disc) |
| attacking team, attack direction | `frame.ball_owning_team` and the dataset's orientation for the frame's period, or `attacking_team=` and `attack_direction=` |
| passer, ball, goalkeepers | the attacker nearest the ball (or `passer=`), `frame.ball_coordinates` (the passer's feet when missing), kloppy's positions |
| player ids | the provider's ids when they are numbers, else 1.. and 1001.. with `record['kloppy_ids']` mapping them back |

`decimals=2` rounds positions and velocities to the centimetre, as `acup.data` writes `results/passes.jsonl`. With it, the record kloppy's SkillCorner loader gives for frame 45253 of match 1996435 equals the record of pass 8_828 written by `acup.data` field by field, and `plan` and `stress_test` (replies and real movement) give the same output bit for bit. Without rounding, or with kloppy's normalised default coordinates converted back, the differences stay below 1e-13 m and m/s, and in the plans below 2e-15 in the chance of a shot and 1e-13 m in the spots. kloppy does not carry SkillCorner's `is_detected` flag, so every player of such a record counts as detected, which matters only with `config` `movers_detected`. `tests/test_kloppy_adapter.py` checks the adapter on kloppy datasets built in code from the drawn scenes (SkillCorner's and kloppy's own coordinates, possession-based orientation, attack towards -x in the second period, ids that are not numbers) and, when the data of match 1996435 is there, against `acup.data`. It skips itself without kloppy.
