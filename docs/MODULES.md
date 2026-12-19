# Modules

The package `src/acup` has one entry point, `api`, with an optional bridge to DataBallPy beside it; the rest is the model, the pipeline that builds the default results, one-off checks behind the numbers in the README and `KNOWN_ISSUES.md`, and the page's data. Every module starts with a header that gives its inputs, outputs and command.

## Entry point

Use these. `python -m acup.api plan|stress_test|explain`, or import them.

| Module | What it does |
|---|---|
| `api` | The three entry points of the package, plan a pass, stress-test any defensive set-up, explain a backfire |
| `databallpy_adapter` | Optional bridge to DataBallPy, runs its frame optimisation on a pass and hands the defenders' new spots to `stress_test` (needs `pip install databallpy`) |

## Model

Imported by everything else; nothing to run.

| Module | What it does |
|---|---|
| `data` | Read SkillCorner open data and extract the full-pitch state at the moment of each pass |
| `scene` | Turn the record of one pass into arrays the model can use directly |
| `fpmath` | Exp, log and hypot that are bit-identical to JavaScript (V8 engine) |
| `pitch_control` | Spearman (2018) pitch control model, the probability that the attack gets the ball first when it is passed to a point |
| `danger` | The expected danger D the defence faces now, and for each candidate receiver the success probability, threat and probability of being chosen |
| `reach` | The area each player can reach at the moment of the pass |
| `reply` | Attack best reaction, and the defence static optimum and robust optimum |
| `grid_converge` | How the static plan S and the robust plan R change with the resolution of the defence's and the attack's search |
| `converged` | The what-if engine at the converged search resolution, and the reaction-only plan Ua at the same resolution |
| `explain` | Split the expected danger D of one formation over the receivers, and see how much one defender prevents |

## Default results

Run by `scripts/reproduce.sh` to build `results/engine` and `results/evidence`, which the README quotes.

| Module | What it does |
|---|---|
| `fit` | Refit from the data the three parameter sets used by the what-if engine (threat surface, pass success calibration, pass choice model), plus leave-one-match-out versions |
| `danger_params` | Write the parameter sets of the danger model variants without running any engine |
| `engine` | Attack and defence what-if engine, per pass static optimum, attack best reaction and robust optimum, with a multi-process full run |
| `promote` | Make the converged results the default engine output that the evidence, the case library and the page read, in the order of `params/draw_order.json`, which fixes the draws of real movement |
| `expected_plan` | A plan made for how real receivers move, one of the set-ups the robust plan's search starts from |
| `blend_plan` | The robust plan (lam 0.5, recommended), half real movement and half the attack's best reactions, and other blends between the plan made for real movement and the reaction-only plan |
| `summarize` | Summarise the per-pass results of the what-if engine into the main numbers, intervals by per-match bootstrap |
| `shotcheck` | Check the "shot probability" shown on the page against what actually happened |
| `deviation_weights` | How far real receivers leave the line of their run, and the weights that come from it |
| `cachecheck` | Stop a run whose compiled code is stale: the danger computed inside acup.reply must equal acup.danger.danger |
| `evidence` | Collect the computed results into the numbers and tables the README needs, written to results/evidence/ |
| `verify` | The quoted numbers checked in seconds from results/evidence/per_pass.csv.gz (one row per pass, danger values only, no positions or ids), and K passes of one match recomputed from the raw data and compared with that table bit for bit (`python -m acup.verify`) |

## Checks run once for the write-up

Each answers one robustness question; outputs under `results/robust/` (or `results/converged/`, `results/mechanisms/`), read into `numbers.json` by `acup.evidence`. Most are in step 6b of `scripts/reproduce.sh`.

| Module | What it does |
|---|---|
| `offside` | How much of the static plan's gain and of its backfires comes from putting a receiver offside |
| `offside_tol` | The stored set-ups judged again with another offside tolerance |
| `static_margin` | A static plan searched with a 1 m offside margin, so it cannot gain from leaving an attacker just offside, judged under the usual rules |
| `naive_setups` | Two defensive set-ups that this package did not search, judged like the plans, and with `--drop` a drop-back rule (every moved defender a step towards his goal) |
| `lane_block` | A coach's rule judged like the plans, block the pass to the most dangerous receiver |
| `jitter` | The plans when the defenders cannot stand exactly on their spots |
| `reply_orders` | How much the attackers' reaction depends on the order in which the receivers move (one pass in five, or every pass with --every 1) |
| `overlap` | How often players end up almost on top of each other |
| `real_moves` | The plans against attackers who move the way real receivers move, with no search |
| `real_moves_centre` | A static plan that does not peek, against real movement |
| `out_of_sample` | The stored set-ups judged again under two tests they were not built for, real movement with deviations from the other 19 matches, and the reaction with each receiver's disc centred where he stood at release |
| `sc_agree` | Our pass success, threat and choice for each receiver against SkillCorner's own passing-option values (xpass_completion, xthreat, passing_option_score), also with the receiver's place or the whole pass held fixed |
| `roles` | How the static plan and the robust plan move defenders, by the defender's position in the match file |
| `real_lane` | In the real matches, is a pass followed by a shot more often when the main threat's lane is open at the release (defined beforehand, by the ball's cell) |
| `lane_rule` | The pass success model's lane term in the real passes, in points of success with a defender on the line against an open line (model reading and data reading, each match left out) |
| `moved_v0` | The plans judged again with the moved defenders standing still |
| `moved_v0_search` | The static, real-movement and robust plans searched again with the moved defenders standing still |
| `multistart` | The defensive searches started from the other plans' spots |
| `blend_multistart` | The robust plan's search started again from the other plans' spots, and the static plan's from the robust spots |
| `seed_check` | The robust plan searched again with every draw of real movement changed, against the published draws |
| `blend_lomo` | The robust plan with the danger model fitted without the pass's own match |
| `blend_variant` | The robust plan searched and judged under a danger model variant |
| `backfire_explain` | Who is left open when the static plan backfires, and which single defender's move opens him |
| `movement` | Real movement test, is the real defender's position at the moment of the pass closer to the robust optimum R or the static optimum S |
| `movement_ua` | The real-movement check of acup.movement with the reaction-only plan Ua or the robust plan in place of R |
| `attacker_reply` | Do real attackers adjust in the direction of the model's best reaction in the second before release |
| `possession_moments` | One scene per second of every attacking-third possession, with the one-defender static and robust spots of the six defenders nearest the ball |
| `real_moments_test` | The pre-registered real-match checks (docs/preregistrations.md), does a real defence further from the reply-aware advice concede a shot more often, at the release (H7) and at every second of a possession (H8) |
| `learned_judge` | A danger model learned from real outcomes (positions only), checked out of match against the ball alone, then scoring the stored set-ups (H10 of docs/preregistrations.md) |
| `real_linebreak` | In the real matches, are passes made while a centre-back has stepped up alone, with an attacker on the deepest defender's line, followed by a shot more often (by the ball's place, nine cells) |
| `variant_judge` | The main model's set-ups (staying put, the static plan, the robust plan) judged without a new search under every danger model variant, on the 341 passes of the variant runs |
| `detected_robust` | The plan made for real movement and the robust plan when only the players the camera saw at release may move (the 673 passes of that robustness setting) |
| `robust` | Robustness checks, one full what-if run per setting, then a summary |
| `reach_uncertain` | A defensive plan for when the attackers' reach is not known, and how every plan fares against each true reach |
| `danger_models` | Do the main findings hold when one block of the danger model is swapped, and do the plans travel between models |
| `grid_refine` | How much the defensive plans lose by being picked on a grid, for one defender on the page and for six in the main run |
| `converged_check` | Whether the converged resolution, scaled with the reach radius, is still converged at another radius |
| `featured_models` | The featured pass judged by every danger model variant |
| `featured_search` | Candidates for the main example that hold under every danger model and away from the model's edges |
| `mechanisms` | Why the static plan backfires, sorted into a few traps that have names |
| `cases` | Case library, picks typical passes (goals conceded, high-danger moments) where the static optimum is worse and the robust optimum recovers most |
| `converged_cases` | Candidates for the main example at the converged resolution, and the passes where R ends worse than staying put |

## Interactive page

Build the data files of `web/` (step 8 of `scripts/reproduce.sh`).

| Module | What it does |
|---|---|
| `converged_single` | The single-defender analysis of the page at the converged resolution, computed offline for every case |
| `single_blend` | The robust plan (lam 0.5) for one defender at a time, on every single-defender case (the full view and the play's moments) |
| `challenge` | Pick the moments for the "you place one defender, the attack breaks it" page |
| `moments` | Candidates for the moments of the page's first screen (moments where the tool's spot backfires, and controls where its advice holds), from the single-defender analysis at the converged resolution |
| `webjudge` | The page's values of the six-defender plans, judged in pure fpmath mode so the page's JavaScript gives the same bits |
| `webquick` | The page's data for one pass, so the quickstart opens the page on the featured pass |
| `webdata` | Pack the tracking data, pass records and what-if results into the data files used by the interactive page |
