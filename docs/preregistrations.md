# Pre-registrations

Four checks were fixed in writing before they were run. For each, this page gives when it was fixed and what had been seen by then, the hypothesis, the data, the measures, the models, the criteria, how the result was to be reported, and every change made before the outcome was looked at. Times are Madrid time (UTC+1) on 18 December 2026. The original records are kept by the authors.

The code is `acup.real_moments_test` for H7, H8 and H9, with `acup.possession_moments` and `acup.possession_moments_joint` building the moments, and `acup.naive_setups --drop` for the drop-back rule. The results are in `results/evidence/evidence.md`, KNOWN_ISSUES.md and the technical report.

## H7, distance from the reply-aware advice at the release

**Fixed** at 17:25, before the test ran (17:26 to 17:27). Six earlier checks against real outcomes had found no link, namely how well the chance of a shot ranks real shots beyond the ball's position, the same for the reaction, real interceptions, real line breaks, real pass lanes, and whether real defences stand nearer the robust or the static plan.

**Hypothesis.** Real defenders who stand further from the reply-aware advice at the release concede a shot more often afterwards.

**Data.** The 3,407 attacking-third passes of `results/engine/engine_passes.jsonl`, each also in `results/robust/blend_plan/per_pass_lam0.5.jsonl`. The defenders are those the plans move that the camera saw at the release; a pass with none is left out. For each, act is the real position at the release, c the position one second on along his run, S the static advice and RA the reply-aware advice (the robust plan's spot). The outcome is SkillCorner's `lead_to_shot`.

**Measures.** d_RA is the mean over the pass's defenders of the distance from act to RA, in metres; d_S and d_C are the same to S and to c. Each of 200 fake policies shuffles the offset of RA from c, turned to the attacking direction, among all defenders of the same match (seeds 0 to 199); the fake spot is c plus the shuffled offset. The ball zones cut the ball's position, in the attacking direction, into thirds of x and thirds of y over all passes, 9 cells.

**Models.** M1 is a logistic regression of `lead_to_shot` on d_RA, 8 zone dummies and the number of defenders. M2 adds d_S and d_C. Intervals come from resampling whole matches 2,000 times (seed 0), the 2.5th and 97.5th percentiles.

**Criteria.** P1, M2's d_RA coefficient is above 0 and its 95% interval does not contain 0. P2, M1's d_RA coefficient is above the 95th percentile of the 200 fake policies' coefficients (one-sided p = (1 + the number of fake coefficients at or above it) / 201, below 0.05). The check passes only if both hold. Not part of the verdict are the same models with whether the pass was completed as the outcome, and d over the two defenders nearest the ball.

**Reporting.** Pass or fail, the result goes into the technical report and KNOWN_ISSUES.md as the seventh check against real outcomes. The README mentions it only if it passes, and then together with the six checks that found no link.

**Changes before the outcome.** None.

## The drop-back rule, a simple set-up judged like the plans

**Fixed** at 17:33, before any run of it (a 24-pass timing sample at 17:34, the full run from 17:35). The other simple set-ups (keeping to the run, tight marking and the two lane-blocking rules) had been judged two weeks earlier.

**Rule.** Every moved defender goes from the centre c of his run d metres straight towards the centre of the goal his team defends, kept inside his reachable disc of 3.5 m round c. The main setting is d = 1.5 m, the sensitivity d = 0.75 m and 3 m.

**Judged** exactly as the other simple set-ups, by `acup.api.stress_test` with the attack still and after the reply within 0.875 m and 3.5 m, each the larger of the solver's reply and the fine-grid reply. The output is each setting's mean chance of a shot and its share of passes worse than staying put, under keys `naive.<radius>.drop<d>` beside the existing ones, none of which may change. As the cost is small, also under the real-movement test draws of `acup.expected_plan`, beside staying put, the static plan and the robust plan.

**Changes before the outcome.** None.

## H8, distance from the one-defender advice at every second of a possession

**Fixed** at 17:33, after the H7 result and before the moments were built (17:38) or solved (17:42 to 17:44). The clarification below was added at 17:51, before any statistic of either outcome had been looked at. The test ran at 17:51 to 17:56.

**Hypothesis.** At any second of an attacking-third possession, a real defence that stands further from the reply-aware advice is more likely to concede a shot from that possession.

**Moments.** In each of the 20 matches, one frame a second (1 frame in 10) that a `player_possession` event of the attacking team in SkillCorner's dynamic events covers, with the ball in that team's attacking third (the `final_third` rule of the pass sample) and tracking in that frame and in the frame a second earlier. The player on the ball is the passer, and the scene is built as for the passes (`acup.api.record_from_arrays`, the centre of each reachable disc from the position and velocity a second earlier). Which frames, which covering event, where the ball is and how the secondary outcome is read are set out in the header of `src/acup/possession_moments.py`.

**Advice.** The up to 6 outfield defenders nearest the ball, each solved alone with the other players where they stood, by `acup.engine.solve_single` (the page's one-defender tool, 1 m grid, one round). RA is its robust spot and S its static spot. If the full run were expected to take over 3 hours, a 2 m grid or one moment every 2 seconds would be used instead, decided before looking at any result.

**Measures, models and criteria.** As H7, with d_C to the centre of the reachable disc, the fake policies shuffled among the defender-moments of each match, and the ball zones over all moments. The primary outcome is the `lead_to_shot` of the covering possession. The secondary outcome, not part of the verdict, is whether within 3 seconds the ball enters the penalty area under the attacking team's control.

**Reporting.** Pass or fail, the result goes into the technical report and KNOWN_ISSUES.md as the eighth check, with H7 and the six before it null. The README mentions it only if it passes, and then together with the fact that the previous seven found no link.

**Changes before the outcome.** At 17:5x the 7,919 moments were ready, fast enough that neither the grid nor the frame rate changed, and no statistic of either outcome had been looked at. The measures speak of each defender's real position and the design follows H7, which uses only the defenders the camera saw. An unseen player's position is extrapolated, not real, so d_RA, d_S, d_C and the fake policies use only the defenders the camera saw, the number-of-defenders control counts only them, and a moment with none is left out.

## H9, the same check with the joint plan

**Fixed** at 18:3x, after the H8 result; the file was last saved at 18:41 with the change below. The joint plans of the moments were finished at 18:42 and the test ran at 18:44 to 18:58.

**Hypothesis.** As H8, with the advice of the headline's plans, in which the moved defenders are solved together, in place of the one-defender advice.

**Moments and defenders.** The same 7,919 moments as H8 (`results/robust/moments_h8/moments_in.jsonl`). The moved defenders are chosen as for the passes (the movers of `acup.engine`, up to 6 outfield defenders within 30 m of the ball, nearest first) and solved together.

**Advice.** `acup.engine.solve_pass` with the same default configuration as `results/engine`. S is the static joint plan and R the joint plan against the reply within 3.5 m. If the full run on a 12-core Mac mini were expected to take over 3 hours, a coarser setting would be used, decided before looking at any result, namely the 2 m grids only, without the 0.25 m refinement, and if that were still too slow, one moment every 2 seconds.

**Measures, models and criteria.** As H8 with its clarification, so only the defenders the camera saw. d_RA is the mean distance to the joint plan R, d_S to the static joint plan S and d_C to the centre of the reachable disc. 200 fake policies; primary outcome `lead_to_shot`, secondary outcome the ball in the penalty area within 3 seconds; it passes only if P1 and P2 both hold.

**Reporting.** Pass or fail, the result goes into the technical report, KNOWN_ISSUES.md and this page. If it passes, the README's line on real possessions reports the joint plan, with the one-defender result as support. If it fails, the README says in one sentence that the same check of the joint plan did not pass.

**Changes before the outcome.** At 18:4x, after timing and before any statistic of either outcome had been looked at, the coarser setting was adopted. The joint plans of `results/engine` come from `acup.converged.solve_pass`, which chooses the same movers with the same configuration as `acup.engine.solve_pass` and adds a 0.25 m refinement for the defence and a 0.5 m grid with refinement for the attack, so it was timed first. On the 3 moments that fall on a pass's release frame (match 2017461, frames 2560, 6180 and 6190) it gives the same S and R as `results/engine`, bit for bit. 96 random moments took 242 seconds on 12 processes, about 27 process-seconds each, which put the full run at 5 to 5.5 hours. The run therefore used `acup.engine.solve_pass` with the same default configuration, the 2 m grids for defence and attack and no 0.25 m refinement. 240 moments then took 3 seconds and the full run about 2 minutes, so every one of the 7,919 moments was kept.
