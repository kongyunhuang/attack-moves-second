# Pre-registrations

Six checks were fixed in writing before they were run. For each, this page gives when it was fixed and what had been seen by then, the hypothesis, the data, the measures, the models, the criteria, how the result was to be reported, and every change made before the outcome was looked at. Times are Madrid time (UTC+1) on 18 December 2026. The original records are kept by the authors.

The code is `acup.real_moments_test` for H7, H8 and H9, with `acup.possession_moments` and `acup.possession_moments_joint` building the moments, `acup.naive_setups --drop` for the drop-back rule and `acup.learned_judge` for H10 and H11. The results are in `results/evidence/evidence.md`, KNOWN_ISSUES.md and the technical report.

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

**A second run at the setting first written down.** Added at 00:4x on 19 December, after the coarse run's outcome was known (P1 met, P2 not, p = 0.11). The setting first written down is the one behind `results/engine` (`acup.converged.solve_pass`, a 0.25 m refinement for the defence and a 0.5 m grid with refinement for the attack), and the coarser setting was taken only because the run was then expected to take over 3 hours. With 8 hours left before the deadline, all 7,919 moments were run again at that setting, with the measures, models and criteria unchanged from H8 and H9. Both runs are reported, not only the better one; had the second also failed, the README would have said that neither did. The run was spread over three computers, each first checked on the 3 moments above against `results/engine`, bit for bit; the 1,026 moments solved on more than one computer agree to the last bit.

**Outcome.** The coarse run met P1 and not P2 (p = 0.11). The run at the setting first written down met both (p = 0.005).

## H10, a judge learned from real outcomes

**Fixed** at 00:58 on 19 December, with the implementation details below added by 01:00, before the code was written (01:02) and before any result (01:02 to 01:04).

**Hypothesis.** Every conclusion above rests on the hand-built chance of a shot, which across passes predicts real shots no better than the ball's position. A separate model that sees only player positions and learns directly from real outcomes, if it predicts shots on unseen matches better than the ball's position alone, also rates the reply-aware advice safer. The plans and every number in the README and the video stay as they are.

**Data and label.** Every whole second of the 20 matches covered by a `player_possession` event of the attacking team (the frames of H8), with the ball anywhere on the pitch and tracking in that frame. The label is the `lead_to_shot` of the covering event. Each moment uses only that frame's positions of all players and the ball, turned to the attacking direction.

**Features, positions only, computable for any set-up.** The ball's x, y, distance and angle to the goal centre. The 5 attackers nearest the goal, each with x, y, distance to goal, distance to the nearest defender, defenders within 5 m, the distance from the nearest defender to the line from the ball to him, and the number of defenders nearer the goal. For the defence, the outfield defenders' mean and largest x (the height of the line), the spread of x and of y, and the distance from the ball to the nearest defender on the goal side. No velocities, no player identities, no match or team.

**Model.** scikit-learn's HistGradientBoostingClassifier with max_iter 300, learning_rate 0.05, max_leaf_nodes 31, l2_regularization 1.0 and random_state 0, not tuned. The control is the same model on the 4 ball features.

**Gate 1, whether the model can be trusted, stopping here if not.** Leave one match out, 20 folds, so every prediction comes from a model that did not see that match. G1, on attacking-third moments, the full model's AUC minus the ball-only AUC, with a 95% interval from resampling whole matches 2,000 times (seed 0) entirely above 0.

**Gate 2, scoring the stored set-ups, only if G1 holds.** The 3,407 attacking-third passes, each scored by the model that did not see its match. The set-ups are staying put (the real positions), the static plan S and the joint plan against the worst reply within 3.5 m R, all from `results/engine/engine_passes.jsonl`; the README's reply-aware plan (the spots of lam 0.5) is scored with the attack still only. After the reply, the receivers move to the best replies stored with the plans (BR0 for staying put, BR_S for S, BR_R for R) and the other players stay. C1, the mean over passes of R minus S after the reply, with its 95% match-resampled interval below 0. C2, the share of passes where a set-up after the reply is more dangerous than staying put after the reply, lower for R than for S, the interval supporting that direction. It passes only if C1 and C2 both hold.

**Reporting.** Pass or fail, the result goes into the technical report, KNOWN_ISSUES.md and this page. The README says in one sentence either that an independent learned judge also rates the reply-aware advice safer, with the AUC and the difference, or that it does not support it.

**Changes before the outcome.** Implementation details fixed at 01:00, before the code was written and before any result, without changing the design. The goal centre is at x = 52.5, y = 0 in the attacking direction for every match, since the pitch length of each match (104 to 106 m) would bring in match information; the angle is atan2(|y|, 52.5 − x) in radians. The moments follow the extraction of H8 without its attacking-third rule and without its requirement of tracking a second earlier, keeping the rule that the frame's period matches the event's; the ball is the tracked ball, or the player on the ball when the tracking has none, and the moment is skipped when neither exists; attacking-third moments are those with sgn times the ball's x above 17.5. The attackers include the player on the ball and the attacking goalkeeper; with fewer than 5, the empty slots are missing values, which the model handles. The goalkeeper counts as a defender in every feature except the four outfield statistics; a missing goal-side defender is a missing value. Parameters not named above take the defaults of scikit-learn 1.7.2, including automatic early stopping above ten thousand samples with 10% held out (random_state 0). After the reply, every receiver in the pass's stored replies (up to 4) moves to his stored spot, the other players and the ball are those of the release frame of `results/passes.jsonl`, and the reply-aware plan is matched to the pass by match and event. The resampling follows H8 (numpy default_rng(0), 20 matches drawn with replacement, 2,000 times, the 2.5th and 97.5th percentiles), one set of resamples for every quantity, with G1's difference paired within each resample. In C2, worse means strictly more dangerous, and the test is R's share minus S's share, with the whole interval below 0.

## H11, the learned judge on the robust plan after its reply

**Fixed** at 01:38 on 19 December, after the H10 result and before the replies to the robust plan were computed or any H11 result was seen. The change below was agreed at 01:4x, also before any H11 result.

**Hypothesis.** H10's second gate compared the plan against the worst reply within 3.5 m (R) with the static plan, as it was written down. The README's reply-aware advice is the robust plan B (lam 0.5, realistic reactions and worst cases in equal parts), which H10 scored only with the attack still, since `results/engine` stores no replies to it. H11 fills that gap, everything else as H10. The hypothesis is that the learned judge also rates B safer than S once the attackers reply.

**Replies.** For each of the 3,407 passes, the receivers' best reply within 3.5 m to B's spots, by the judge of `results/engine` (the larger of the solver's own reply and the fine-grid reply, the judge behind the stored 3.5 m value of B), written BR_B. Check, the hand-built danger at those positions equals the stored 3.5 m value of B bit for bit or within 1e-12; if not, stop and find out why.

**Scoring.** The 20 out-of-match models of H10 (`results/robust/learned_judge/models/`), not refitted, each pass scored only by the model that did not see its match. After the reply, the receivers stand at the reply positions and the other players and the ball are placed as in H10.

**Criteria (it passes only if both hold).** D1, the mean over passes of B minus S in learned danger after the reply, with its 95% interval from resampling whole matches 2,000 times (seed 0, as in H10) entirely below 0. D2, the share of passes where the set-up after the reply is more dangerous (strictly) than staying put after the reply, B minus S, with its interval entirely below 0.

**Reporting.** Pass or fail, in the technical report, KNOWN_ISSUES.md and this page. If it passes, the README's independent-judge line says that the judge also rates the reply-aware advice safer; if it fails, that line keeps the plan against the worst case and adds that the judge does not support the reply-aware advice.

**Changes before the outcome.** At 01:4x, before any H11 result, one change for a like-for-like comparison. The replies of staying put and S that H10 uses (BR0 and BR_S of `results/engine`) are the solver's own replies, not the larger of the two, so in D1 and D2 B also takes the solver's own reply, BR_B_own, the same rule for all three. The check is made as written (the hand-built danger at the larger reply's positions against the stored 3.5 m value), with one more, that the hand-built danger at BR_B_own equals the solver's own reply value. D1 and D2 with the larger reply for B are reported beside the verdict as a sensitivity, not part of it.

**What happened in the run.** The first version of the code tested the check for exact equality, reported a failure, and the scoring step in the same command did not stop, so the H11 result was seen before the cause was known. The cause is the rounding of the stored spots of B to 1e-4 m, which moves the recomputed value by float noise of at most 7.2e-16 (1,906 of the 3,407 passes are equal to the last bit), inside the 1e-12 of the check as it was written down; the check at BR_B_own holds exactly on every pass. The design was not changed. The code now applies the tolerance written down and refuses to score when the check fails; run again, it gives the same numbers to the last bit.
