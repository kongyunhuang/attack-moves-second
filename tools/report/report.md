---
title: "The attack moves second"
subtitle: "Technical report. A stress test for defensive positioning advice, and a plan built to pass it."
author: "Kongyun Huang and Xudong Yang · Analytics Cup 2.0, defensive positioning · SkillCorner A-League 2024/25 open data"
---

# Summary

Positioning models tell defenders where to stand when a pass is played. The simplest assume the attackers will not react. We call that advice the *static plan*. Our *robust plan* expects the attackers to react. A plan *backfires* when, after the attackers react, the chance of a shot is higher than if the defenders had not moved and the attackers had reacted in the same way.

Over 3,407 passes into the attacking third from 20 matches, the static plan backfires on about 1 pass in 80 when attackers move as real receivers did, about 1 in 30 when each takes the most damaging spot within 0.9 m, and about 1 in 8 within 3.5 m (about one second of running). The robust plan backfires on none, about 1 in 1,000 and fewer than 1 in 100. With real movement, both plans lower the average chance of a shot, from 20.1% to 14.9% (static) and 14.3% (robust).

Every number in this report is recomputed by `python -m acup.verify numbers` and listed in `results/evidence/numbers.json`. In the code the chance of a shot is called *danger* and realistic reactions are called *real movement*.

# One pass

If Sydney stay put and nobody reacts, the chance that the pass leads to a shot is 39%. The static plan moves J. Courtney-Perkins infield and promises 24%. But Adelaide's main threat, L. Jovanovic, is running to the near post. After Adelaide's worst case within 0.9 m, the nearest outfield defender is 2.7 m from the low pass to Jovanovic and the chance is 55%. Had Sydney not moved, the same kind of reaction would reach 43%. The static plan backfired. The robust plan keeps Courtney-Perkins in the path of that pass, and after its own worst case within 0.9 m the chance is 28.5%. The goalkeeper, whom no plan moves, stands 1.5 m beyond Jovanovic.

![Figure 1. Sydney FC defend as D. Pierias of Adelaide United is about to pass. The table gives the chance of a shot for each set-up with the attackers still, after a realistic reaction and after a worst case within 0.9 m. Only the static plan ends above staying put once Adelaide react.](figures/fig1_pitch.png)


# How the test works

**Chance of a shot.** For each onside teammate of the passer, the model multiplies the chance he is picked, the chance the pass reaches him and the shot rate of his 5 m zone, and adds these up. The pass model is pitch control (Spearman, 2018), in Shaw's (2020) code, refit with pass length and, following Cascioli et al. (2025), the nearest defender's distance to the pass line. On matches left out of the fit, it separates completed from failed passes in the attacking third with an AUC of 0.80, against 0.61 from pass length alone.

**Who moves.** Every player is heading for the spot his last second of movement would carry him to (his run). Up to six outfield defenders within 30 m of the ball move first, each to a spot within 3.5 m of his run. That is how far a player can drift off his path in one second at an assumed 7 m/s².

**Reactions.** The four attackers the passer is most likely to pick then react.

- In a *realistic reaction*, each ends up as far from his run, and in the same direction, as a real receiver did on another pass of the same match. Each pass gets 20 such draws.
- In a *worst case*, each attacker in turn takes the most damaging spot within a set distance of his run. We test 0.9 m, a little above the median real gap of 0.8 m, and 3.5 m, which only 0.2% of real receivers exceed.

**Plans.** The static plan takes the spots with the lowest chance of a shot with every attacker kept where he was when the pass was played. The robust plan takes the spots with the lowest average chance, half over realistic reactions and half over worst cases within 0.9 m, 1.75 m and 3.5 m. It is planned on 20 realistic draws per pass and scored on 20 others.

# Results

![Figure 2. a, Chance of a shot the robust plan removes beyond the static plan, after realistic reactions and after a worst case within 3.5 m; dots are matches, diamonds all passes, bars 95% intervals from resampling matches. b, Share of passes where each plan backfires after a realistic reaction and after worst cases within 0.9 m and 3.5 m.](figures/fig2_intervals.png)

**Backfires.** After a realistic reaction and worst cases within 0.9 m and 3.5 m, the static plan backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407). The robust plan backfires on 0%, 0.1% and 0.9% (0, 3 and 29).

**Gain.** After realistic reactions the robust plan lowers the chance of a shot by 0.6 percentage points more than the static plan. After a worst case within 3.5 m it lowers it by 3.0 points more, a cut 54% bigger (95% interval 50 to 59). If the attackers do not react at all, its cut is 9% smaller, 14.4% against 13.8%.

**Where the robust plan stands.** In every role it keeps defenders nearer the ball and nearer the line from the ball to the main threat than the static plan does. When the static plan leaves that line at least 1 m further from the nearest defender (57 passes), it backfires on 14% of them after a realistic reaction (95% interval 5 to 25), against 1.2% overall. In real final-third passes of similar difficulty, a defender within 1 m of the line went with completion 37 points lower (95% interval 27 to 46), an association, not an experiment.

**Other danger models.** Replanned under each of 11 other versions of the model on 341 passes, the robust plan backfires on at most 0.6% after realistic reactions (static plan up to 4.1%) and 2.6% after a worst case within 3.5 m (static plan up to 19.4%). With a pressing term on the passer, one of the 11, the robust plan backfires at 3.5 m on 0.3%.

# Against real matches, and a simple rule

**A drop-back rule.** We fixed one more simple set-up before running it, to see whether a coach's instinct does the robust plan's job. Every moved defender goes from the end of his run 1.5 m straight towards the centre of his own goal (0.75 m and 3 m as checks). It does not do the job. After realistic reactions the chance of a shot is 21.2%, above staying put at 20.1%, and the rule is worse than staying put on 63% of passes. After a worst case within 3.5 m it is 32.1% against 30.9%, worse on 61%. All three distances are worse than staying put on average. With keeping to the run, tight marking and two lane-blocking rules, the five simple set-ups leave 40% to 66% of passes worse than staying put after a worst case within 3.5 m.

**Real possessions.** Three checks were written down before they were run (docs/preregistrations.md). Each asks whether a real defence that stands further from the reply-aware advice concedes a shot more often, with the ball's zone (nine cells), the number of defenders and their distances to the static advice and to their runs in the model, and against 200 fake policies that shuffle the advice within each match. At the 3,363 releases with a moved defender the camera saw (H7), it does not (−0.003 per metre, 95% interval −0.268 to +0.283). At every second of attacking-third possession, 7,752 moments with each of the six outfield defenders nearest the ball advised alone as on the interactive page (H8), each metre further from the advice goes with 27% higher odds that the possession ends in a shot (95% interval 8% to 49%), and the advice beats the fake policies (p = 0.005). The link holds on the first moment of each possession and with any one match left out. With the six defenders solved together, as the plans above do (H9), a first run on 2 m grids, chosen beforehand for speed, points the same way (+0.154 per metre, 95% interval +0.010 to +0.299) but does not beat the fake policies (p = 0.11). Run again afterwards at the resolution of the main results, as first written down, it passes both criteria, with 22% higher odds per metre (95% interval 7% to 40%, p = 0.005).

**What this does not show.** H8 and the joint plan's full-resolution run are the positive results after seven null ones at the release, the joint plan's coarser first run did not pass, and the full-resolution run was decided on after that first result was seen. Without the ball's zone in the model the link is no longer clear (+0.085 per metre, 95% interval −0.065 to +0.223), the share of moments followed by a shot does not rise steadily across quartiles of the distance (22.8%, 20.7%, 21.1%, 23.9%), and the data cannot tell the reply-aware advice from the static advice (difference +0.185 per metre, 95% interval −0.105 to +0.469). It is an association between where defenders stood and what followed, not evidence that following the advice would have prevented shots.

**A judge learned from real outcomes.** A last check, also written down beforehand, does not use our chance of a shot at all. A gradient-boosted model learns from player and ball positions alone whether a possession ends in a shot, each prediction coming from a model that never saw that match. On attacking-third moments it beats the same model on the ball alone, AUC 0.713 against 0.696, but the 95% interval of the difference, +0.001 to +0.033, starts only just above 0. Scoring the stored set-ups after the reply our model chose, it rates the plan against the worst case within 3.5 m safer than the static plan (worse than staying put on 40.2% of passes against 44.3%, difference −4.1 points, 95% interval −6.1 to −2.1). A second check scores the robust plan after its own reply the same way. It too comes out safer than the static plan (worse than staying put on 39.8% of passes against 44.3%, difference −4.5 points, 95% interval −6.1 to −2.8). The judge still rates every plan worse than staying put on about four passes in ten, so it agrees on the direction, not on how often moving pays.

# Limitations

- These are model numbers, not match results. Across passes, the chance of a shot ranks real shots no better than ball position (AUC 0.68 against 0.69). We use it only to compare set-ups of the same pass, which match data cannot check directly, since each pass was played only one way.
- No plan moves the goalkeeper. Players are points, lofted passes count as ground passes, and the passer is not pressed in the main model.
- A moved defender keeps the speed he had, as if he arrived running. If he arrives standing, the robust plan backfires at 3.5 m on 2.6% of 682 sampled passes instead of 0.7%, or 1.5% if replanned that way.

The full list is in KNOWN_ISSUES.md, reproduced in Appendix B.

# Reproduce

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
python -m acup.verify numbers           # rechecks the numbers in seconds
bash scripts/quickstart.sh              # Figure 1's pass, ~3 minutes
python scripts/download_data.py         # optional, all 20 matches, 3.2 GB
WORKERS=8 bash scripts/reproduce.sh     # optional, everything, ~155 hours
```

# References

- Spearman, W. (2018). Beyond Expected Goals. MIT Sloan Sports Analytics Conference.
- Shaw, L. (2020). LaurieOnTracking. github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking
- Cascioli, L., Wang, A., et al. (2025). Quantifying Off-Ball Defensive Impact through Cover Shadows. Hudl Performance Insights Conference.
