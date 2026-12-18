<h1 align="center">The attack moves second</h1>

<p align="center"><b>Against the attackers' most dangerous reply, standard positioning advice made a shot more likely than standing still on 1 pass in 8. Advice that plans for the reply, under 1 in 100.<br>In real matches, each metre defenders stood further from such advice raised the odds of a shot by 27%, with the ball in the same area.<br>Against realistic reactions, the counts were 42 of 3,407 passes against none.</b></p>

<p align="center"><b><a href="https://kongyunhuang.github.io/attack-moves-second-page/">Try it in your browser, no install</a></b>. Drag a defender and watch the attack react.</p>

https://github.com/user-attachments/assets/cff8e543-85a5-4c6a-bc4b-7f03e23dcbe0

<p align="center"><sub>The project in 43 seconds. With voice-over, our <a href="https://youtu.be/ZdF0hIcs0eg">3-minute video</a>.</sub></p>

<p align="center"><sub>Kongyun Huang and Xudong Yang, Analytics Cup 2.0, defensive positioning, 20 A-League matches</sub></p>

## The problem

A defender steps across to cut the pass to the striker. Then another attacker bends his run into the space he just left, and the pass goes there instead.

The defender moved first. The attack moved second.

The simplest positioning models assume attackers never react, like a chess player who never considers the reply. We test their advice against attackers who do react.

## Two kinds of advice

* **Standard advice** puts defenders where they are best if nobody reacts.
* **Reply-aware advice** puts them where they stay good once the attackers react.

Advice **backfires** when, after the same reaction, moving leaves a shot more likely than standing still.

## One pass

In our [video](https://youtu.be/ZdF0hIcs0eg), standard advice moves Sydney's J. Courtney-Perkins infield. It promises a 24% chance of a shot, if nobody reacts. Adelaide's attackers bend their runs by under a metre. Jovanovic is free and the chance jumps to 55%. Had Sydney stood still, the same kind of reaction would give 43%, so the advice backfired.

Reply-aware advice keeps Courtney-Perkins in the path of the low pass to Jovanovic. After the same kind of reaction it gives 28.5%.

## How we tested it

We froze 3,407 attacking-third passes from 20 matches. Up to six defenders near the ball could each move up to 3.5 m, about a second of running. The passer's four likeliest targets then reacted, two ways.

* **Realistic reaction.** Each attacker drifts off his run by a gap drawn from real receivers on other passes of the same match, whatever the defence does.
* **Worst case.** Each attacker in turn takes the most dangerous spot within 3.5 m of where he was heading.

Reply-aware advice plans against both equally. We test it on unseen realistic reactions, and again on reactions drawn only from the other 19 matches.

**Chance of a shot** sums, over possible receivers, the chance he is picked times the chance the ball reaches him times how often a shot follows from his spot, building on pitch control (Spearman, 2018; Shaw, 2020) and passing lanes (Cascioli et al., 2025).

## What we found

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/fig2_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/fig2_light.png">
  <img src="docs/fig2_light.png" alt="How often the advice backfires" width="100%">
</picture>
<p align="center"><sub>Figure 1. How often each kind of advice backfires over 3,407 passes, and the average chance of a shot.</sub></p>

**Both kinds of advice beat standing still on average, and the averages are close against realistic reactions (standing still 20.1%, standard 14.9%, reply-aware 14.3%). But only reply-aware advice never backfired; with reactions from other matches, 1 pass against 42.**

If attackers never react, standard advice is ahead (13.8% against 14.4%).

**No simple rule is safe.** Keeping to the run, tight marking, two lane-blocking rules and dropping 1.5 m towards goal each made 40% to 66% of passes worse than standing still against the worst case within 3.5 m.

## Checked against real matches

* **Real passes.** Defenders enter the model through whether the pass arrives. On matches left out, that part separates completed from failed final-third passes with AUC 0.80, against 0.61 from distance alone.
* **Real possessions.** At every second of attacking-third possession, 7,752 moments, we planned each defender alone against the worst case, as the interactive page does. With the ball in the same area, each metre real defenders stood further from that advice raised the odds of the possession ending in a shot by 27% (95% interval 8% to 49%), beyond their distance to standard advice and to their own runs, and beyond 200 shuffled fake advices (p = 0.005). We wrote the test down beforehand. Planning all six together on a coarser grid pointed the same way but did not beat the fakes (p = 0.11).

## For coaches

When standard advice opened the main threat's passing lane by half a metre or more, 51% of those passes backfired against the worst case; by a metre, 65%; by one and a half, 91%. Reply-aware advice keeps defenders nearer the ball and that lane.

## Limits

* Apart from the checks above, these are model estimates for set-ups nobody played.
* Across passes the model predicts real shots no better than ball position, and seven earlier checks at the moment of the pass found no link to real shots.
* The goalkeeper never moves, players are points, nobody presses the passer.
* Intervals, the method, every test and known issues are in [docs/technical_report.pdf](docs/technical_report.pdf).

## Tools

* **[The interactive page](https://kongyunhuang.github.io/attack-moves-second-page/)** runs the engine in your browser, bit for bit as in Python.
* `pip install git+https://github.com/kongyunhuang/attack-moves-second` installs the package.
* `stress_test` checks any defensive set-up in seconds, DataBallPy's included, and a tested patch lets DataBallPy plan for the reply (docs/API.md).

## Reproduce

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
python -m acup.verify numbers           # rechecks numbers in seconds
bash scripts/quickstart.sh              # our video's pass, a few minutes
python scripts/download_data.py         # optional, 3.2 GB
WORKERS=8 MAIN_ONLY=1 bash scripts/reproduce.sh     # optional, main result, ~17 hours
WORKERS=8 bash scripts/reproduce.sh     # optional, everything, ~147 hours
```

## Licence and data

MIT licence (LICENSE.md). Data from github.com/SkillCorner/opendata (MIT), body pose from huggingface.co/datasets/SkillCorner/opendata-bodypose.

## References

Spearman (2018), Beyond Expected Goals. Shaw (2020), LaurieOnTracking. Cascioli et al. (2025), Quantifying Off-Ball Defensive Impact through Cover Shadows, Hudl Performance Insights.
