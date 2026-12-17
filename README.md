<h1 align="center">The attack moves second</h1>

<p align="center"><b>Standard positioning advice made a shot more likely than standing still on about 1 pass in 80.<br>Advice that plans for the attackers' reply never did.</b></p>

<p align="center"><b><a href="https://kongyunhuang.github.io/attack-moves-second-page/">Try it in your browser, no install</a></b>. Drag a defender and watch the attack react.</p>

https://github.com/user-attachments/assets/cff8e543-85a5-4c6a-bc4b-7f03e23dcbe0

<p align="center"><sub>The project in 43 seconds, no sound. The full story, with voice-over, is our <a href="https://youtu.be/ZdF0hIcs0eg">3-minute video on YouTube</a>.</sub></p>

<p align="center">
<a href="docs/technical_report.pdf"><img src="https://img.shields.io/badge/technical%20report-PDF%2C%2016%20pages-ff6a00?style=for-the-badge&labelColor=0a0b10" alt="Technical report, PDF, 16 pages"></a>
<a href="https://kongyunhuang.github.io/attack-moves-second-page/"><img src="https://img.shields.io/badge/interactive%20page-drag%20a%20defender-ff1f8f?style=for-the-badge&labelColor=0a0b10" alt="Interactive page, drag a defender"></a>
</p>

<p align="center">
<img src="https://img.shields.io/badge/Analytics%20Cup%202.0-defensive%20positioning-0a0b10" alt="Analytics Cup 2.0, defensive positioning">
<img src="https://img.shields.io/badge/data-SkillCorner%20A--League%202024%2F25-0a0b10" alt="Data, SkillCorner A-League 2024/25">
<img src="https://img.shields.io/badge/python-3.10-c24e00" alt="Python 3.10">
<a href="LICENSE.md"><img src="https://img.shields.io/badge/license-MIT-c24e00" alt="MIT licence"></a>
</p>

<p align="center">
<a href="#the-problem">The problem</a> &nbsp;·&nbsp;
<a href="#one-pass">One pass</a> &nbsp;·&nbsp;
<a href="#how-we-tested-it">Method</a> &nbsp;·&nbsp;
<a href="#what-we-found">Results</a> &nbsp;·&nbsp;
<a href="#limits">Limits</a> &nbsp;·&nbsp;
<a href="#reproduce-it">Reproduce</a>
</p>

<p align="center"><sub>Kongyun Huang and Xudong Yang · 20 A-League matches</sub></p>

## The problem

A defender steps across to cut the pass to the striker. Good move. Then another attacker bends his run into the space the defender just left, and the pass goes there instead.

The defender moved first. The attack moved second.

The simplest positioning models assume attackers never react, like a chess player who never considers the reply. We test their advice against attackers who do react.

## Two kinds of advice

Positioning advice tells each defender where to stand as a pass is about to be played. We compare two kinds.

* **Standard advice** puts defenders in the best spots if nobody reacts.
* **Reply-aware advice** puts them in spots that stay good once the attackers react.

Advice **backfires** when, against the same kind of reaction, moving leaves a shot more likely than standing still.

## One pass

Every number here is the chance of a shot after the pass, so lower is better for the defence. In our [3-minute video](https://youtu.be/ZdF0hIcs0eg), standard advice moves Sydney's J. Courtney-Perkins infield. It promises a 24% chance of a shot, if nobody reacts. Then Adelaide's attackers bend their runs by less than a metre. Jovanovic is free and the chance jumps to 55%. Had Sydney stood still, the same kind of reaction would give 43%, so the advice backfired.

Reply-aware advice keeps Courtney-Perkins in the path of the low pass to Jovanovic. After the same kind of reaction it gives 28.5%.

## How we tested it

We froze 3,407 passes into the attacking third from 20 matches. Up to six defenders near the ball could each move at most 3.5 m, about one second of running. Then the passer's four likeliest targets reacted, in two ways.

* **Realistic reaction.** Each attacker drifts off his run by a gap copied from a real receiver on another pass in the same match.
* **Worst case.** Each attacker in turn takes the most dangerous spot within 3.5 m of where he was heading.

Real attackers do lean that way. In the second before each pass, real receivers drifted towards the spot our worst case picks, more than a shuffled control did, though only by about 3 cm on average.

Reply-aware advice plans against an even mix of realistic reactions and worst cases. We then test it on realistic reactions it never saw while planning.

**Chance of a shot** is our model's estimate that the pass leads to a shot. For each possible receiver it multiplies the chance he is picked, the chance the ball reaches him and how often a shot follows from his spot, then adds these up. It builds on pitch control (Spearman, 2018; Shaw, 2020) and passing lanes (Cascioli et al., 2025).

## What we found

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/fig2_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/fig2_light.png">
  <img src="docs/fig2_light.png" alt="How often the advice backfires" width="100%">
</picture>
<p align="center"><sub>Figure 1. How often each kind of advice backfires over 3,407 passes, and the average chance of a shot.</sub></p>

**Both kinds of advice beat standing still (20.1%) on average, and the averages are close. But only reply-aware advice never backfired against realistic reactions.**

Standard advice comes out ahead only if attackers do not react at all (13.8% against 14.4%).

## Where the defenders end up

On average, reply-aware advice keeps defenders closer to the ball and to the passing lane of the most dangerous attacker.

## Limits

* These are model estimates, not match results.
* Across different passes the model predicts real shots no better than ball position. So we only use it to compare set-ups for the same pass.
* The goalkeeper never moves, players are points, and nobody presses the passer.
* Every number, per-match 95% intervals, the method and known issues are in docs/technical_report.pdf.

## Tools

Our code calls standard advice the static plan and reply-aware advice the robust plan.

* **[The interactive page](https://kongyunhuang.github.io/attack-moves-second-page/)** runs the engine in your browser, matching Python bit for bit in our parity tests. Pick any final-third pass, drag any outfield defender and watch the attack react. It opens on a short game, in English, Spanish or Chinese.
* `acup.api.plan` builds both plans for a pass in minutes.
* `stress_test` checks any defensive set-up in seconds, including DataBallPy's positions (docs/API.md).
* A patch for DataBallPy, with tests, lets its optimiser plan for the reply too (docs/databallpy_reply_aware.patch).

## Reproduce it

A judge needs only the first four lines, which take a few minutes. The last two, for researchers, take around 147 hours.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
python -m acup.verify numbers           # rechecks the numbers, 2 s
bash scripts/quickstart.sh              # the pass from our video, a few minutes
python scripts/download_data.py         # optional, all 20 matches, 3.2 GB
WORKERS=8 bash scripts/reproduce.sh     # optional, everything, ~147 hours
```

## Licence and data

Code under the MIT licence (LICENSE.md). Data from github.com/SkillCorner/opendata (MIT), body pose from huggingface.co/datasets/SkillCorner/opendata-bodypose.

## References

* Spearman, W. (2018). Beyond Expected Goals. MIT Sloan Sports Analytics Conference.
* Shaw, L. (2020). LaurieOnTracking. github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking
* Cascioli, L., Wang, A., et al. (2025). Quantifying Off-Ball Defensive Impact through Cover Shadows. Hudl Performance Insights Conference.
