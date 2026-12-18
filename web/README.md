# Interactive page

Broadcast-style 3D replay and a 2D tactics board for every final-third pass in the 20 matches, with the adversarial positioning engine running in the browser.

## Open it

The page with all 20 matches runs online at https://kongyunhuang.github.io/attack-moves-second-page/ (repository kongyunhuang/attack-moves-second-page, which also carries the data files). A fresh clone has no `web/data/`: those files hold the tracking positions of the 20 matches, which the competition rule keeps out of the repository, so `web/index.html` has nothing to show until they are built. Step 1 below builds them in about two minutes from a full run's results (117 s, timed on an Apple M4); without those results, step 0 runs everything the page needs first.

```bash
# 0. from a fresh download to the page, which runs the converged engine, the reaction-only and robust plans on every pass, the judges,
#    the page's single-defender analysis and the data files. About 32 hours, timed on an Apple M4 Pro with 8 processes
#    (the sum of the parts timed in the header of scripts/reproduce.sh, not one timed run)
PAGE_ONLY=1 WORKERS=8 bash scripts/reproduce.sh
# 1. only the data files, after a full run (about 170 MB, not part of the repository by the competition rule; about two minutes)
ACUP_FPMATH=pure python -u -m acup.webdata --results results --out web/data
# 2. open web/index.html in a browser (double-click works; served over HTTP the judge runs in a background worker)
```

These commands read the raw data from `data/` (filled by `python scripts/download_data.py`, about 1.9 GB of tracking and events plus 1.3 GB of body pose that only the page's skeletons use; `--skip-pose` leaves the pose out), or from the directory in `ACUP_DATA`. `PAGE_ONLY=1` skips the parameter refit, the tests, the leave-one-match-out run, the robustness settings, the danger model variants and the offside check; the page needs none of them. To see the main example without any of this, `bash scripts/quickstart.sh` downloads one match, prints its numbers and builds the page's data for that one pass (`acup.webquick`), so `web/index.html` opens on it in the full view, in a few minutes; it leaves a full build of `web/data/` as it is.

three.js 0.169.0 ships in `web/vendor/`. Opened from a file, the page takes three.js from jsdelivr instead, because Chrome does not let a file page import local module files. The 3D view's post-processing comes from jsdelivr and the typefaces (Big Shoulders Display, Barlow Semi Condensed, and Noto Sans SC for Chinese) from Google Fonts. Offline the board works with the system fonts, and a page served over http keeps its 3D view, drawn without post-processing. Body-pose skeletons exist for matches 1925299 and 1996435 (the two matches SkillCorner released pose data for); in the other matches players are drawn as running figures.

`scripts/reproduce.sh` produces everything the page needs as part of the full pipeline (step 8). `acup.webdata` reads `results/engine`, `results/robust/blend_plan/per_pass_lam0.5.jsonl` (the robust plan), `results/converged/` (web_judged.jsonl, web_judged_lam0.5.jsonl, single/, moments/), `results/passes.jsonl`, `results/prev_states.jsonl`, `results/evidence/` and the raw data. The plans are searched offline; the page never searches them itself.

## What you can do

The page is laid out like a TV tactics segment: the picture on top, a black transport strip under it, and one white lower third with the words, the chart and the selected defender.

- The page opens on the play, rounds of two moments with one defender each (`ROUNDS` in `acup.webdata`). Round 1 has two moments where the static plan backfires; a later round has two of those, two controls where the static plan holds, or one of each, in a fixed sequence, and "Play again" goes to the next round. A still asks where he should stand; drag him on the board and the attack reacts to your spot. The replay then shows the static plan's spot (safest with the attack frozen; in a backfire worse than staying put once the attack reacts, with the reason in one line) and the robust plan's spot, the robust plan for him alone (`acup.single_blend`), and the end frame places your spot among them (within two points of a reference counts as the same, and a drop within a metre of the static plan's spot counts as that spot, on the end frame and on the result card alike; `docs/METHOD.md` gives how often two drops 0.3 m apart disagree). The result card gives the finding across all passes, with a strip of the three set-ups against how far the attackers can move, your round (first, from round 2 on), and your running score with its two ways to win (beating the static plan where it backfires, matching it where it holds). The running score and the round under way stay in the browser (localStorage, when the browser allows it), so a reload keeps them; the address carries the moment and, from the moment you let go, your drop to the centimetre, and the result card's address carries every drop of the round and the running score, so a copied link opens the same card for someone else. The moments come from two pools of single-defender cases, 871 where the static plan's spot ends at least a point worse than staying put after the reaction and 5,511 where it ends at least two points better, filtered by the rules in `src/acup/moments.py` (68 and 2,721 pass); `docs/METHOD.md` has the rules and how a win is judged. "Explore every pass" or "All controls" opens the full page described below.

- The score bug at top left shows the match, the score and the clock in the teams' real kit colours. Click it to change the moment: pick a match and a scene. Scenes are grouped: featured, passes that led to a goal, largest backfires, largest robust gains, most dangerous moments, or all final-third passes of the match.
- The chart has one row per defence: staying put, "Static plan" (orange) and "Robust plan" (magenta), the names the video uses (the README calls them standing still, standard advice and reply-aware advice). On each row the hollow dot is the chance of a shot with the attack frozen and the solid dot is the chance once the attack reacts, so a long bar means the plan does not survive the reaction. A cursor and a large number follow the clip. Click a row to put the defence there. Probabilities are shown as percentages with one decimal, differences as percentage points.
- Under the chart, "If the attackers can move" has six steps (0, 0.875, 1.75, 2.5, 3.5 and 5.25 m). It keeps every spot where it is and reads each defence's stored value for that reach. With the attack reacting, the picture shows the reply at that reach as well. The browser judges it with the same rule as the stored values and draws it when its value is the stored one to the last bit (otherwise, and for the visitor's own move, the picture keeps the reply within 3.5 m, and the line under the slider says so). The visitor's own row has a number only at 3.5 m. A link under it adds the fixed-reach plan ("3.5 m only", searched against a reaction within 3.5 m only) as a fourth row, for comparison.
- "Watch the comparison" plays staying put, the static plan and the robust plan in turn. The first scene does this on its own when the page opens. "Attack reacts" switches the reaction off and on.
- Play the clip in 3D or on the board. It starts 6 s before release and runs to 3 s after; when the move goes on to a shot or a goal it runs on to 2.5 s after that (up to 12 s after release), and a plate on the picture says who shot and whether it went in. A shot, a goal and an own goal are taken from the event data's `game_interruption_after`, which matches the 63 goals with a recorded last possession.
- The 3D opens on a low close-up from behind the selected defender, with where he stood, S and R all in frame and the ball in the distance. As soon as the clip plays, the close-up cuts to a touchline camera that follows the ball, so the goalmouth comes into frame at the end of a move. The camera menu also has broadcast (with the number painted on the turf), overhead, follow, first person and free. Dragging or scrolling on the picture from any camera switches to free. "Back to the pass" returns to the release frame.
- On a desktop, "Hide data" at the right end of the transport strip folds the lower third away, so the picture takes the whole height above the strip; "Show data" brings it back, and the browser remembers the choice. A phone has no such button, since there the picture stays on top while the lower third scrolls under it.
- On the board, drag empty grass to pan, scroll or pinch to zoom, or use the buttons at the bottom right; the frame otherwise follows the ball and the players around it.
- Click a defender to see how far he could move, his spots under the static and the robust plan, and how far apart they are. "Who he covers" opens a table of the receivers: picked, arrives, threat, danger (their product, adding up to the headline), and how much each receiver's danger would rise without him, now and with the whole defence at the robust plan. "Move only him" runs the single-defender analysis.
- Drag a defender on the board (clamped to the pitch, with a warning when he leaves his reachable disc); the attack reacts when you let go. The browser judges the new set-up with the same rule as Python, the larger of the solver reaction and the reaction on a grid of step rad / 28. The quick reaction shows first, marked as being refined, and the full judge follows (`js/worker.js` when the page is served over HTTP, the main thread on file://).
- "Method" opens a panel with the layers (zoom to the action, who reaches the ball first, pass options, reach, velocity arrows, all names, minimap, ball trail), the verification against Python, and the method notes. The badge re-judges the current scene's three stored defences when it opens; the self-check re-judges staying put, the static plan and the robust plan of 12 scenes (six values each) and reports how many scenes are bit-identical with Python.
- The page opens in English. Switch the language in the top bar (English, Spanish, Chinese); `?lang=es` or `?lang=zh` in the URL does the same and the choice is remembered in the browser. Player and team names are never translated, and the numbers are the same in every language (Spanish writes them with a decimal comma). All page text lives in `js/i18n.js`.
- Restarts: the tracked ball at a corner, throw-in, goal kick or kick-off is sometimes metres from where the laws put it. The page draws the ball and the taker at the legal spot, with a dashed ring and path and a caption, and blends them back into the tracking by the first touch. This changes display frames only. The model reads the unmoved tracking, and every release frame is checked against it. Free kicks have no legal spot, so their ball is not moved.
- URL options: `?view=board` opens on the board instead of 3D, `?nodemo=1` skips the opening comparison, `?fps=1` shows the measured frame rate, longest frame and quality step on the picture, `?fx=1` forces full quality (adds ambient occlusion, 2x pixel ratio, never steps down).

## Files

| File | Role |
| --- | --- |
| `index.html` | page, styles, importmap for three.js |
| `js/fpmath.js` | exp, log, hypot in plain arithmetic (fdlibm formulas, no fused multiply-add), identical in every browser and in `acup.fpmath` pure mode |
| `js/engine.js` | the engine, operation for operation the same as `acup` (pitch control, danger, best reaction, descent, `solvePass`, `solveSingle`, `judgeReply`, `explain`); the page reads the plans from its data and uses the engine to judge set-ups |
| `js/i18n.js` | the page text in English, Spanish and Chinese |
| `js/worker.js` | judges a visitor's own set-up off the main thread (`judgeReply`, the larger of the solver reaction and the rad / 28 grid reaction); on file:// browsers refuse workers and `app.js` runs the same function itself |
| `js/app.js` | state, data loading, 2D board, panels, self-check |
| `js/view3d.js` | three.js scene, rigged player bodies, floodlight shadows, post-processing, cameras, turf graphics, labels |
| `assets/figure_glb.js` | the player body and its four running cycles as a base64 GLB, built by `tools/figure/build_figure.py` from Quaternius Universal Base Characters and Universal Animation Library (both CC0 1.0, https://quaternius.com) |
| `data/` | generated by `acup.webdata`, git-ignored |

Data file limits (enforced by `acup.webdata`): `index.js` 2 MB, each match file 6 MB, each pose file 1.5 MB, total 350 MB. Measured on the 20 matches: 167.4 MB in total.

## Browser and Python agree bit for bit

`Math.exp` and `Math.log` differ in the last bit between JavaScript engines: on this machine Chrome 156, Safari 26.6 and Node 25.3 disagree with each other on about 9% of inputs for exp and 7% for log, and Safari's `Math.hypot` differs on 37% (`tests/parity/browser_probe.py`). The page therefore ships its own `fpmath.js`, and the Python package has a matching `ACUP_FPMATH=pure` mode. With that, Chrome, Edge, Safari and Node return the same bits as Python on two million inputs per function and on every scene checked.

```bash
node tests/parity/gen_fpmath.js OUT && node tests/parity/gen_fpmath_pure.js OUT
python tests/parity/check_fpmath_pure.py OUT          # Python pure mode vs fpmath.js, 2,000,000 inputs
python tests/parity/browser_probe.py OUT chrome safari # real browsers vs node, Math vs fpmath.js
ACUP_JS_MATH=pure node tests/parity/js_reference.js joint results/passes.jsonl OUT/js_joint_pure.jsonl 13 2 -
ACUP_FPMATH=pure python tests/parity/compare.py joint results/passes.jsonl OUT/js_joint_pure.jsonl 4
python tests/web/headless_check.py results/web_check chromium webkit firefox   # needs the playwright package and its browsers
python tests/web/walkthrough.py results/web_check webkit          # drives every control of the page, 131 assertions (135 in chromium), screenshots; chromium, webkit or firefox
python tests/web/touch_phone.py results/web_check                 # Chrome as a 390 x 844 touch phone: both moments, the result card and the full page with touch drags and taps
python tests/web/motion_check.py results/web_check --full          # plays clips on a fixed 60 Hz clock and checks foot-to-ball contact, continuity, pause, board framing, goal plates and restart placement
python tests/web/real_pace.py results/web_check main --pos 0,0 --size 1920,1080   # plays clips in a real Chrome window and reports frame rate and missed refreshes on the real display
python tests/web/browser_report.py results/web_check chrome edge safari safari-file   # real browsers run the page's self-check
```

`walkthrough.py` loads the page, places the defence at S and R and checks the displayed danger and the chart's six values against the Python values, checks the state plate and the timeline labels, clicks and drags defenders, moves the reach slider, plays the clip, visits scenes in both attacking directions and on 104, 105 and 106 m pitches, switches the five 3D cameras, switches the three languages, checks the top bar at 1280 and 1024 px, and checks the phone layout including the scene drawer. `browser_report.py` opens the page in the real browsers installed on the machine; Safari is opened in a background tab with no change to its settings, which makes its self-check slow (about 5 minutes instead of 22 s) because Safari throttles background tabs.

Playwright's Chromium 151, WebKit 26.5 and Firefox 153 pass the walkthrough (131 assertions each, mouse and keyboard, desktop and a 390 px phone layout, with a judge slowed to 9 s in every engine and, in Chromium only, 4 more with the CPU throttled) with no console errors, and Chrome 158 passes `touch_phone.py` (37 checks, a slow phone among them; the touch drags go through Chrome's input pipeline, which Playwright offers only for Chromium). The self-check gives 12 of 12 scenes bit-identical. Served over HTTP, the judge runs in `js/worker.js` and returns the same bits as on file://.

The default Python mode (`ACUP_FPMATH=v8`) reproduces Node's `Math` functions and is what `results/engine` and the README numbers use. Between the two modes, the 3,407 final-third passes give identical positions everywhere and danger values that differ by at most 2.2e-16 (0.3% of values differ in the last bit).
