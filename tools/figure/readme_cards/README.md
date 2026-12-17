# The README's figure card

The README's figure, how often each kind of advice backfires, is the card `#fig=2` in `cards.html`, rendered by `render.py` on GitHub's dark and light page colours (`docs/fig2_dark.png`, `docs/fig2_light.png`); the README shows the one that matches the reader's setting.

## Render

```bash
pip install -e .[figures]                 # Playwright, once
python -m playwright install chromium     # once, if Google Chrome is not installed
python tools/figure/readme_cards/render.py            # writes docs/fig2_dark.png and docs/fig2_light.png
python tools/figure/readme_cards/render.py --check    # the numbers and words only, no browser
```

`scripts/reproduce.sh` runs it in step 9 when Playwright is installed. The published images were made with Playwright 1.62 and Google Chrome 158 on macOS; another browser or system can differ by a few pixels of font smoothing.

## Where the numbers come from

Every number on the cards sits in an element of `cards.html` that names its key in `results/evidence/numbers.json` (`data-key`) and its format (`data-fmt`). `render.py` writes each number from that file and sets each bar's length from the same keys (`data-bar`, `data-bar-max`). The words "1 in 80", "Never" and "Under 1 in 100" stay as written, and `render.py` stops if one of them does not fit its number (Never only for 0, Under 1 in N only below 1/N, 1 in N within a quarter of 1/p). It also stops if a digit is left outside those elements, apart from "20 A-League matches", "3.5 m", "0.9 m" and the shirt number in "D. Pierias (20)". `python -m acup.verify numbers` recomputes every key the cards name from the per-pass table.

## The card of one pass

`#fig=1` is one pass, match 1996435, pass 8_828, under the two kinds of advice, the story our 3-minute video tells. It is kept as a card and not rendered. Its two pitches, `img/board_static.png` and `img/board_robust.png`, are pictures, 900 × 750 crops (x 920 to 1820, y 110 to 860) of 1920 × 1080 frames of the video: `web/index.html` in its board view under the static plan (standard advice) and under the robust plan (reply-aware advice), with a darker colour scheme and marks added for the video. When the frames were taken, the page's spots for the six moved defenders under both plans matched `results/evidence/figure1.json` to the millimetre. The same pass drawn from its geometry, with every spot, is `docs/figures/fig1_pitch.png` (`tools/figure/fig1.py`).

## Fonts

Barlow Semi Condensed (The Barlow Project Authors) and Big Shoulders Display (The Big Shoulders Project Authors), in `fonts/`, under the SIL Open Font License 1.1, whose text is beside them.
