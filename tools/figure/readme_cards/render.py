"""
render.py, the README's figure card with its numbers filled in from numbers.json, saved as PNG in a dark and a light version
============================
Reads cards.html and results/evidence/numbers.json, writes each number into its element (data-key and data-fmt) and each bar's width
(data-bar over data-bar-max), checks that the words "1 in N", "Under 1 in N" and "Never" (data-fmt freq) agree with their number, and
that no digit is left outside those elements except in a few fixed phrases. Then opens the page in headless Chrome (Playwright; the
bundled Chromium when Chrome is not installed), 1200 px wide at device pixel ratio 2, waits for the fonts in fonts/, and saves #f2, how
often each kind of advice backfires, as PNG images 2400 px wide on GitHub's dark and light page colours; the README shows the one that
matches the reader's setting. The same browser on the same machine gives the same bytes; another browser or system may differ by a
few pixels of font smoothing.

Input   tools/figure/readme_cards/cards.html, fonts/; results/evidence/numbers.json
Output  docs/fig2_dark.png, docs/fig2_light.png (or the same names under --out <folder>)

Usage
  pip install -e .[figures] && python -m playwright install chromium     (once)
  python tools/figure/readme_cards/render.py
  python tools/figure/readme_cards/render.py --results <folder> --out <folder>
  python tools/figure/readme_cards/render.py --check      (the numbers and words only, no browser)
"""
import argparse
import asyncio
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PAGE = HERE / "cards.html"
FIXED = ("20 A-League matches", "3.5 m", "0.9 m", "D. Pierias (20)")   # the only digits allowed outside a data-key element (the data, the two reaches, a shirt number)
OUTPUTS = ((2, "dark", "fig2_dark.png"), (2, "light", "fig2_light.png"))   # (card, theme, file under --out, default docs/)
FONTS = ['900 60px "Big Shoulders Display"', '500 20px "Barlow Semi Condensed"', '600 20px "Barlow Semi Condensed"', '700 20px "Barlow Semi Condensed"']


class Marks(HTMLParser):
    """The elements with data-key (their key, format and text, in document order) and with data-bar (their key and full-width key)."""

    def __init__(self):
        super().__init__()
        self.nums, self.bars, self._open = [], [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "data-key" in a:
            self._open = dict(key=a["data-key"], fmt=a.get("data-fmt", ""), text="", tag=tag)
        if "data-bar" in a:
            self.bars.append(dict(key=a["data-bar"], max=a["data-bar-max"]))

    def handle_data(self, data):
        if self._open is not None:
            self._open["text"] += data

    def handle_endtag(self, tag):
        if self._open is not None and tag == self._open["tag"]:
            self.nums.append(self._open)
            self._open = None


def marks(html=None):
    p = Marks()
    p.feed(html if html is not None else PAGE.read_text())
    return p.nums, p.bars


def fmt(v, how):
    if how == "int":
        return f"{int(round(v)):,}"
    if how in ("pct0", "pct1"):
        return "0%" if v == 0 else f"{100 * v:.{how[-1]}f}%"
    raise ValueError(f"unknown data-fmt {how}")


def freq_ok(text, p):
    """Never only for 0; Under 1 in N only below 1/N; 1 in N within a quarter of 1/p (one significant figure)."""
    t = text.strip()
    if t == "Never":
        return p == 0
    m = re.fullmatch(r"Under 1 in ([\d,]+)", t)
    if m:
        return 0 < p < 1 / int(m[1].replace(",", ""))
    m = re.fullmatch(r"1 in ([\d,]+)", t)
    if m:
        return p > 0 and abs(int(m[1].replace(",", "")) * p - 1) <= 0.25
    return False


def fill(N):
    """The text of every data-key element and the width of every bar, from numbers.json, with the checks."""
    nums, bars = marks()
    texts, bad = [], []
    for q in nums:
        if q["key"] not in N:
            raise SystemExit(f"{q['key']} is not in numbers.json")
        v = N[q["key"]]
        if q["fmt"] == "freq":
            if not freq_ok(q["text"], v):
                bad.append(f"'{q['text']}' does not fit {q['key']} = {v}")
            texts.append(None)                       # the words stay as written
        else:
            t = fmt(v, q["fmt"])
            if t != q["text"].strip():
                print(f"  {q['key']}: cards.html says {q['text'].strip()}, numbers.json gives {t}; written {t}")
            texts.append(t)
    if bad:
        raise SystemExit("words that do not fit their numbers\n  " + "\n  ".join(bad))
    widths = [f"{100 * N[b['key']] / N[b['max']]:.2f}%" for b in bars]
    return nums, texts, widths


JS_FILL = """([texts, widths, fixed, id]) => {
  document.querySelectorAll('[data-key]').forEach((el, i) => { if (texts[i] !== null) el.textContent = texts[i]; });
  document.querySelectorAll('[data-bar]').forEach((el, i) => { el.style.width = widths[i]; });
  const c = document.getElementById(id).cloneNode(true);
  c.querySelectorAll('[data-key]').forEach(el => el.remove());
  let s = c.textContent; for (const f of fixed) s = s.split(f).join('');
  const left = s.match(/[^\\s]*\\d[^\\s]*/g) || [];
  // a bare wrapper (a span or data element with only data-key and data-fmt) becomes plain text again, so the line is shaped as one
  // run, as without the wrappers; any other element (a b, or one with a class) keeps its tag and loses only the two attributes
  document.querySelectorAll('[data-key]').forEach(el => {
    const bare = ['SPAN', 'DATA'].includes(el.tagName) && [...el.attributes].every(a => a.name === 'data-key' || a.name === 'data-fmt');
    if (bare) { const p = el.parentNode; el.replaceWith(document.createTextNode(el.textContent)); p.normalize(); }
    else { el.removeAttribute('data-key'); el.removeAttribute('data-fmt'); }
  });
  return left;
}"""


async def shoot(out, texts, widths):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        try:
            b = await p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            b = await p.chromium.launch(headless=True)
        pg = await b.new_page(viewport={"width": 1200, "height": 900}, device_scale_factor=2)
        for n, theme, name in OUTPUTS:
            await pg.goto(f"{PAGE.as_uri()}#fig={n}" + (f"&theme={theme}" if theme else ""))
            await pg.reload()
            await pg.evaluate("fs => Promise.all(fs.map(f => document.fonts.load(f)))", FONTS)
            await pg.evaluate("document.fonts.ready")
            left = await pg.evaluate(JS_FILL, [texts, widths, list(FIXED), f"f{n}"])
            if left:
                raise SystemExit(f"figure {n} has digits outside the data-key elements: {left}")
            await pg.wait_for_timeout(400)
            fams = await pg.evaluate("[...document.fonts].filter(f => f.status === 'loaded').map(f => f.family)")
            assert any("Big Shoulders" in f for f in fams) and any("Barlow" in f for f in fams), fams
            el = await pg.query_selector(f"#f{n}")
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            await el.screenshot(path=str(dest))
            print("saved", dest, flush=True)
        await b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS", str(REPO / "results")), help="the results folder (default results/, or RESULTS)")
    ap.add_argument("--out", default=str(REPO / "docs"), help="where fig2_dark.png and fig2_light.png go (default docs/)")
    ap.add_argument("--check", action="store_true", help="only fill in and check the numbers and words, no browser")
    a = ap.parse_args()
    N = json.loads((Path(a.results) / "evidence/numbers.json").read_text())
    nums, texts, widths = fill(N)
    for q, t in zip(nums, texts):
        print(f"  {q['key']:40s} {N[q['key']]:.6g}  {t if t is not None else q['text'].strip() + ' (checked)'}")
    print("  bars", widths)
    if a.check:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(shoot(out, texts, widths))


if __name__ == "__main__":
    main()
