"""
real_pace.py, play clips in a real Chrome window and measure frame rate and dropped frames on a real screen
============================
A headless browser is fixed at 60 Hz and cannot show problems of a real screen (on a 100 Hz external display one frame lasts only 10 ms). This script uses the local Chrome with a separate temporary profile and a visible window,
so the user's own windows and accounts are not touched. Each camera shot plays for 5 seconds. It records the requestAnimationFrame intervals, takes the median interval as the refresh period, and counts an interval above 1.5 periods as one missed refresh.
Needs playwright (pip install playwright, then python -m playwright install) and Google Chrome.

Input  web/index.html
Output  terminal print of frame rate, dropped-frame share, canvas size and quality level for each shot; <result dir>/real_pace_<label>.json; exit code 1 if more than 2% of frames are dropped or the quality level was lowered

Usage
  python -u tests/web/real_pace.py results/web_check <label> [--pos 0,0] [--size 1920,1080]
"""
import asyncio, json, statistics, sys
from pathlib import Path
from playwright.async_api import async_playwright
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); tag = sys.argv[2]
POS = sys.argv[sys.argv.index('--pos') + 1] if '--pos' in sys.argv else '40,40'
SIZE = sys.argv[sys.argv.index('--size') + 1] if '--size' in sys.argv else '1600,950'
SCENES = [(1925299, '8_10', 'pose'), (2017461, '8_525', 'clip')]
ARGS = ['--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling', f'--window-position={POS}', f'--window-size={SIZE}']
RUN = r'''async ([cam, who, secs]) => { const A = window.__acup, st = A.st, wait = ms => new Promise(r => setTimeout(r, ms));
  if (st.playing) document.getElementById('play').click(); st.sel = who === 'p' ? st.pass.rec.passer : st.pass.rec.target; A.view3d.select(st.sel); A.setCam(cam); A.setFrame(Math.max(0, st.rel - 30)); await wait(1200);
  document.getElementById('play').click(); const d = []; let last = 0, t0 = 0;
  await new Promise(res => { const tick = t => { if (last) d.push(t - last); else t0 = t; last = t; if (st.playing && t - t0 < secs * 1000) requestAnimationFrame(tick); else res(); }; requestAnimationFrame(tick); });
  if (st.playing) document.getElementById('play').click();
  const c = document.querySelector('#view3d canvas');
  return { d, dpr: devicePixelRatio, canvas: [c.width, c.height], q: A.view3d.fxStep() }; }'''
def summary(d):
    s = sorted(d); n = len(s); period = statistics.median(s)
    return dict(n=n, fps=round(1000 * n / sum(d), 1), period=round(period, 1), p99=round(s[int(n * .99)], 1), max=round(s[-1], 1), miss=round(sum(x > 1.5 * period for x in d) / n * 100, 2))
async def main():
    res = {}; q = 0
    async with async_playwright() as p:
        b = await p.chromium.launch(channel='chrome', headless=False, args=ARGS)
        ctx = await b.new_context(no_viewport=True); pg = await ctx.new_page(); errs = []
        pg.on('pageerror', lambda e: errs.append(str(e)[:200]))
        await pg.goto((ROOT / 'web/index.html').as_uri() + f'?nodemo=1&full=1#{SCENES[0][0]}/{SCENES[0][1]}')
        await pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.view3d', timeout=120000)
        await pg.wait_for_timeout(2500)
        for mid, ev, kind in SCENES:
            await pg.evaluate('async ([m, e]) => { const A = window.__acup; if (A.st.mid !== m) await A.setMatch(m, e); else if (A.st.ev !== e) await A.setScene(e); }', [mid, ev]); await pg.wait_for_timeout(1500)
            for cam, who in (('close', 'p'), ('eyes', 'p'), ('eyes', 't'), ('broadcast', 'p'), ('follow', 'p')):
                r = await pg.evaluate(RUN, [cam, who, 5]); k = f'{kind}/{cam}/{who}'; res[k] = dict(summary(r['d']), canvas=r['canvas'], dpr=r['dpr'], q=r['q']); q = max(q, r['q'])
                print(k, res[k], flush=True)
        await b.close()
    miss = sum(v['miss'] for v in res.values()) / len(res)
    print(f'mean dropped frames {miss:.2f}%, mean frame rate {sum(v["fps"] for v in res.values()) / len(res):.1f}, highest quality level {q}, errors {errs}')
    (OUT / f'real_pace_{tag}.json').write_text(json.dumps(res, indent=1))
    sys.exit(0 if miss <= 2 and q == 0 and not errs else 1)
asyncio.run(main())
