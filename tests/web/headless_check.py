"""
headless_check.py, open the interactive page in a headless browser, collect console errors, run the page self-check and take screenshots at desktop and phone width
============================
Needs playwright (pip install playwright, then python -m playwright install).
Uses the Chromium and WebKit bundled with Playwright (whichever is available) to open web/index.html (file://), waits until the page is ready, then
  1. collects console errors and page exceptions; one of them fails the check
  2. calls window.__acup.runSelfcheck(); the self-check requires all values to be bit-for-bit identical; then reads the badge at the lower right (the browser recomputes the current scene and compares it with Python)
  3. takes one 2D board screenshot each at desktop width 1440 and phone width 390; in 3D mode it also takes the broadcast, top-down and player-view shots (3D needs the network to load three.js; without it, 3D is skipped and this is recorded)
  4. clicks one defender, moves it to R, and takes another screenshot
Screenshots go to <output dir>/ and the result to <output dir>/headless_check.json.

Input  web/index.html and web/data/
Output  screenshot PNGs, headless_check.json; exit code 1 on failure

Usage
  python tests/web/headless_check.py results/web_check [chromium|webkit|firefox ...]
"""
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
URL = (ROOT / 'web' / 'index.html').resolve().as_uri() + '?view=board&nodemo=1&full=1'


def run(kind, out):
    rep = dict(browser=kind, console_errors=[], page_errors=[], shots=[])
    with sync_playwright() as p:
        try:
            b = getattr(p, kind).launch()
        except Exception as e:
            rep['launch_error'] = str(e).split('\n')[0]
            return rep
        for name, w, h in (('desktop', 1440, 900), ('mobile', 390, 844)):
            pg = b.new_page(viewport=dict(width=w, height=h), device_scale_factor=1)
            pg.on('console', lambda m: rep['console_errors'].append(m.text) if m.type == 'error' else None)
            pg.on('pageerror', lambda e: rep['page_errors'].append(str(e)))
            pg.goto(URL)
            pg.wait_for_function('window.__acup && window.__acup.ready', timeout=60000)
            pg.wait_for_timeout(800)
            rep['ua'] = pg.evaluate('navigator.userAgent')
            rep[f'parity_{name}'] = pg.evaluate('window.__acup.st.parity')
            shot = out / f'{kind}_{name}_2d.png'; pg.screenshot(path=str(shot)); rep['shots'].append(shot.name)
            if name == 'desktop':
                # self-check
                chk = pg.evaluate('window.__acup.runSelfcheck()')
                rep['selfcheck'] = {k: chk[k] for k in ('ok', 'n', 'total', 'sec')}
                rep['selfcheck_diffs'] = [l for l in chk['out'] if l.startswith('DIFF')]
                # click one defender, move it to R, wait for the animation
                pg.evaluate('''() => { const a = window.__acup; const d = a.st.pass.res.defs[0]; a.st.sel = d.id; a.st.dirty = a.st.panelDirty = true; }''')
                pg.wait_for_timeout(300)
                shot = out / f'{kind}_{name}_2d_selected.png'; pg.screenshot(path=str(shot)); rep['shots'].append(shot.name)
                pg.evaluate('window.__acup.setSetup("R")'); pg.wait_for_timeout(1600)
                shot = out / f'{kind}_{name}_2d_R.png'; pg.screenshot(path=str(shot)); rep['shots'].append(shot.name)
                rep['danger_after_R'] = pg.evaluate('document.getElementById("bigD").textContent')
                rep['BR_R'] = pg.evaluate('window.__acup.st.pass.res.BR_R')
                # 3D
                has3d = pg.evaluate('!!window.__acup && !!document.querySelector("#view3d canvas")')
                rep['three_loaded'] = has3d
                if has3d:
                    pg.evaluate('window.__acup.setMode("3d")'); pg.wait_for_timeout(1200)
                    for cam in ('close', 'broadcast', 'tactical', 'eyes'):
                        pg.evaluate(f'window.__acup.setCam("{cam}")'); pg.wait_for_timeout(700)
                        shot = out / f'{kind}_{name}_3d_{cam}.png'; pg.screenshot(path=str(shot)); rep['shots'].append(shot.name)
                    # a match that has pose data
                    pg.evaluate('window.__acup.setMatch(1925299)'); pg.wait_for_function('window.__acup.st.mid === 1925299', timeout=60000); pg.wait_for_timeout(1500)
                    pg.evaluate('window.__acup.setCam("broadcast")'); pg.wait_for_timeout(600)
                    rep['pose_loaded'] = pg.evaluate('!!window.__acup.st.poseKey')
                    shot = out / f'{kind}_{name}_3d_pose.png'; pg.screenshot(path=str(shot)); rep['shots'].append(shot.name)
                    pg.evaluate('window.__acup.setSetup("R")'); pg.wait_for_timeout(1600)
                    shot = out / f'{kind}_{name}_3d_pose_R.png'; pg.screenshot(path=str(shot)); rep['shots'].append(shot.name)
            pg.close()
        b.close()
    return rep


if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/web_check'); out.mkdir(parents=True, exist_ok=True)
    kinds = sys.argv[2:] or ['chromium']
    reps = []
    for k in kinds:
        t0 = time.time(); r = run(k, out); r['seconds'] = round(time.time() - t0, 1); reps.append(r)
        print(json.dumps({kk: v for kk, v in r.items() if kk not in ('shots',)}, ensure_ascii=False), flush=True)
    (out / 'headless_check.json').write_text(json.dumps(reps, indent=1, ensure_ascii=False))
    bad = any(r.get('console_errors') or r.get('page_errors') or r.get('launch_error') or (r.get('selfcheck') and r['selfcheck']['ok'] != r['selfcheck']['n']) for r in reps)
    sys.exit(1 if bad else 0)
