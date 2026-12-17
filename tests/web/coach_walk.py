"""
coach_walk.py, the spotlight guide walked with real input, as a first visitor goes through it
============================
Opens the page in a fresh browser context (no guide seen yet) and does what each of the six steps asks, with real input only: drags the
defender (the mouse, or on a phone touch through Chrome's input pipeline), presses Got it, presses Continue, presses Got it, picks the static
plan's view (the guide then steps aside for four seconds, nothing dimmed), presses End tour. At every step it checks that the element under
the hole's centre is the lit element itself; that every
point of a 30 px grid outside the hole and the strap falls on the dimmed layer (in the first step "Leave him where he is" too); that the layer
is at least 60% opaque; that the strap stays clear of the hole, on screen and within 24 px of it, with its white line running from the strap's
edge to the hole's edge; that neither line of the strap ends on one or two characters, nor overflows it, and in Chinese that every line but
the last ends on punctuation, and that no Chinese tick note or number chip says 不动 (the tick is named for before the attack runs). In the
first step one white circle only is drawn: the hole's edge, on his reach circle (the board skips its own line, and in a screenshot the rays
across the edge cross one white line), and any badge lying across the edge is lifted above the dimmed layer, undimmed. In the fifth step the hole's sides lie on the view cell's own border (within 1 px); in the sixth the only control
in the hole is Next and the strap has no button. In the first step it also checks that the
defender's name tag and number chip lie above the dimmed layer, undimmed (their brightest pixels in a screenshot) and clear of the strap, and in the fourth, in
Chinese, that the digits of the bar's note stand as tall as the characters before them.
Input   a Playwright browser, the page address (file:// of web/index.html), a language, phone or desktop
Output  the checks of each step, and whether the walk ended with the guide closed and remembered
Usage   from coach_walk import walk; steps, done = walk(browser, base, 'zh', phone=True), and shot=f(page, step) to keep a picture of each step;
        more_walk(browser, base, 'zh') walks the result card's own step; lead_walk(browser, base, 'es') checks the 3D names' stems
"""
import io, math
from PIL import Image

# characters on an element's last line, and how many lines it has (one Range per character, grouped by their vertical middle)
ORPHAN = '''(el => { if (!el || !el.getClientRects().length) return null; const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), mids = []; let n;
  while ((n = w.nextNode())) for (let i = 0; i < n.length; i++) { if (!n.data[i].trim()) continue; const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + 1); const q = r.getClientRects()[0]; if (q && q.height) mids.push(q.top + q.height / 2); }
  if (!mids.length) return null; const lines = []; for (const m of mids) if (!lines.some(l => Math.abs(l - m) < 4)) lines.push(m);
  const last = Math.max(...lines); return { lines: lines.length, last: mids.filter(m => Math.abs(m - last) < 4).length, text: el.textContent.trim().slice(-12) }; })'''
orphan_ok = lambda o: o is None or o['lines'] == 1 or o['last'] >= 3

# the text of each line of an element, top to bottom (characters grouped by their vertical middle)
LINES = '''(el => { if (!el || !el.getClientRects().length) return null; const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), ch = []; let n;
  while ((n = w.nextNode())) for (let i = 0; i < n.length; i++) { if (!n.data[i].trim()) continue; const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + 1); const q = r.getClientRects()[0]; if (q && q.height) ch.push([q.top + q.height / 2, n.data[i]]); }
  const lines = []; for (const [m, c] of ch) { let l = lines.find(x => Math.abs(x.m - m) < 4); if (!l) lines.push(l = { m, s: '' }); l.s += c; }
  return lines.sort((a, b) => a.m - b.m).map(x => x.s); })'''
ZH_END = '，。；：、！？”）'
ZH_WHOLE = [r'[0-9][0-9.]*个百分点', r'[一二两三四五六七八九十]名防守者', '防守者', '射门概率', '百分点']


def zh_splits(elems):
    """the words and number-with-unit runs that a line break cuts in two, given each element's lines (spaces left out)"""
    import re
    out = []
    for L in elems:
        for a, b in zip(L or [], (L or [])[1:]):
            tail, head = a[-10:], b[:10]; s, cut = tail + head, len(tail)
            out += [s[m.start():m.end()] for p in ZH_WHOLE for m in re.finditer(p, s) if m.start() < cut < m.end()]
    return out
zh_ok = lambda ls: ls is None or all(l[-1] in ZH_END for l in ls[:-1])

CHK = '''(() => { const c = window.__acup.coach, h = c.hole, m = document.getElementById("coachMask"), cr = document.getElementById("coachCard").getBoundingClientRect(), W = innerWidth, H = innerHeight;
  const cx = h.circle ? h.cx : h.x + h.w / 2, cy = h.circle ? h.cy : h.y + h.h / 2, atC = document.elementFromPoint(cx, cy);
  const tgt = [document.getElementById("top"), document.querySelector('#playBars .brow[data-w="mine"]'), document.getElementById("playRetry"), document.getElementById("playBars"), document.getElementById("pvTool"), document.getElementById("playNext"), document.getElementById("moreBtn")][c.k];
  const inHole = (x, y, e) => h.circle ? Math.hypot(x - h.cx, y - h.cy) < h.r + e : x > h.x - e && x < h.x + h.w + e && y > h.y - e && y < h.y + h.h + e;
  const inCard = (x, y) => x > cr.left - 3 && x < cr.right + 3 && y > cr.top - 3 && y < cr.bottom + 3;
  const bad = [];   // every grid point outside the hole and the strap is the dimmed layer
  for (let x = 15; x < W; x += 30) for (let y = 15; y < H; y += 30) { if (inHole(x, y, 3) || inCard(x, y)) continue; const e = document.elementFromPoint(x, y); if (e !== m) bad.push([x, y, e ? (e.id || e.className || e.tagName) : null]); }
  const alpha = +getComputedStyle(m).backgroundColor.match(/[0-9.]+/g)[3];
  const rd = (r, x, y) => Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));   // distance from a point to the strap
  let gap, cut;
  if (h.circle) { const d = rd(cr, h.cx, h.cy); gap = d - h.r; cut = d < h.r; }
  else { const dx = Math.max(h.x - cr.right, cr.left - (h.x + h.w), 0), dy = Math.max(h.y - cr.bottom, cr.top - (h.y + h.h), 0); gap = Math.hypot(dx, dy); cut = cr.left < h.x + h.w && h.x < cr.right && cr.top < h.y + h.h && h.y < cr.bottom; }
  // the white line: one end on the strap's edge, the other on the hole's edge
  const ln = (document.getElementById("coachLead").getAttribute("d") || "").match(/-?[0-9.]+/g) || [], [x1, y1, x2, y2] = ln.map(Number);
  const onCard = Math.abs(rd(cr, x1, y1)) < 1.5 && (Math.abs(x1 - cr.left) < 1.5 || Math.abs(x1 - cr.right) < 1.5 || Math.abs(y1 - cr.top) < 1.5 || Math.abs(y1 - cr.bottom) < 1.5);
  const onHole = h.circle ? Math.abs(Math.hypot(x2 - h.cx, y2 - h.cy) - h.r) < 1.5 : (Math.abs(x2 - h.x) < 1.5 || Math.abs(x2 - h.x - h.w) < 1.5 || Math.abs(y2 - h.y) < 1.5 || Math.abs(y2 - h.y - h.h) < 1.5);
  const O = ORPHAN_FN;
  const tags = c.k === 0 ? [...document.querySelectorAll("#coachTags span")].filter(e => e.style.display !== "none").map(e => { const q = e.getBoundingClientRect(); return { s: e.textContent, x: q.left, y: q.top, w: q.width, h: q.height, z: +getComputedStyle(e).zIndex }; }) : null;
  const LN = LINES_FN, head = document.getElementById("coachHead"), sub = document.getElementById("coachSub");
  const over = [head, sub].some(e => e.getClientRects().length && e.scrollWidth > e.clientWidth + 1);   // no clause runs out of the strap
  let edges = null, litCtl = null;
  const notes = [...document.querySelectorAll("#playBars .bv small")].filter(e => e.getClientRects().length).map(e => e.textContent);
  const r0 = document.getElementById("top").getBoundingClientRect(), A = window.__acup;
  const lifted = c.k === 0 ? (c.lifted || []).map(id => { const p = A.current.players.get(id), q = A.toPx(p.x, p.y); return { id, x: q[0] + r0.left, y: q[1] + r0.top }; }) : null;
  if (c.k === 4) { const pv = document.getElementById("pvTool").getBoundingClientRect(); edges = +Math.max(Math.abs(h.x - pv.left), Math.abs(h.x + h.w - pv.right)).toFixed(2); }
  if (c.k === 5) litCtl = [...document.querySelectorAll("button, a[href], select, input")].filter(e => { if (!e.getClientRects().length || getComputedStyle(e).visibility === "hidden") return false; const q = e.getBoundingClientRect(), x = q.left + q.width / 2, y = q.top + q.height / 2; return !e.closest("#coach") && x > h.x && x < h.x + h.w && y > h.y && y < h.y + h.h; }).map(e => e.id);
  const strapBtns = [...document.querySelectorAll("#coachCard button")].filter(e => e.getClientRects().length).map(e => e.id);
  // every line of the strap ends at least 12 px inside the strap's right edge
  let textRight = 0; for (const el of [head, sub]) { const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT); let n; while ((n = w.nextNode())) for (let i = 0; i < n.length; i++) { if (!n.data[i].trim()) continue; const rg = document.createRange(); rg.setStart(n, i); rg.setEnd(n, i + 1); const q = rg.getClientRects()[0]; if (q) textRight = Math.max(textRight, q.right); } }
  const rightGap = +(cr.right - textRight).toFixed(1), skipText = document.getElementById("coachSkip").textContent;
  let num4 = null;   // step 4's sentence against the static plan's row: its bar number and its tick number, as the row shows them
  if (c.k === 3) { const bv = document.querySelector('#playBars .brow[data-w="tool"] .bv'), nb = bv && bv.querySelector(".nb"), vv = window.__acup.st.play.vals;
    num4 = { bar: bv ? bv.firstChild.textContent.trim() : null, tick: nb ? nb.textContent.trim() : null, sub: sub.textContent, worse: vv.staticReact > vv.stay + 0.0005, lines: LN(sub) ? LN(sub).length : 0 }; }
  const tagsClear = !tags || tags.every(q => q.x + q.w <= cr.left || q.x >= cr.right || q.y + q.h <= cr.top || q.y >= cr.bottom);   // the strap leaves his tags whole
  let ink = null;
  if (c.k === 3 && document.documentElement.lang.startsWith("zh")) {   // the bar note's digits against its characters, ink height in the fonts the page uses
    const sm = document.querySelector('#playBars .brow[data-w="mine"] .bv small'), nb = sm && sm.querySelector(".nb");
    if (sm && nb) { const cv = document.createElement("canvas").getContext("2d"), cs = getComputedStyle(sm), ns = getComputedStyle(nb), hgt = (font, t) => { cv.font = font; const q = cv.measureText(t); return q.actualBoundingBoxAscent + q.actualBoundingBoxDescent; };
      const words = sm.firstChild.textContent.trim(), num = nb.textContent.trim(); ink = { words, num, wordsPx: +hgt(`${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`, words).toFixed(2), numPx: +hgt(`${ns.fontWeight} ${ns.fontSize} ${ns.fontFamily}`, num.replace(/[%,.]/g, "")).toFixed(2), sizes: [cs.fontSize, ns.fontSize] }; }
  }
  return { k: c.k, head: document.getElementById("coachHead").textContent, center: !!atC && !!tgt && (atC === tgt || tgt.contains(atC)), gridBad: bad.slice(0, 6), gridN: bad.length, alpha,
    cardClear: !cut, gap: +gap.toFixed(1), cardIn: cr.left >= 0 && cr.top >= 0 && cr.right <= W && cr.bottom <= H, lead: ln.length === 4 && onCard && onHole, leadLen: ln.length === 4 ? +Math.hypot(x2 - x1, y2 - y1).toFixed(1) : null,
    orphHead: O(document.getElementById("coachHead")), orphSub: O(document.getElementById("coachSub")), linesHead: LN(head), linesSub: LN(sub), over, edges, litCtl, strapBtns, rightGap, skipText, num4, notes, lifted, reachSkipped: window.__acup.st.reachSkipped, hole: { circle: !!h.circle, cx: h.cx, cy: h.cy, r: h.r }, tags, tagsClear, ink, maskZ: +getComputedStyle(m).zIndex }; })()'''.replace('ORPHAN_FN', ORPHAN).replace('LINES_FN', LINES)


def step_ok(r):
    """every check of one step"""
    ok = r['center'] and r['gridN'] == 0 and r['alpha'] >= 0.6 and r['cardClear'] and r['cardIn'] and r['gap'] <= 24 and r['lead'] and orphan_ok(r['orphHead']) and orphan_ok(r['orphSub']) and not r['over']
    if r.get('zh'): ok = ok and zh_ok(r['linesHead']) and zh_ok(r['linesSub']) and not any('不动' in t for t in (r.get('notes') or []) + [t['s'] for t in (r.get('tags') or [])])
    if r['k'] == 4: ok = ok and r['edges'] is not None and r['edges'] <= 1
    ok = ok and r['rightGap'] >= 12
    if r['k'] == 3 and r['num4']:
        n = r['num4']; ok = ok and (n['bar'] in n['sub'] and n['tick'] in n['sub'] if n['worse'] else n['bar'] not in n['sub']) and (not r.get('phone') or n['lines'] <= 3)
    if r['k'] == 5: ok = ok and '看完' not in r['head'] and r['skipText'] in ('留在这里', 'Quedarme aquí', 'Stay here')
    if r['k'] == 6: ok = ok and r['skipText'] in ('知道了', 'Entendido', 'Got it')
    if r['k'] == 0 and r.get('phone'): ok = ok and r.get('rippleMax') is not None and r['rippleMax'] <= r['ghostR'] + 10.05
    if r['k'] == 5: ok = ok and r['litCtl'] == ['playNext'] and r['strapBtns'] == ['coachSkip']
    if r['k'] == 0: ok = ok and r.get('reachSkipped') is True and r.get('rings') == 1 and all(b['bright'] for b in r.get('liftedPx') or [])
    if r['k'] == 0: ok = ok and bool(r['tags']) and r['tagsClear'] and all(t['z'] > r['maskZ'] and t.get('bright', 0) >= 200 for t in r['tags'])
    if r['ink']: ok = ok and abs(r['ink']['wordsPx'] - r['ink']['numPx']) <= 1
    return ok

def walk(browser, base, lang, phone=False, shot=None):
    kw = dict(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True) if phone else dict(viewport=dict(width=1440, height=900))
    cx = browser.new_context(**kw); pg = cx.new_page(); cdp = cx.new_cdp_session(pg) if phone else None
    ev = pg.evaluate

    def press(x, y):
        if phone:
            cdp.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=x, y=y)])); pg.wait_for_timeout(60)
            cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
        else:
            pg.mouse.click(x, y)

    def press_el(sel):
        r = ev(f'(() => {{ const q = document.querySelector({sel!r}).getBoundingClientRect(); return [q.left + q.width / 2, q.top + q.height / 2]; }})()')
        press(*r)

    def wait_step(k, ms=150000):
        pg.wait_for_function(f'window.__acup && window.__acup.coach && window.__acup.coach.on && window.__acup.coach.k === {k}', timeout=ms); pg.wait_for_timeout(700)
        r = ev(CHK); r['zh'] = lang == 'zh'; r['phone'] = phone
        if k == 0 and phone:   # the press ripple, sampled over one turn of the demonstration, stays within 10 px of his badge
            rs = []
            for _ in range(24):
                rs.append(ev('[+document.getElementById("penRip1").getAttribute("r"), +document.getElementById("penRip2").getAttribute("r"), +document.getElementById("penGhost").getAttribute("r")]')); pg.wait_for_timeout(90)
            r['rippleMax'] = max(max(a[0], a[1]) for a in rs); r['ghostR'] = max(a[2] for a in rs)
        for t in r['tags'] or []:   # a white glyph on the dimmed layer would read about 80; above it, near 255
            im = Image.open(io.BytesIO(pg.screenshot(clip=dict(x=t['x'], y=t['y'], width=max(1, t['w']), height=max(1, t['h']))))).convert('L')
            px = sorted(im.getdata()); t['bright'] = px[int(len(px) * 0.99) - 1] if px else 0
        if k == 0 and r['hole']['circle']:
            ev('document.getElementById("coachPen").style.visibility = "hidden"')   # the demonstration's ripples and ghost are not rings of the hole
            im = Image.open(io.BytesIO(pg.screenshot())).convert('RGB'); ev('document.getElementById("coachPen").style.visibility = ""'); sc = im.width / pg.viewport_size['width']; H = r['hole']
            lum = lambda x, y: sum(im.getpixel((min(im.width - 1, max(0, int(x * sc))), min(im.height - 1, max(0, int(y * sc)))))) / 3
            counts = []
            near = lambda x, y: any(tg['x'] - 3 < x < tg['x'] + tg['w'] + 3 and tg['y'] - 3 < y < tg['y'] + tg['h'] + 3 for tg in r['tags'] or []) or any(math.hypot(x - b['x'], y - b['y']) < 15 for b in r['lifted'] or [])
            for a in range(0, 360, 5):   # white runs along each ray from 24 px inside the edge to 8 px outside, rays through his tags or a lifted badge left out
                ux, uy = math.cos(math.radians(a)), math.sin(math.radians(a)); runs, on = 0, False
                if any(near(H['cx'] + ux * t, H['cy'] + uy * t) for t in range(int(H['r']) - 24, int(H['r']) + 9)): continue
                for t in range(int(H['r']) - 24, int(H['r']) + 9):
                    w = lum(H['cx'] + ux * t, H['cy'] + uy * t) >= 170
                    if w and not on: runs += 1
                    on = w
                counts.append(runs)
            r['rings'] = sorted(counts)[len(counts) // 2] if len(counts) >= 20 else None   # the median ray: pitch lines cross some rays, not most
            r['liftedPx'] = []
            for b in r['lifted'] or []:   # 3 px beyond the edge along the badge's own radial line, the badge's colours at full strength
                d = math.hypot(b['x'] - H['cx'], b['y'] - H['cy']) or 1; px, py = H['cx'] + (b['x'] - H['cx']) / d * (H['r'] + 3), H['cy'] + (b['y'] - H['cy']) / d * (H['r'] + 3)
                m = max(max(im.getpixel((int((px + dx) * sc), int((py + dy) * sc)))) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                r['liftedPx'].append({'id': b['id'], 'max': m, 'bright': m >= 110})
        if shot: shot(pg, k)
        return r

    out = []
    pg.goto(base + f'?lang={lang}'); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.single', timeout=90000)
    out.append(wait_step(0, 40000))
    # 1 drag him through the hole
    x, y = ev('(() => { const a = window.__acup, p = a.current.players.get(a.st.single.id), q = a.toPx(p.x, p.y), r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; })()')
    if phone:
        cdp.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=x, y=y)]))
        for i in range(1, 13): cdp.send('Input.dispatchTouchEvent', dict(type='touchMove', touchPoints=[dict(x=x + 2.5 * i, y=y - 2 * i)])); pg.wait_for_timeout(16)
        cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
    else:
        pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 30, y - 24, steps=12); pg.mouse.up()
    out.append(wait_step(1)); press_el('#coachGot')          # 2 his number
    out.append(wait_step(2)); press_el('#playRetry')         # 3 Continue
    out.append(wait_step(3)); press_el('#coachGot')          # 4 the four bars
    out.append(wait_step(4)); press_el('#pvTool')            # 5 the static plan's view
    pg.wait_for_timeout(1500)                                  # the guide steps aside for four seconds, nothing dimmed
    paused = ev('!window.__acup.coach.on && window.__acup.coach.wait && document.getElementById("coach").hidden && window.__acup.st.play.show === "S"')
    out.append(wait_step(5)); out[-1]['paused'] = paused
    press_el('#playNext' if phone else '#coachSkip')           # 6 Next (on a phone) or Stay here (on a desktop): either ends the guide and is remembered
    pg.wait_for_timeout(800)
    done = paused and ev('!window.__acup.coach.on && !window.__acup.coach.wait && localStorage.getItem("acup_coach") === "1" && document.getElementById("coach").hidden && window.__acup.st.play.phase === ' + ('"task"' if phone else '"done"'))
    cx.close()
    return out, done


def extras(browser, base, lang='en', phone=False):
    """The other ways through the guide, with real input: "Leave him where he is", dimmed under the layer, still answers the first step; Esc (on a phone Skip) closes it
    and the browser remembers; the ? button opens it again at the step that fits the screen (the replay's hold at step 2, the end frame at step 4,
    the task at step 1); a seen guide does not open by itself again."""
    kw = dict(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True) if phone else dict(viewport=dict(width=1440, height=900))
    cx = browser.new_context(**kw); pg = cx.new_page(); cdp = cx.new_cdp_session(pg) if phone else None
    ev = pg.evaluate

    def press_el(sel):
        x, y = ev(f'(() => {{ const q = document.querySelector({sel!r}).getBoundingClientRect(); return [q.left + q.width / 2, q.top + q.height / 2]; }})()')
        if phone:
            cdp.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=x, y=y)])); pg.wait_for_timeout(60)
            cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
        else:
            pg.mouse.click(x, y)

    def on_at(k, ms=150000):
        try:
            pg.wait_for_function(f'window.__acup.coach.on && window.__acup.coach.k === {k}', timeout=ms); pg.wait_for_timeout(500); return True
        except Exception:
            return False
    closed = 'document.getElementById("coach").hidden && !window.__acup.coach.on && localStorage.getItem("acup_coach") === "1"'
    out = {}
    pg.goto(base + f'?lang={lang}'); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.single', timeout=90000)
    out['first step'] = on_at(0, 40000)
    out['Leave him where he is lies under the dimmed layer'] = ev('(() => { const q = document.getElementById("playStayBtn").getBoundingClientRect(); return document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2) === document.getElementById("coachMask"); })()')
    press_el('#playStayBtn'); out['a click on it still answers the first step, step 2 at the hold'] = on_at(1)
    if phone: press_el('#coachSkip')
    else: pg.keyboard.press('Escape')
    pg.wait_for_timeout(300); out[('Skip' if phone else 'Esc') + ' closes it and it is remembered'] = ev(closed)
    press_el('#helpBtn'); out['? at the hold opens step 2'] = on_at(1, 5000)
    press_el('#coachSkip'); pg.wait_for_timeout(300); out['Skip closes it'] = ev(closed)
    press_el('#playRetry'); pg.wait_for_function('window.__acup.st.play.phase === "done"', timeout=150000); pg.wait_for_timeout(2000)
    out['a closed guide stays closed at the end frame'] = ev('!window.__acup.coach.on')
    press_el('#helpBtn'); out['? at the end frame opens step 4'] = on_at(3, 5000)
    press_el('#coachGot'); on_at(4, 5000); press_el('#pvTool'); pg.wait_for_timeout(1000)   # the view picked: four seconds with the picture whole
    out['after the view, the guide steps aside, nothing dimmed'] = ev('!window.__acup.coach.on && window.__acup.coach.wait && document.getElementById("coach").hidden')
    press_el('#playNext'); pg.wait_for_timeout(5000)
    out['Next pressed in those seconds ends it, and step 6 does not come back'] = ev('!window.__acup.coach.on && !window.__acup.coach.wait && localStorage.getItem("acup_coach") === "1" && window.__acup.st.play.phase === "task"')
    pg.goto(base + f'?lang={lang}'); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "task" && !window.__acup.st.play.intro && !window.__acup.st.play.introWanted && window.__acup.st.mode === "2d"', timeout=90000); pg.wait_for_timeout(2500)
    out['seen: no guide on the next visit'] = ev('!window.__acup.coach.on')
    press_el('#helpBtn'); out['? at the task opens step 1'] = on_at(0, 5000)
    cx.close()
    return out


def more_walk(browser, base, lang='en', phone=False, shot=None):
    """The result card's own step, apart from the six: the first time the card opens, All data and controls is lit alone (the checks of every
    step hold); a real press on it ends the step and opens the full page; reloaded, the card opens without it; the ? button on the card shows
    it again. The six steps are marked seen, so the walk goes straight to the second moment's end frame and on to the card."""
    kw = dict(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True) if phone else dict(viewport=dict(width=1440, height=900))
    cx = browser.new_context(**kw); pg = cx.new_page(); cdp = cx.new_cdp_session(pg) if phone else None
    pg.add_init_script("try { localStorage.setItem('acup_coach', '1'); } catch (e) {}")
    ev = pg.evaluate

    def press_el(sel):
        x, y = ev(f'(() => {{ const q = document.querySelector({sel!r}).getBoundingClientRect(); return [q.left + q.width / 2, q.top + q.height / 2]; }})()')
        if phone:
            cdp.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=x, y=y)])); pg.wait_for_timeout(60)
            cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
        else:
            pg.mouse.click(x, y)

    def to_card():
        pg.goto(base + f"?lang={lang}&round=1&m=2&step=done&drop=stay")
        pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=90000); pg.wait_for_timeout(1200)
        press_el('#playNext'); pg.wait_for_function('window.__acup.st.play.phase === "final"', timeout=30000)

    def on6(ms):
        try:
            pg.wait_for_function('window.__acup.coach.on && window.__acup.coach.k === 6', timeout=ms); pg.wait_for_timeout(700); return True
        except Exception:
            return False
    out = {}
    to_card()
    came = on6(8000); r = ev(CHK) if came else None
    if r: r['zh'] = lang == 'zh'; r['phone'] = phone
    if shot and came: shot(pg, 6)
    out['the first card brings the step by itself, All data and controls alone lit, every check of a step'] = came and step_ok(r)
    press_el('#moreBtn'); pg.wait_for_timeout(1500)
    out['a real press ends the step and opens the full page'] = ev('!window.__acup.coach.on && localStorage.getItem("acup_coach_more") === "1" && !window.__acup.st.play && !window.__acup.st.simple')
    to_card(); pg.wait_for_timeout(3500)
    out['reloaded, the card opens without it'] = ev('!window.__acup.coach.on')
    press_el('#helpBtn'); out['? on the card shows it again'] = on6(5000)
    cx.close()
    return out, r


# the 3D names' stems and slanted leaders against every other number tag, name and label they could pass behind
LEADS = '''(() => { const a = window.__acup, v = a.view3d; if (!v || a.st.mode !== "3d") return null; const s = v.nameState(), bad = [];
  const rects = s.labels.filter(l => l.visible && l.rect).map(l => [l.id != null ? "name " + l.id : "label " + l.text, l.id, l.rect]).concat(s.tags.map(t => ["tag " + t.id, t.id, t.rect]));
  for (const sm of s.stems) { const [p, q] = sm.seg, n = Math.max(2, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / 2));
    for (const [what, id, r] of rects) { if (id === sm.id) continue; for (let i = 0; i <= n; i++) { const x = p[0] + (q[0] - p[0]) * i / n, y = p[1] + (q[1] - p[1]) * i / n; if (x > r[0] && x < r[2] && y > r[1] && y < r[3]) { bad.push(["stem " + sm.id, what]); break; } } } }
  return { stems: s.stems.length, names: s.labels.filter(l => l.id != null && l.visible).length, bad }; })()'''


def lead_walk(browser, base, lang):
    """The 3D names of both moments, at the visitor's own beat (his spot, left in place, the attack reacting) and at the end frame, on a
    desktop: no stem or slanted leader passes behind another man's number tag, a name or a label. Returns {moment beat: result}"""
    cx = browser.new_context(viewport=dict(width=1440, height=900)); pg = cx.new_page()
    pg.add_init_script("try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}")
    out = {}
    for m in (1, 2):
        for beat in ('mine', 'done'):
            pg.goto(base + f"?lang={lang}&round=1&m={m}&step={beat}&drop=stay")
            want = 'window.__acup.st.play.phase === "mine" && window.__acup.st.play.vals.mine != null' if beat == 'mine' else 'window.__acup.st.play.phase === "done"'
            pg.wait_for_function(f'window.__acup && window.__acup.ready && window.__acup.st.play && {want}', timeout=120000)
            for _ in range(40):
                if pg.evaluate('(() => { const a = window.__acup; return a.st.anim == null && !a.st.pending; })()'): break
                pg.wait_for_timeout(300)
            if pg.evaluate('window.__acup.st.mode') != '3d': pg.evaluate('window.__acup.setMode("3d")')   # the end frame of a spot left in place opens on the board
            pg.wait_for_timeout(2200)
            out[f'm{m} {beat}'] = pg.evaluate(LEADS)
    cx.close()
    return out
