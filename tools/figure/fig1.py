"""
fig1.py, figure 1 drawn from the data, the static plan leaves the attack's main threat free and a step to the near post gives him the pass
============================
Our 3-minute video walks through this pass; this is the same pass drawn on the pitch from its geometry, with every spot and the nine
values, in docs/figures/ and as Figure 1 of the technical report.
The pass of match 1996435, event 8_828 (cases.FEATURED[0]; Sydney FC v Adelaide United, D. Pierias near the goal line passes to
L. Jovanovic, the pass's target and the attack's main threat), the part of the penalty area near the goal. Six defenders move. Grey
dots are where they stood, orange dots the static plan's spots and magenta diamonds the robust plan's (half realistic reactions, half
worst cases; lam 0.5), each joined to where he stood by a thin line. The two plans differ mainly for J. Courtney-Perkins and A. Caceres,
drawn solid and named; the other four are drawn faint. Open circles are attackers. Jovanovic's worst-case reaction to the static plan
(within 0.875 m) is the thick circle. A small grey dot is where he was one second before the release, a grey dashed line
his run then, the small cross where that run was heading (the centre of his reachable disc) and the faint dashed circle 0.875 m
around it. A reaction either stays where he stood at the release or goes inside that circle, so the thick circle is inside it and his
reaction to the robust plan is the open circle where he stood. The defending goalkeeper is marked GK. The orange dotted line is the
pass from the ball to him under the static plan, the magenta one under the robust plan. Under the pitch, per set-up, the chance of a
shot with the attackers still, after a realistic reaction (each receiver moves as a real receiver did, the test draws) and after a
worst case within 0.9 m of his run, in the README's words. The legend's run row repeats the small grey dot and dashes of the pitch.
The geometry comes from acup.featured_geometry, and the nine values in it are checked against the per-pass table bit for bit.

Input   results/evidence/figure1.json (acup.featured_geometry, the pass's geometry: the 22 players, the six defenders' three spots, the
        receivers after the reaction within 0.875 m to each set-up and their contributions, the receivers' reachable discs, the
        goalkeeper, the nine values)
        results/evidence/per_pass.csv.gz (acup.verify table, the same nine values, a check)
Output  docs/figures/fig1_pitch.png

Usage
  python tools/figure/fig1.py
  python tools/figure/fig1.py --results <folder>     (scripts/reproduce.sh passes its RESULTS folder)
  python tools/figure/fig1.py --geometry <figure1.json>
"""
import argparse
import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path

from mplsoccer import VerticalPitch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"   # the results folder; --results (or RESULTS, as scripts/reproduce.sh sets it) points elsewhere
OUT = REPO / "docs" / "figures" / "fig1_pitch.png"
GREY = sp.GREY
MATCH, EVENT = 1996435, "8_828"
KEY = {51000: "J. Courtney-Perkins", 51045: "A. C\u00e1ceres"}   # the two defenders whose spots differ most between the plans
X_MIN, X_MAX, Y_LO, Y_HI = 35.5, 53.5, -24.5, 7.5          # view (m), x towards the goal, the goal line at 52.5
R_MARK = 0.45                                               # radius of a player marker (m); lines stop at its edge

SEM = {
    "static": "#c24e00",            # the page's orange for the tool's spot on white, as figure 2
    "stood": GREY["mid"],
    "robust": "#ff1f8f",
    "attack": GREY["ink"],
    "line": GREY["mid"],
}
DOT_PASS = (0, (0.6, 1.6))


def trim(p, q, r0=R_MARK, r1=R_MARK):
    """The segment p to q shortened by r0 at p and r1 at q, so a line stops at the markers' edges."""
    d = math.dist(p, q)
    if d <= r0 + r1:
        return p, q
    ux, uy = (q[0] - p[0]) / d, (q[1] - p[1]) / d
    return (p[0] + ux * r0, p[1] + uy * r0), (q[0] - ux * r1, q[1] - uy * r1)


def table_row():
    f = RES / "evidence/per_pass.csv.gz"
    if not f.exists():
        raise SystemExit(f"{f} is missing; python -m acup.verify table --results {RES} writes it")
    with gzip.open(f, "rt") as f:
        for r in csv.DictReader(f):
            if r["match"] == str(MATCH) and r["event_id"] == EVENT:
                return r
    raise SystemExit(f"{MATCH} {EVENT} is not in the per-pass table")


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS", str(RES)), help="the results folder (default results/, or RESULTS)")
    ap.add_argument("--geometry", default=None, help="the pass's geometry (default <results>/evidence/figure1.json)")
    a = ap.parse_args()
    RES = Path(a.results)
    gf = Path(a.geometry) if a.geometry else RES / "evidence/figure1.json"
    if not gf.exists():
        print(f"{gf} is missing ({MATCH} {EVENT} is not in a run over some of the matches, or acup.featured_geometry has not run), figure 1 not drawn", flush=True)
        return
    G = json.load(open(gf))
    assert G["match"] == MATCH and G["event_id"] == EVENT and G["sgn"] == 1.0
    V = G["values"]
    T = table_row()
    for k, c in (("staying_put", "stay"), ("static", "S"), ("robust", "B")):     # the nine values of the geometry equal the per-pass table to the last bit
        assert V[k]["frozen"] == float(T[f"{c}_r0"]) and V[k]["r0_875"] == float(T[f"{c}_r0.875"]) and V[k]["real_movement"] == float(T[f"test_{c}"]), k
    tgt = G["target"]["id"]
    assert G["main_threat"]["id"] == G["gainer"]["id"] == tgt

    pos = {p["id"]: (p["x"], p["y"]) for p in G["players"]}
    name = {p["id"]: p["name"] for p in G["players"]}
    att = {p["id"]: p["attacking"] for p in G["players"]}
    gk = {p["id"]: p["goalkeeper"] for p in G["players"]}
    inview = lambda q: X_MIN + 0.5 < q[0] < 52.5 and Y_LO + 0.5 < q[1] < Y_HI - 0.5  # noqa: E731
    rep = {k: next(r for r in G["after_reply_0_875"][k]["receivers"] if r["id"] == tgt) for k in ("staying_put", "static", "robust")}
    j0 = tuple(rep["static"]["at_release"])
    jS = tuple(rep["static"]["after_reply"])
    jB = tuple(rep["robust"]["after_reply"])
    assert math.dist(jB, j0) < 1e-6, "his reaction to the robust plan is not to stay where he is; the figure needs redrawing"
    ball = tuple(G["ball"])
    moved = {m["id"]: m for m in G["moved"]}

    sp.use()
    W_MM = 116.0
    mm_per_m = W_MM / (Y_HI - Y_LO)
    H_MM = (X_MAX - X_MIN) * mm_per_m
    fig = sp.figure(round(H_MM + 35.7, 1), 120)   # 4.7 mm taller than the five-row legend needed, for the sixth row
    ax = sp.ax_mm(fig, 2, 2, W_MM, H_MM)
    # vertical pitch, the positive y side on the left of the picture; pad_left pads that side
    pitch = VerticalPitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68, half=True,
                          line_color=GREY["ink"], linewidth=0.7, goal_type="box", spot_scale=0,
                          pad_top=X_MAX - 52.5, pad_bottom=-X_MIN, pad_left=-(34 - Y_HI), pad_right=-(34 + Y_LO))
    pitch.draw(ax=ax)
    lab = dict(fontsize=6, color=GREY["ink"], gid="direct_label")
    note = dict(fontsize=5.5, color=GREY["dark"], gid="direct_label")

    # a 5 m scale bar, across, in the empty left half of the penalty area, clear of the players
    sx, sy = 40.5, Y_HI - 1.5
    pitch.lines(sx, sy, sx, sy - 5.0, ax=ax, color=GREY["ink"], lw=0.9, zorder=3)
    pitch.text(sx + 0.9, sy - 2.5, "5 m", ax=ax, ha="center", va="center", **note)

    # the two pass lines, from the ball to Jovanovic's spot after his reaction to each plan
    for q, key in ((jS, "static"), (jB, "robust")):
        a, b = trim(ball, q, 0.35, R_MARK + 0.15)
        pitch.lines(a[0], a[1], b[0], b[1], ax=ax, color=SEM[key], lw=0.9, ls=DOT_PASS, zorder=3.5)

    # defenders: those not moved as grey dots where they stood; the six moved ones at their three spots
    for pid, q in pos.items():
        if not att[pid] and inview(q):
            pitch.scatter(q[0], q[1], ax=ax, s=14, color=SEM["stood"], edgecolor="white", linewidth=0.4, zorder=6)
    for pid, m in moved.items():
        a, s_, r_ = tuple(m["staying_put"]), tuple(m["static"]), tuple(m["robust"])
        assert inview(a) and inview(s_) and inview(r_), name[pid]
        strong = pid in KEY
        alpha = 1.0 if strong else 0.45
        for q, key in ((s_, "static"), (r_, "robust")):
            p0, p1 = trim(a, q, 0.25, 0.4)
            pitch.lines(p0[0], p0[1], p1[0], p1[1], ax=ax, color=SEM[key], lw=0.9 if strong else 0.6, alpha=alpha, zorder=4)
        pitch.scatter(s_[0], s_[1], ax=ax, s=40 if strong else 22, color=SEM["static"], alpha=alpha, linewidth=0, zorder=5)
        pitch.scatter(r_[0], r_[1], ax=ax, s=26 if strong else 14, marker="D", color=SEM["robust"], alpha=alpha, linewidth=0, zorder=8)

    # the two key defenders' names and the labels of their two spots
    cp, ca = moved[51000], moved[51045]
    pitch.text(cp["staying_put"][0] - 1.0, cp["staying_put"][1] - 1.75, KEY[51000].replace("-", "-\n", 1), ax=ax, ha="center", va="center",
               linespacing=1.0, **lab)   # the name below right of his grey dot, away from the ball, the passer and the two lines in the corner
    pitch.text(cp["static"][0] - 0.95, cp["static"][1] + 0.2, "static plan", ax=ax, ha="center", va="center", **note)
    pitch.text(cp["robust"][0] + 0.9, cp["robust"][1] + 1.6, "robust plan", ax=ax, ha="center", va="center", **note)
    pitch.text(ca["staying_put"][0] - 1.0, ca["staying_put"][1] + 0.3, KEY[51045], ax=ax, ha="center", va="center", **lab)

    # attackers as open circles; Jovanovic's reaction to the static plan as the thick circle
    for pid, q in pos.items():
        if att[pid] and not gk[pid] and inview(q):
            pitch.scatter(q[0], q[1], ax=ax, s=42, facecolor="white", edgecolor=SEM["attack"], linewidth=0.8, zorder=6)
    pitch.text(pos[G["passer"]["id"]][0] + 0.1, pos[G["passer"]["id"]][1] - 4.4, G["passer"]["name"], ax=ax, ha="center", va="center", **lab)   # outside the penalty area line, off the line
    pp = pos[G["passer"]["id"]]
    pitch.text(pp[0] - 0.85, pp[1] - 4.4, "passer", ax=ax, ha="center", va="center", **note)   # under his name, what he is
    pitch.lines(pp[0] + 0.1, pp[1] - 0.6, pp[0] + 0.1, pp[1] - 3.0, ax=ax, color=GREY["mid"], lw=0.5, zorder=3)   # a thin grey leader from the name back to his open circle
    gx = 52.5 + (X_MAX - 52.5) / 2
    pitch.text(gx, 0.0, "goal", ax=ax, ha="center", va="center", **note)   # which way the attack goes
    pitch.text(j0[0] - 1.05, j0[1] + 0.1, f"{G['target']['name']}, main threat", ax=ax, ha="center", va="center", **lab)
    clough = next(pid for pid in pos if name[pid] == "Z. Clough")
    pitch.text(pos[clough][0] - 1.15, pos[clough][1] - 1.1, name[clough], ax=ax, ha="center", va="center", **lab)
    # his run: his spot one second before the release (small grey dot), one second at that velocity to the centre c (small cross), and
    # the faint dashed circle 0.875 m around it. A reaction goes inside the circle or stays where he stood at the release, so the thick
    # circle (his reaction to the static plan) is inside and the open circle (where he stood, his reaction to the robust plan) outside
    disc = next(d for d in G["reachable_discs"] if d["id"] == tgt)
    cc, p1 = tuple(disc["centre"]), tuple(disc["one_second_before"])
    assert abs(disc["radii_m"][0] - 0.875) < 1e-9 and math.dist(jS, cc) <= 0.875 + 1e-6
    pitch.scatter(p1[0], p1[1], ax=ax, s=8, color=SEM["line"], linewidth=0, zorder=6)
    a, b = trim(p1, cc, 0.2, 0.25)
    pitch.lines(a[0], a[1], b[0], b[1], ax=ax, color=SEM["line"], lw=0.7, ls=(0, (2.5, 1.5)), zorder=5)
    pitch.scatter(cc[0], cc[1], ax=ax, s=16, marker="x", color=SEM["line"], linewidth=0.8, zorder=7)
    ts = [k / 72 * 2 * math.pi for k in range(73)]
    pitch.plot([cc[0] + 0.875 * math.cos(t) for t in ts], [cc[1] + 0.875 * math.sin(t) for t in ts], ax=ax, color=SEM["line"],
               lw=0.6, ls=(0, (1.5, 1.2)), zorder=5)
    pitch.scatter(jS[0], jS[1], ax=ax, s=42, facecolor="white", edgecolor=SEM["attack"], linewidth=1.6, zorder=8)
    gkp = tuple(G["goalkeeper"]["xy"])
    pitch.text(gkp[0] + 0.1, gkp[1] + 1.0, "GK", ax=ax, ha="center", va="center", **note)
    pitch.scatter(ball[0], ball[1], ax=ax, s=12, facecolor="white", edgecolor=SEM["attack"], linewidth=0.8, zorder=9)

    # the table under the pitch
    cv = sp.canvas_ax(fig)
    rows = [("Staying put", V["staying_put"], dict(s=14, color=SEM["stood"])),
            ("Static plan", V["static"], dict(s=40, color=SEM["static"])),
            ("Robust plan", V["robust"], dict(s=26, marker="D", color=SEM["robust"]))]
    y0, dy = H_MM + 13.0, 5.0
    xm, xn, x1, x2, x3 = 4.5, 7.5, 36.0, 55.0, 72.0
    grey = GREY["mid"]
    hd = dict(fontsize=5.5, ha="right", va="bottom", gid="title", linespacing=1.1)
    cv.text(xn, y0 - 3.4, "Chance of\na shot", color=GREY["ink"], fontsize=5.5, ha="left", va="bottom", gid="title", linespacing=1.1)
    cv.text(x1, y0 - 3.4, "attackers\nstill", color=grey, **hd)
    cv.text(x2, y0 - 3.4, "realistic\nreaction", color=GREY["ink"], **hd)
    cv.text(x3, y0 - 3.4, "worst case,\n0.9 m", color=GREY["ink"], **hd)
    for i, (rname, v, kw) in enumerate(rows):
        y = y0 + i * dy
        cv.scatter(xm, y, **kw)
        cv.text(xn, y, rname, fontsize=7, color=GREY["ink"], ha="left", va="center", gid="direct_label")
        cv.text(x1, y, f"{v['frozen'] * 100:.1f}%", fontsize=6, color=grey, ha="right", va="center", gid="stat")
        cv.text(x2, y, f"{v['real_movement'] * 100:.1f}%", fontsize=7, color=GREY["ink"], ha="right", va="center", gid="stat")
        cv.text(x3, y, f"{v['r0_875'] * 100:.1f}%", fontsize=7, color=GREY["ink"], ha="right", va="center", gid="stat")
    xl, xt = 82.0, 85.5
    open_kw = dict(s=42, facecolor="white", edgecolor=SEM["attack"])
    legend = [("attacker", "pt", dict(linewidth=0.8, **open_kw)),
              ("Jovanovic, reacting\nto the static plan", "pt", dict(linewidth=1.6, **open_kw)),
              ("where he was heading,\nand 0.9 m around it", "run", None),
              ("pass to him under\neach plan", "ln", None),
              ("ball", "pt", dict(s=12, facecolor="white", edgecolor=SEM["attack"], linewidth=0.8)),
              ("paler, the other\nmoved defenders", "pale", None)]
    for j, (lname, kind, kw) in enumerate(legend):
        y = y0 - 4.8 + j * 4.7           # six legend rows, the last one inside the canvas
        if kind == "pt":
            cv.scatter(xl, y, **kw)
        elif kind == "pale":   # a faint orange dot and a faint magenta diamond, as the four defenders the plans barely separate are drawn
            cv.scatter(xl - 1.3, y, s=22, color=SEM["static"], alpha=0.45, linewidth=0)
            cv.scatter(xl + 1.3, y, s=14, marker="D", color=SEM["robust"], alpha=0.45, linewidth=0)
        elif kind == "run":
            cv.scatter(xl, y, s=16, marker="x", color=SEM["line"], linewidth=0.8)
            cv.scatter(xl - 4.6, y, s=8, color=SEM["line"], linewidth=0)          # his spot one second before the release and his run, the small grey dot and grey dashes of the pitch
            cv.plot([xl - 4.2, xl - 2.3], [y, y], color=SEM["line"], lw=0.7, ls=(0, (2.5, 1.5)))
            cv.plot([xl + 2.0 * math.cos(k / 36 * math.pi) for k in range(73)], [y + 2.0 * math.sin(k / 36 * math.pi) for k in range(73)],
                    color=SEM["line"], lw=0.6, ls=(0, (1.5, 1.2)))
        else:
            cv.plot([xl - 1.6, xl + 1.6], [y - 0.6, y - 0.6], color=SEM["static"], lw=0.9, ls=DOT_PASS)
            cv.plot([xl - 1.6, xl + 1.6], [y + 0.6, y + 0.6], color=SEM["robust"], lw=0.9, ls=DOT_PASS)
        cv.text(xt, y, lname, fontsize=6, color=GREY["ink"], ha="left", va="center", gid="direct_label", linespacing=1.0)

    sp.save(fig, OUT)
    print("saved", OUT)
    for rname, v, _ in rows:
        print(f"  {rname:12s} frozen {v['frozen']*100:.2f}  real movement {v['real_movement']*100:.2f}  0.875 m {v['r0_875']*100:.2f}  3.5 m {v['r3_5']*100:.2f}")
    print("  Jovanovic release", j0, "after static", jS, "step", round(math.dist(j0, jS), 2), "m")
    print("  nearest to the pass line", {k: (v["nearest_defender"], round(v["gap_m"], 2)) for k, v in G["nearest_to_pass_line"].items()})
    print("  Courtney-Perkins static vs robust", round(cp["static_vs_robust_m"], 2), "m, Caceres", round(ca["static_vs_robust_m"], 2), "m")


if __name__ == "__main__":
    main()
