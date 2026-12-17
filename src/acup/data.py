"""
data.py, read SkillCorner open data and extract the full-pitch state at the moment of each pass
============================
A pass is a row of the dynamic events with event_type player_possession and end_type pass. The
release frame is frame_end. The outcome is pass_outcome (successful is 1, unsuccessful is 0,
offside is dropped and counted). The target is player_targeted_id.
The positions of the 22 players in that frame come from tracking_extrapolated.jsonl. Velocity uses
only the 4 frames before release plus the release frame (0.5 s, least-squares slope over 5 points),
and speeds above 12 m/s are set to 0. The position and velocity of each player 1 s before release
(10 frames earlier) are also stored, as the starting point of the reachable area.
Coordinates follow the SkillCorner convention. Units are metres, the origin is the pitch centre,
tracking uses a fixed pitch frame and is not normalised for direction. sgn comes from attacking_side
of the event, 1 for left_to_right (attack towards +x), otherwise -1. The sources of these conventions
are the opendata repository README and the dynamic events specification.

extract_prev also extracts the state 0.5, 1, 1.5 and 2 s before release (passes in the attacking
third), for changing T in the reachable area and for the placebo test. The 1 s set should equal
players_prev, as a self-check.

Input  <data dir>/matches.json and, under matches/<id>/, match.json, dynamic_events.csv, tracking_extrapolated.jsonl
Output  passes.jsonl, one pass per line; prev_states.jsonl, one line per pass with the state at several moments before release

Usage
  python scripts/download_data.py          (fills data/ in the repo root; set ACUP_DATA to use another data directory)
  PYTHONPATH=src python -m acup.data results/passes.jsonl
  PYTHONPATH=src python -m acup.data quick/passes.jsonl --matches 1996435   (one match, scripts/quickstart.sh)
  PYTHONPATH=src python -m acup.data prev results/passes.jsonl results/prev_states.jsonl
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10
BACK = 4                      # 4 frames before release plus the release frame, 5 points
PREV = 10                     # position and velocity 1 s before release
FLIGHT = 15                   # maximum ball height within 1.5 s after release, used only as a lofted-pass label, not in the model


def data_root() -> Path:
    return Path(os.environ.get("ACUP_DATA", Path(__file__).resolve().parents[2] / "data")).expanduser()


def match_ids(root=None):
    root = Path(root or data_root())
    return [m["id"] for m in json.loads((root / "matches.json").read_text())]


def load_match(match_id: int, root=None) -> dict:
    root = Path(root or data_root())
    return json.loads((root / "matches" / str(match_id) / f"{match_id}_match.json").read_text())


def causal_velocity(xs, ys, ts):
    """Least-squares slope using only the available points (at least 2), in metres per second."""
    if len(xs) < 2:
        return 0.0, 0.0
    t = np.asarray(ts); t = t - t.mean()
    den = (t * t).sum()
    return float((t * (np.asarray(xs) - np.mean(xs))).sum() / den), float((t * (np.asarray(ys) - np.mean(ys))).sum() / den)


def load_frames(path, wanted):
    """Parse only the frames that are needed. Each line starts with {"frame": N, so the frame number is cut out first to decide whether to parse the line."""
    out = {}
    with open(path, "rb") as f:
        for line in f:
            i = line.find(b",")
            fr = int(line[10:i])
            if fr in wanted:
                out[fr] = json.loads(line)
    return out


def _velocity_or_zero(h):
    vx, vy = causal_velocity([a[1] for a in h], [a[2] for a in h], [a[0] for a in h])
    if np.hypot(vx, vy) > 12:
        vx = vy = 0.0
    return vx, vy


def extract_match(mid, root=None):
    """All pass records of one match, plus counts (passes, skipped, offside dropped, roster fills)."""
    root = Path(root or data_root())
    d = root / "matches" / str(mid)
    match = json.loads((d / f"{mid}_match.json").read_text())
    home = match["home_team"]["id"]
    roles = {p["id"]: dict(team="home" if p["team_id"] == home else "away",
                           gk=p["player_role"]["acronym"] == "GK") for p in match["players"]}
    ev = pd.read_csv(d / f"{mid}_dynamic_events.csv", low_memory=False)
    # A few players appear in the events and tracking but not in the match.json roster (player 973077 in match 1953632). Fill them in with the team_id from the events and mark them as not goalkeeper.
    n_fill = 0
    for pid, tid in ev[["player_id", "team_id"]].dropna().drop_duplicates().itertuples(index=False):
        if int(pid) not in roles:
            roles[int(pid)] = dict(team="home" if int(tid) == home else "away", gk=False); n_fill += 1
    pp = ev[(ev.event_type == "player_possession") & (ev.end_type == "pass")].copy()
    n_off = int((pp.pass_outcome == "offside").sum())
    pp = pp[pp.pass_outcome.isin(["successful", "unsuccessful"]) & pp.player_targeted_id.notna()]
    po = ev[(ev.event_type == "passing_option") & (ev.targeted == True)]  # noqa: E712
    xp = {(r.associated_player_possession_event_id, int(r.player_id)): r.xpass_completion for r in po.itertuples()}
    wanted = {int(f) + j for f in pp.frame_end for j in list(range(-BACK - PREV, 1)) + list(range(1, FLIGHT + 1))}
    frames = load_frames(d / f"{mid}_tracking_extrapolated.jsonl", wanted)
    recs = []
    n_skip = 0
    for r in pp.itertuples():
        f = int(r.frame_end)
        if f not in frames:
            n_skip += 1; continue
        fr = frames[f]
        team = roles[int(r.player_id)]["team"]
        hist = {}
        for j in range(-BACK, 1):
            g = frames.get(f + j)
            if g is None:
                continue
            for p in g["player_data"]:
                hist.setdefault(p["player_id"], []).append((j / FPS, p["x"], p["y"]))
        players = []
        for p in fr["player_data"]:
            pid = p["player_id"]
            if pid not in roles:
                continue
            vx, vy = _velocity_or_zero(hist[pid])
            players.append([pid, round(p["x"], 2), round(p["y"], 2), round(vx, 2), round(vy, 2),
                            int(roles[pid]["team"] == team), int(roles[pid]["gk"]), int(bool(p["is_detected"]))])
        tgt = int(r.player_targeted_id); passer = int(r.player_id)
        ids_in = {p[0] for p in players}
        if tgt not in ids_in or passer not in ids_in:
            n_skip += 1; continue
        b = fr["ball_data"]
        if b.get("x") is None:
            pz = next(p for p in players if p[0] == passer); bx, by = pz[1], pz[2]
        else:
            bx, by = b["x"], b["y"]
        tp = next(p for p in players if p[0] == tgt)
        # State 1 s before release. Velocity again uses only the 5 frames up to that moment.
        prev = []
        hp = {}
        for j in range(-BACK - PREV, -PREV + 1):
            g = frames.get(f + j)
            if g is None:
                continue
            for p in g["player_data"]:
                hp.setdefault(p["player_id"], []).append((j / FPS, p["x"], p["y"]))
        g0 = frames.get(f - PREV)
        if g0 is not None:
            for p in g0["player_data"]:
                if p["player_id"] not in roles:
                    continue
                vx0, vy0 = _velocity_or_zero(hp[p["player_id"]])
                prev.append([p["player_id"], round(p["x"], 2), round(p["y"], 2), round(vx0, 2), round(vy0, 2)])
        # Position of each player 0.3 s and 0.5 s after release
        nxt = {}
        for j in (3, 5):
            g = frames.get(f + j)
            if g is not None:
                nxt[str(j)] = [[p["player_id"], round(p["x"], 2), round(p["y"], 2)] for p in g["player_data"] if p["player_id"] in roles]
        zs = [frames[f + j]["ball_data"].get("z") for j in range(1, FLIGHT + 1) if f + j in frames]
        zs = [z for z in zs if z is not None]
        sgn = 1.0 if r.attacking_side == "left_to_right" else -1.0
        recs.append(dict(match=mid, event_id=r.event_id, frame=f, period=int(r.period), sgn=sgn,
                         ball=[round(bx, 2), round(by, 2)], ball_detected=bool(b.get("is_detected")),
                         passer=passer, target=tgt, y=int(r.pass_outcome == "successful"),
                         dist=round(float(np.hypot(tp[1] - bx, tp[2] - by)), 2),
                         fwd=round(float(sgn * (tp[1] - bx)), 2),
                         high_pass=None if pd.isna(r.high_pass) else bool(r.high_pass),
                         pressure=None if pd.isna(r.overall_pressure_end) else r.overall_pressure_end,
                         third=r.third_start, target_detected=bool(tp[7]),
                         fully_extrapolated=bool(r.fully_extrapolated),
                         sc_xpass=None if pd.isna(xp.get((r.event_id, tgt), np.nan)) else float(xp[(r.event_id, tgt)]),
                         players=players, players_prev=prev, players_next=nxt,
                         zmax_flight=round(max(zs), 2) if zs else None,
                         phase_def=None if pd.isna(r.team_out_of_possession_phase_type) else r.team_out_of_possession_phase_type,
                         lead_to_shot=bool(r.lead_to_shot) if pd.notna(r.lead_to_shot) else False))
    return recs, dict(match=mid, passes=len(recs), skipped=n_skip, offside=n_off, roster_filled=n_fill)


def extract_passes(out_path, root=None, matches=None):
    """Write all passes of the 20 matches (or of the match ids in matches) to out_path (jsonl) and the counts to extract_stats.json in the same directory."""
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    ids = [m for m in match_ids(root) if matches is None or m in matches]
    t0 = time.time(); n_all = 0; stats = []
    with open(out_path, "w") as fo:
        for k, mid in enumerate(ids, 1):
            recs, st = extract_match(mid, root)
            for rec in recs:
                fo.write(json.dumps(rec) + "\n")
            n_all += len(recs); stats.append(st)
            el = time.time() - t0
            print(f"[{k}/{len(ids)}] {mid} passes {st['passes']}, skipped {st['skipped']}, offside dropped {st['offside']}, "
                  f"roster filled {st['roster_filled']}  total {n_all}  {el:.0f}s, about {el / k * (len(ids) - k):.0f}s left", flush=True)
    (out_path.parent / "extract_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"Done, {n_all} passes in total, written to {out_path}", flush=True)
    return out_path


def extract_prev(passes_path, out_path, lags=(5, 10, 15, 20), root=None, only_final_third=True):
    """Position and velocity of each player lag frames before release (velocity uses only the 5 frames up to that moment, same method as players_prev), for changing T in the reachable area.
    Only players on the pitch at the moment of release are kept. One line per pass, {match, event_id, "<lag>": [[id, x, y, vx, vy], ...]}, in the same order as passes.jsonl."""
    root = Path(root or data_root())
    recs = load_passes(passes_path)
    if only_final_third:
        recs = final_third(recs)
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    by_match = {}
    for r in recs:
        by_match.setdefault(r["match"], []).append(r)
    rows = {}
    for k, (mid, rs) in enumerate(by_match.items(), 1):
        wanted = {r["frame"] - lag - j for r in rs for lag in lags for j in range(BACK + 1)}
        frames = load_frames(root / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl", wanted)
        for r in rs:
            ids = {p[0] for p in r["players"]}
            row = dict(match=mid, event_id=r["event_id"])
            for lag in lags:
                f = r["frame"] - lag
                hp = {}
                for j in range(-BACK, 1):
                    g = frames.get(f + j)
                    if g is None:
                        continue
                    for p in g["player_data"]:
                        hp.setdefault(p["player_id"], []).append((j / FPS, p["x"], p["y"]))
                g0 = frames.get(f)
                st = []
                if g0 is not None:
                    for p in g0["player_data"]:
                        if p["player_id"] not in ids:
                            continue
                        vx0, vy0 = _velocity_or_zero(hp[p["player_id"]])
                        st.append([p["player_id"], round(p["x"], 2), round(p["y"], 2), round(vx0, 2), round(vy0, 2)])
                row[str(lag)] = st
            rows[(mid, r["event_id"])] = row
        print(f"[{k}/{len(by_match)}] {mid} {len(rs)} passes  {time.time() - t0:.0f}s", flush=True)
    with open(out_path, "w") as fo:
        for r in recs:
            fo.write(json.dumps(rows[(r["match"], r["event_id"])]) + "\n")
    print(f"Done, {len(recs)} passes, written to {out_path}", flush=True)
    return out_path


def load_passes(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def final_third(recs):
    """Passes released in the attacking third (the ball is beyond x = 17.5 m in the attacking direction)."""
    return [r for r in recs if r["sgn"] * r["ball"][0] > 17.5]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prev":
        extract_prev(sys.argv[2], sys.argv[3])
    else:
        args = sys.argv[1:]
        only = None
        if "--matches" in args:   # python -m acup.data out.jsonl --matches 1996435[,id...]
            i = args.index("--matches"); only = {int(m) for m in args[i + 1].split(",")}; args = args[:i] + args[i + 2:]
        extract_passes(args[0] if args else "results/passes.jsonl", matches=only)
