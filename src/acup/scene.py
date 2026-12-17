"""
scene.py, turn the record of one pass into arrays the model can use directly
============================
The attack (the passer's team) and the defence each get a (players, 4) array with columns x, y, vx, vy,
in the order the players appear in the record.
Also stored are player ids, goalkeeper flags, whether each player was detected, the index of the passer
in the attack array (-1 if not found), the ball position, the attacking direction sgn, and the position
and velocity of each player 1 s before release (the starting point of the reachable area, see acup.reach).
Coordinates are in the fixed pitch frame and are not rotated.

Input  one record (dict) written by acup.data.extract_passes
Output  Scene

Usage
  from acup.scene import scene_from_record
  sc = scene_from_record(rec)
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Scene:
    att: np.ndarray        # (na, 4) x, y, vx, vy
    att_ids: np.ndarray
    att_det: np.ndarray
    def_: np.ndarray       # (nd, 4)
    def_ids: np.ndarray
    def_gk: np.ndarray
    def_det: np.ndarray
    bx: float
    by: float
    passer: int            # index of the passer in att, -1 if none
    sgn: float             # 1 means the attack goes towards +x
    prev: dict             # player id -> (x, y, vx, vy), 1 s before release


def scene_from_record(r):
    att, att_ids, att_det, de, de_ids, de_gk, de_det = [], [], [], [], [], [], []
    for pid, x, y, vx, vy, is_att, gk, det in r["players"]:
        if is_att:
            att.append((x, y, vx, vy)); att_ids.append(pid); att_det.append(bool(det))
        else:
            de.append((x, y, vx, vy)); de_ids.append(pid); de_gk.append(bool(gk)); de_det.append(bool(det))
    passer = att_ids.index(r["passer"]) if r["passer"] in att_ids else -1
    return Scene(np.array(att, dtype=np.float64).reshape(-1, 4), np.array(att_ids, dtype=np.int64), np.array(att_det),
                 np.array(de, dtype=np.float64).reshape(-1, 4), np.array(de_ids, dtype=np.int64), np.array(de_gk, dtype=np.bool_),
                 np.array(de_det), float(r["ball"][0]), float(r["ball"][1]), passer, float(r["sgn"]),
                 {p[0]: (p[1], p[2], p[3], p[4]) for p in r["players_prev"]})
