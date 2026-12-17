"""
reach.py, the area each player can reach at the moment of the pass
============================
The centre is the position T seconds before release (default 1 s) plus the velocity at that moment times T,
i.e. where the player would be by running on in the same direction at the same speed.
The radius is 0.5 a T squared (a = 7 m/s^2, 3.5 m for T = 1 s), the extra offset that acceleration can give
within those T seconds.
Candidate points are the grid points inside the circle, with an adjustable step (2 m grid, 9 points for a
defender; 1 m grid, 37 points for a single-player what-if).
For a player with no record T seconds before release (the start of a clip), the centre is his position at release.

Input  acup.scene.Scene
Output  array of centres, array of grid offsets

Usage
  from acup.reach import disc_grid, centres
  gdx, gdy = disc_grid(step=2.0, rad=3.5)
"""
import math

import numpy as np


def disc_grid(step, rad):
    """Grid points with step step inside a circle of radius rad, sorted by dx and then by dy, ascending."""
    n = int(math.floor(rad / step + 1e-9))
    pts = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)
           if (i * step) ** 2 + (j * step) ** 2 <= rad * rad + 1e-9]
    return np.array([p[0] for p in pts], dtype=np.float64), np.array([p[1] for p in pts], dtype=np.float64)


def centres(ids, X, prev, T=1.0):
    """Centre of the reachable circle of each player. ids matches X (current x, y, vx, vy) one to one, prev is the state T seconds before release."""
    cx = np.empty(len(ids)); cy = np.empty(len(ids))
    for k, pid in enumerate(ids):
        pv = prev.get(int(pid))
        if pv is None:
            cx[k], cy[k] = X[k, 0], X[k, 1]
        else:
            cx[k], cy[k] = pv[0] + pv[2] * T, pv[1] + pv[3] * T
    return cx, cy


def reach_radius(a=7.0, T=1.0):
    return 0.5 * a * T * T
