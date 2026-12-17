"""
acup, where defenders should stand when the attack adapts to them (Analytics Cup 2.0)
============================
The defence positions first, the attack sees it and plays its best reply within one second. Three plans for the defenders near
the ball are compared after that reply: the static plan (best with the attack standing still, the usual way), the fixed-reach
plan (best against a reply within 3.5 m) and the robust plan (recommended, best on average over replies of several lengths).
docs/MODULES.md says which modules are the entry points, which build the default results and which are one-off checks.

Entry point
  api                three functions, plan, stress_test, explain, and record_from_arrays for data from elsewhere
Model
  data, scene        read the SkillCorner open data and turn one pass into arrays
  fpmath             exp, log, hypot bit-identical to JavaScript, so the page and Python give the same numbers
  pitch_control      Spearman's possession model
  danger             the danger D (pass choice, pass success, threat of the spot)
  reach              where each player can get in one second
  reply, grid_converge, converged   the attack's best reply and the three defensive searches, at the converged resolution
  explain            the danger split over the receivers
Default results
  fit, danger_params engine, promote, summarize, evidence, shotcheck, deviation_weights, cachecheck
Checks run once for the write-up
  offside, offside_tol, naive_setups, lane_block, jitter, reply_orders, overlap, real_moves, real_moves_centre, expected_plan,
  blend_plan, moved_v0, multistart, movement, movement_ua, attacker_reply, robust, reach_uncertain, danger_models, grid_refine,
  converged_check, featured_models, featured_search, mechanisms, cases, converged_cases
Interactive page
  converged_single, challenge, moments, webjudge, webdata

Input  none
Output  none

Usage
  import acup
  from acup.api import plan, stress_test, explain, record_from_arrays
"""
__version__ = "0.1.0"
