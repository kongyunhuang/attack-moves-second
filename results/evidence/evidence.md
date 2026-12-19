# Evidence tables

Converged search (defence 2 m grid plus 0.25 m refinement, attack 0.5 m grid plus refinement). After the reaction every value is judged by the larger of the solver reaction and the reaction on a grid of step rad / 28, the tighter lower bound on the attack's best reaction; the solver's own reaction is a side note. Levels are the danger in percent, the chance that the next pass reaches a receiver from whose spot a shot follows within 10 seconds after his possession ends (SkillCorner's lead_to_shot). Intervals resample the 20 matches 2000 times.

## Pass success left one match out

Each match predicted by the parameters fitted on the other 19, pooled (`acup.fit`, `results/fit/lomo_metrics.json`). Distance only is a logistic regression on pass distance, its forward part and distance squared.

| model | AUC, final-third passes | AUC, all passes | log loss, final third | log loss, all |
|---|---|---|---|---|
| success model with the lane term (used) | 0.800 (n 3418) | 0.849 (n 15993) | 0.432 | 0.331 |
| without the lane term | 0.769 (n 3418) | 0.823 (n 15993) | 0.466 | 0.352 |
| distance only (no pitch control) | 0.613 (n 3418) | 0.710 (n 15993) | 0.569 | 0.396 |

## Headline, the robust plan

The robust plan minimises half the mean danger over 20 draws of real movement (each reacting receiver at the centre of his run plus a real deviation from another pass of the same match) plus half the mean danger after the solver's reactions within 0.875, 1.75 and 3.5 m (acup.blend_plan, lam 0.5). Every pass (3407), judged by the larger of the two reactions. Stored spots, and every plan's search started again from the other plans' spots where those score better on its own objective (symmetric).

| True radius | robust plan removes beyond static plan, stored | symmetric | robust plan worse than staying put, stored | by a point | symmetric | static plan worse, stored | symmetric |
|---|---|---|---|---|---|---|---|
| 0 m | -9% [-10, -9] | -11% [-12, -11] | 0.38% | 0.12% | 0.38% | 0.0% | 0.0% |
| 0.875 m | +21% [+19, +22] | +18% [+17, +19] | 0.09% | 0.03% | 0.09% | 3.6% | 3.3% |
| 1.75 m | +33% [+30, +35] | +30% [+28, +32] | 0.23% | 0.00% | 0.26% | 5.7% | 5.5% |
| 2.5 m | +40% [+37, +43] | +37% [+34, +40] | 0.29% | 0.12% | 0.32% | 8.2% | 8.0% |
| 3.5 m | +54% [+50, +59] | +50% [+46, +55] | 0.85% | 0.23% | 0.85% | 11.9% | 11.2% |
| 5.25 m | +56% [+50, +62] | +52% [+47, +58] | 5.05% | 2.96% | 4.93% | 18.6% | 18.3% |

Weighted by how far real receivers change course, the robust plan removes +16% [+15, +18] beyond static plan with the stored spots and +14% [+13, +15] symmetric; it ends worse than staying put in 0.20% (0.05% by a point or more).

Under the test draws of real movement (draws apart from the planning draws) the mean danger is 20.13 staying put, 14.48 for the static plan that does not peek (S_c), 14.61 for the reaction-only plan and 14.27 for the robust plan (-0.22 points against S_c [-0.26, -0.18], below it in 20 of 20 matches; the reaction-only plan is below S_c in 1).

## Main result, every final-third pass

| Passes | Staying put | static plan | fixed-reach plan | robust plan | fixed-reach plan removes beyond static plan | robust plan removes beyond static plan | robust plan minus fixed-reach plan (points) | static plan worse than staying put | fixed-reach plan worse | robust plan worse |
|---|---|---|---|---|---|---|---|---|---|---|
| 3407 | 30.90 | 25.46 | 22.06 | 22.51 | +63% [+58, +68] | +54% [+50, +59] | +0.45 [+0.42, +0.49] | 11.9% [10.9, 12.8] (405) | 0.23% (8) | 0.85% (29) |

With the attack standing still the robust plan's mean danger is 14.40.

## The reaction-only plan, every final-third pass

The reaction-only plan minimises the plain mean over the attack standing still and the reactions within 0.875, 1.75 and 3.5 m (results/engine). It is kept for comparison.

| Judge | Passes | Staying put | static plan | fixed-reach plan | reaction-only plan | fixed-reach plan removes beyond static plan | reaction-only plan removes beyond static plan | reaction-only plan minus fixed-reach plan (points) | static plan worse than staying put | fixed-reach plan worse | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Larger of the two reactions | 3407 | 30.90 | 25.46 | 22.06 | 22.37 | +63% [+58, +68] | +57% [+52, +62] | +0.32 [+0.28, +0.35] | 11.9% [10.9, 12.8] (405) | 0.23% (8) | 0.68% (23) |
| Solver reaction only | 3407 | 30.60 | 25.16 | 21.39 | 21.86 | +69% [+64, +75] | +61% [+56, +66] | +0.47 [+0.43, +0.52] | 11.5% [10.4, 12.6] (392) | 0.00% (0) | 0.32% (11) |

With the attack standing still the mean danger is 20.51 at the actual positions, 13.78 under static plan, 15.65 under fixed-reach plan and 14.49 under reaction-only plan.

## The plans against true attacker radii (every pass, judged)

| True radius | Staying put | static plan | fixed-reach plan | robust plan | reaction-only plan | robust plan removes beyond static plan | robust plan minus reaction-only plan (points) | static plan, fixed-reach plan, robust plan worse than staying put | by a point | Matches robust plan below static plan, fixed-reach plan, reaction-only plan |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 m (attack still) | 20.51 | 13.78 | 15.65 | 14.40 | 14.49 | -9% [-10, -9] | -0.093 [-0.126, -0.060] | 0.0%, 2.82%, 0.38% | 0.00%, 1.00%, 0.12% | 0, 20, 18 of 20 |
| 0.875 m | 23.75 | 17.58 | 17.76 | 16.32 | 16.54 | +21% [+19, +22] | -0.221 [-0.262, -0.186] | 3.6%, 1.47%, 0.09% | 1.94%, 0.47%, 0.03% | 20, 20, 20 of 20 |
| 1.75 m | 26.25 | 20.29 | 19.38 | 18.34 | 18.44 | +33% [+30, +35] | -0.103 [-0.145, -0.069] | 5.7%, 0.73%, 0.23% | 3.43%, 0.26%, 0.00% | 20, 20, 20 of 20 |
| 2.5 m (held out) | 28.27 | 22.57 | 20.56 | 20.28 | 20.28 | +40% [+37, +43] | +0.006 [-0.020, +0.028] | 8.2%, 0.35%, 0.29% | 4.61%, 0.12%, 0.12% | 20, 20, 8 of 20 |
| 3.5 m | 30.90 | 25.46 | 22.06 | 22.51 | 22.37 | +54% [+50, +59] | +0.136 [+0.104, +0.171] | 11.9%, 0.23%, 0.85% | 7.78%, 0.06%, 0.23% | 20, 0, 1 of 20 |
| 5.25 m (held out) | 35.01 | 30.15 | 26.81 | 27.44 | 27.25 | +56% [+50, +62] | +0.188 [+0.136, +0.239] | 18.6%, 3.02%, 5.05% | 13.03%, 1.50%, 2.96% | 20, 0, 2 of 20 |

Weighted by the receivers' real deviation (weights 0.227, 0.530, 0.223, 0.020 for 0, 0.875, 1.75 and 3.5 m, rounded to three decimals as in every weighted number), staying put 23.72, static plan 17.48, fixed-reach plan 17.73, robust plan 16.46, reaction-only plan 16.62; the robust plan removes +16% [+15, +18] beyond static plan and is -0.158 points against reaction-only plan [-0.189, -0.131]. Worse than staying put, averaged with the same weights, static plan 3.41%, fixed-reach plan 1.59%, robust plan 0.20% (by a point or more 1.95%, 0.54%, 0.05%). Largest shortfall behind the best of static plan, fixed-reach plan and the robust plan at any radius, static plan 3.41, fixed-reach plan 1.87, robust plan 0.63 points. The robust plan's search stopped at its round cap in 0 passes.

## The blend plan lam 0.25 against true attacker radii (every pass, judged, beside the radius table)

| True radius | Blend | Removes beyond static plan | Blend minus reaction-only plan (points) | Blend minus fixed-reach plan (points) | Worse than staying put | by a point | Matches below static plan, reaction-only plan, fixed-reach plan |
|---|---|---|---|---|---|---|---|
| 0 m | 14.52 | -11% [-12, -10] | +0.025 [-0.006, +0.052] | -1.131 | 0.44% | 0.12% | 0, 6, 20 |
| 0.875 m | 16.38 | +20% [+18, +21] | -0.159 [-0.196, -0.126] | -1.376 | 0.06% | 0.00% | 20, 20, 20 |
| 1.75 m | 18.30 | +33% [+31, +36] | -0.137 [-0.178, -0.103] | -1.074 | 0.15% | 0.00% | 20, 20, 20 |
| 2.5 m | 20.19 | +42% [+39, +45] | -0.087 [-0.104, -0.072] | -0.369 | 0.12% | 0.03% | 20, 20, 20 |
| 3.5 m | 22.32 | +58% [+53, +63] | -0.048 [-0.069, -0.025] | +0.269 | 0.53% | 0.12% | 20, 18, 0 |
| 5.25 m | 27.24 | +60% [+54, +66] | -0.014 [-0.047, +0.019] | +0.426 | 4.87% | 2.47% | 20, 12, 0 |

Weighted by how far real receivers change course: blend 16.51, removes +16% [+14, +17] beyond static plan, -0.110 [-0.141, -0.084] points against reaction-only plan; worse than staying put 0.17% (0.03% by a point). Test draws of real movement, mean 14.43.

## The reaction-only plan against true attacker radii (every pass, judged)

| True radius | Staying put | static plan | fixed-reach plan | reaction-only plan | fixed-reach plan removes beyond static plan | reaction-only plan removes beyond static plan | reaction-only plan minus fixed-reach plan (points) | static plan, fixed-reach plan, reaction-only plan worse than staying put | Matches reaction-only plan below static plan, below fixed-reach plan |
|---|---|---|---|---|---|---|---|---|---|
| 0 m (attack still) | 20.51 | 13.78 | 15.65 | 14.49 | -28% [-29, -27] | -11% [-11, -10] | -1.16 | 0.0%, 2.82%, 0.26% | 0, 20 of 20 |
| 0.875 m | 23.75 | 17.58 | 17.76 | 16.54 | -3% [-4, -1] | +17% [+15, +19] | -1.22 | 3.6%, 1.47%, 0.03% | 20, 20 of 20 |
| 1.75 m | 26.25 | 20.29 | 19.38 | 18.44 | +15% [+13, +17] | +31% [+29, +33] | -0.94 | 5.7%, 0.73%, 0.18% | 20, 20 of 20 |
| 2.5 m (held out) | 28.27 | 22.57 | 20.56 | 20.28 | +35% [+33, +38] | +40% [+37, +43] | -0.28 | 8.2%, 0.35%, 0.15% | 20, 20 of 20 |
| 3.5 m | 30.90 | 25.46 | 22.06 | 22.37 | +63% [+58, +68] | +57% [+52, +62] | +0.32 | 11.9%, 0.23%, 0.68% | 20, 0 of 20 |
| 5.25 m (held out) | 35.01 | 30.15 | 26.81 | 27.25 | +69% [+62, +76] | +60% [+54, +66] | +0.44 | 18.6%, 3.02%, 4.61% | 20, 0 of 20 |

Largest shortfall behind the best of the three plans at any radius, in points. The static plan 3.41, fixed-reach plan 1.87, reaction-only plan 0.72.
Expected danger when the radius follows the receivers' real deviation from their centre one second before release (weights 0.227, 0.530, 0.223, 0.020 for 0, 0.875, 1.75 and 3.5 m, rounded to three decimals as in every weighted number). Staying put 23.72, static plan 17.48, fixed-reach plan 17.73, reaction-only plan 16.62; reaction-only plan removes +14% [+13, +15] beyond static plan, fixed-reach plan -4% [-5, -3]. The real deviation is how far a receiver did move, not how far he could, so it is a reading of typical play rather than of reach.

Worse than staying put by a point or more, and the gap to the static plan in points:

| True radius | static plan worse by a point | fixed-reach plan worse by a point | reaction-only plan worse by a point | fixed-reach plan minus static plan (points) | reaction-only plan minus static plan (points) |
|---|---|---|---|---|---|
| 0 m (attack still) | 0.00% | 1.00% | 0.03% | +1.87 | +0.72 |
| 0.875 m | 1.94% | 0.47% | 0.00% | +0.17 | -1.04 |
| 1.75 m | 3.43% | 0.26% | 0.00% | -0.91 | -1.85 |
| 2.5 m (held out) | 4.61% | 0.12% | 0.03% | -2.01 | -2.29 |
| 3.5 m | 7.78% | 0.06% | 0.12% | -3.41 | -3.09 |
| 5.25 m (held out) | 13.03% | 1.50% | 2.38% | -3.34 | -2.90 |

Averaged over 0, 0.875, 1.75 and 3.5 m with the real-deviation weights, worse than staying put: static plan 3.41%, fixed-reach plan 1.59%, reaction-only plan 0.13%; by a point or more static plan 1.95%, fixed-reach plan 0.54%, reaction-only plan 0.01%. Where static plan is worse than staying put at 3.5 m (405 passes) it is worse by 1.75 points at the median, 3.17 on average and 7.97 at the 90th percentile. Searches that stopped at their round cap: S_cap 0, R_cap 0, Ua_cap 0, reply_cap 0.

The reaction-only plan with those weights in place of the plain mean (one pass in five), next to the equal-weight reaction-only plan on the same passes

| True radius | reaction-only plan, equal weights | reaction-only plan, weights from the real deviation | Weighted reaction-only plan removes beyond static plan | Weighted reaction-only plan minus fixed-reach plan (points) |
|---|---|---|---|---|
| 0 m (attack still) | 14.55 | 14.50 | -10% [-12, -8] | -1.40 |
| 0.875 m | 16.65 | 16.39 | +20% [+16, +23] | -1.71 |
| 1.75 m | 18.67 | 18.69 | +28% [+25, +32] | -1.04 |
| 2.5 m (held out) | 20.59 | 21.05 | +29% [+25, +33] | +0.13 |
| 3.5 m | 23.03 | 24.10 | +32% [+26, +37] | +1.46 |
| 5.25 m (held out) | 27.85 | 28.73 | +33% [+27, +40] | +1.27 |

## Leave-one-match-out parameters (every pass, judged)

Staying put 30.93, static plan 25.46, fixed-reach plan 22.04; fixed-reach plan removes +63% [+57, +68] beyond static plan; static plan worse than staying put 12.0%, fixed-reach plan 0.23%.

## The reaction-only plan with leave-one-match-out parameters (every pass, judged)

| Reach of the reaction | Staying put | static plan | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond static plan | reaction-only plan minus fixed-reach plan (points) | static plan worse than staying put | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|
| 0.875 m | 23.74 | 17.56 | 17.75 | 16.52 | +17% [+15, +18] | -1.23 [-1.30, -1.15] | 3.7% | 0.06% |
| 1.75 m | 26.25 | 20.27 | 19.37 | 18.43 | +31% [+29, +33] | -0.94 [-0.99, -0.88] | 5.8% | 0.09% |
| 3.5 m | 30.93 | 25.46 | 22.04 | 22.36 | +57% [+52, +62] | +0.32 [+0.27, +0.36] | 12.0% | 0.50% |

## The robust plan with leave-one-match-out parameters (every pass, judged)

Every plan searched and judged with the danger model fitted on the other 19 matches; the robust plan starts from the better of where the defenders stood and the reaction-only spots of that run (acup.blend_lomo, 3407 passes).

| True radius | Staying put | static plan | fixed-reach plan | reaction-only plan | robust plan | robust plan removes beyond static plan | reaction-only plan removes beyond static plan | robust plan minus reaction-only plan (points) | static plan worse than staying put | robust plan worse | by a point |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 m | 20.49 | 13.75 | 15.63 | 14.47 | 14.44 | -10% [-11, -10] | -11% [-11, -10] | -0.03 [-0.05, +0.00] | 0.0% | 0.32% | 0.06% |
| 0.875 m | 23.74 | 17.56 | 17.75 | 16.52 | 16.37 | +19% [+18, +21] | +17% [+15, +18] | -0.15 [-0.19, -0.11] | 3.7% | 0.00% | 0.00% |
| 1.75 m | 26.25 | 20.27 | 19.37 | 18.43 | 18.38 | +32% [+29, +34] | +31% [+29, +33] | -0.05 [-0.08, -0.03] | 5.8% | 0.12% | 0.00% |
| 2.5 m | 28.28 | 22.56 | 20.55 | 20.26 | 20.27 | +40% [+37, +43] | +40% [+37, +43] | +0.02 [+0.00, +0.03] | 8.6% | 0.47% | 0.15% |
| 3.5 m | 30.93 | 25.46 | 22.04 | 22.36 | 22.45 | +55% [+50, +60] | +57% [+52, +62] | +0.09 [+0.06, +0.11] | 12.0% | 0.59% | 0.15% |
| 5.25 m | 35.04 | 30.16 | 26.82 | 27.22 | 27.37 | +57% [+51, +64] | +60% [+53, +67] | +0.15 [+0.11, +0.18] | 18.6% | 5.34% | 2.41% |

## The robust plan under the danger model variants

Searched again and judged with each variant's parameters on the 341 passes of the variant runs (acup.blend_variant). How much more danger it removes than the static plan after the reaction, the share of passes where it ends worse than staying put, and under the test draws of real movement the matches where its mean is below the static plan's.

| variant | more than the static plan, 0.875 m | more than the static plan, 3.5 m | worse than staying put, 3.5 m | matches below the static plan, real movement |
|---|---|---|---|---|
| choice_flat | 18.9% | 38.0% | 0.59% | 20 of 20 |
| choice_sharp | 26.1% | 76.5% | 1.47% | 20 of 20 |
| success_lane_mid_press | 18.2% | 39.3% | 0.29% | 20 of 20 |
| success_lane_trim | 17.4% | 48.6% | 1.47% | 20 of 20 |
| success_nolane | 19.9% | 58.9% | 1.17% | 19 of 20 |
| success_raw | 17.9% | 58.2% | 0.88% | 20 of 20 |
| success_shaw | 15.9% | 42.5% | 1.76% | 20 of 20 |
| threat_coarse | 18.9% | 55.2% | 1.47% | 20 of 20 |
| threat_goal | 25.0% | 70.3% | 2.64% | 19 of 20 |
| threat_interp | 18.4% | 45.9% | 0.59% | 20 of 20 |
| threat_smooth | 16.6% | 46.2% | 0.88% | 20 of 20 |

## Robustness settings (judged)

The static plan and fixed-reach plan on one pass in five (all receivers, one pass in ten); reaction-only plan on one pass in ten of the same passes, with staying put, static plan and fixed-reach plan on those passes beside it. For a reach setting every step scales with its radius and reaction-only plan assumes 0, rad / 4, rad / 2 and rad. The T 1.5 s settings (5.6 to 10.1 m) are not reported, their search did not converge at the scaled steps. The reaction-only plan was not computed with all receivers.

| Setting | Passes | Staying put, static plan, fixed-reach plan | fixed-reach plan removes beyond static plan | static plan worse than staying put | Passes (reaction-only plan) | Staying put, static plan, fixed-reach plan, reaction-only plan (reaction-only plan sample) | reaction-only plan removes beyond static plan | reaction-only plan minus fixed-reach plan (points) | reaction-only plan worse than staying put |
|---|---|---|---|---|---|---|---|---|---|
| Move detected players only | 673 | 30.8, 25.1, 22.0 | +56% [+48, +64] | 10.7% | 336 | 32.0, 26.0, 23.0, 23.4 | +45% [+35, +56] | +0.37 [+0.21, +0.51] | 0.6% |
| T 0.5 s, a 5 (radius 0.625 m) | 682 | 23.3, 21.2, 20.9 | +12% [+10, +14] | 1.6% | 341 | 24.1, 22.0, 21.7, 21.7 | +10% [+8, +13] | +0.03 [+0.02, +0.05] | 0.3% |
| T 0.5 s, a 7 (radius 0.875 m) | 682 | 24.1, 21.3, 20.8 | +16% [+14, +18] | 2.8% | 341 | 25.0, 22.1, 21.7, 21.8 | +12% [+9, +15] | +0.07 [+0.06, +0.09] | 0.6% |
| T 0.5 s, a 9 (radius 1.12 m) | 682 | 24.9, 21.4, 20.8 | +17% [+15, +20] | 2.1% | 341 | 25.9, 22.3, 21.7, 21.8 | +13% [+10, +16] | +0.12 [+0.09, +0.15] | 0.6% |
| T 1 s, a 5 (radius 2.5 m) | 682 | 28.8, 23.9, 21.7 | +45% [+38, +52] | 7.9% | 341 | 29.8, 24.7, 22.7, 22.9 | +35% [+28, +42] | +0.21 [+0.11, +0.30] | 0.3% |
| T 1 s, a 9 (radius 4.5 m) | 682 | 33.9, 28.3, 23.7 | +82% [+71, +95] | 16.9% | 341 | 35.2, 29.1, 24.7, 25.1 | +67% [+55, +81] | +0.41 [+0.22, +0.58] | 0.9% |
| Receivers 2 | 682 | 28.2, 22.5, 20.2 | +42% [+36, +49] | 6.2% | 341 | 29.3, 23.3, 21.0, 21.3 | +32% [+25, +39] | +0.36 [+0.24, +0.48] | 0.6% |
| Receivers 6 | 682 | 33.3, 27.8, 24.0 | +69% [+59, +79] | 12.3% | 341 | 34.5, 28.7, 25.0, 25.4 | +56% [+45, +68] | +0.45 [+0.32, +0.57] | 0.6% |
| Receivers all | 341 | 35.3, 29.6, 25.6 | +71% [+59, +85] | 14.4% | not computed | | | | |
| Attacker grid rounds 1 | 682 | 31.4, 25.5, 22.3 | +55% [+48, +61] | 10.4% | 341 | 32.6, 26.5, 23.3, 23.7 | +45% [+36, +54] | +0.44 [+0.31, +0.56] | 0.6% |
| Attacker grid rounds 3 | 682 | 31.7, 25.9, 22.7 | +56% [+50, +63] | 11.3% | 341 | 32.9, 26.9, 23.7, 24.1 | +46% [+36, +56] | +0.40 [+0.20, +0.59] | 0.6% |
| Defenders 1 | 682 | 31.7, 28.5, 27.2 | +41% [+33, +54] | 16.4% | 341 | 32.9, 29.7, 28.2, 28.5 | +36% [+24, +52] | +0.31 [+0.21, +0.41] | 3.5% |
| Defenders 3 | 682 | 31.7, 26.5, 24.4 | +42% [+35, +50] | 10.7% | 341 | 32.9, 27.4, 25.4, 25.7 | +30% [+23, +39] | +0.31 [+0.19, +0.44] | 1.5% |

### Move detected players only, the robust plan

On the 673 passes of the setting above, the reaction-only plan, the plan made for real movement (E) and the robust plan (lam 0.5) were searched with only the defenders and receivers the camera saw at release moving, from the same starts, with the same draws of real movement and the same judge as the main results (acup.detected_robust). The main results on the same passes are beside them. "Beyond static plan" is how much more danger the robust plan removes than the static plan; the difference uses the same resamples.

| Reading | Staying put (danger, %) | static plan worse | reaction-only plan worse | E worse | robust plan worse | robust plan beyond static plan | main results, same passes: static plan worse, robust plan worse, beyond static plan | difference (points) |
|---|---|---|---|---|---|---|---|---|
| reaction within 0.875 m | 24.0 | 2.82% | 0.00% | 0.59% | 0.15% | +18.8% [+15.3, +22.3] | 2.82%, 0.30%, +19.5% [+16.3, +22.8] | -0.7 [-1.8, +0.3] |
| reaction within 3.5 m | 30.8 | 10.70% | 0.74% | 5.05% | 0.89% | +47.9% [+41.0, +54.8] | 11.14%, 0.89%, +49.8% [+42.8, +56.9] | -1.9 [-5.1, +1.9] |
| real movement (test draws) | 20.6 | 0.74% | 0.30% | 0.00% | 0.00% | +11.2% [+8.7, +14.4] | 1.19%, 0.00%, +11.3% [+8.8, +14.4] | -0.1 [-0.7, +0.5] |

## Danger model variants (judged)

One block of the danger model swapped at a time, the plans solved and judged under the swapped model, one pass in ten.

| Setting | Passes | Staying put, static plan, fixed-reach plan | fixed-reach plan removes beyond static plan | static plan worse than staying put | Passes (reaction-only plan) | Staying put, static plan, fixed-reach plan, reaction-only plan (reaction-only plan sample) | reaction-only plan removes beyond static plan | reaction-only plan minus fixed-reach plan (points) | reaction-only plan worse than staying put |
|---|---|---|---|---|---|---|---|---|---|
| Success without the lane term | 341 | 32.9, 29.5, 27.2 | +69% [+56, +86] | 11.4% | 341 | 32.9, 29.5, 27.2, 27.4 | +62% [+50, +76] | +0.23 [+0.08, +0.36] | 1.8% |
| Success with a pressing term | 341 | 32.7, 26.3, 23.3 | +48% [+38, +58] | 7.6% | 341 | 32.7, 26.3, 23.3, 23.8 | +40% [+32, +49] | +0.47 [+0.28, +0.64] | 0.6% |
| Success, possession parameters 0.45, 4.3, 15 | 341 | 32.7, 26.6, 23.4 | +52% [+42, +64] | 9.7% | 341 | 32.7, 26.6, 23.4, 23.9 | +44% [+35, +55] | +0.45 [+0.31, +0.59] | 0.3% |
| Success without distance correction | 341 | 31.3, 26.9, 24.1 | +65% [+53, +79] | 6.7% | 341 | 31.3, 26.9, 24.1, 24.2 | +63% [+53, +74] | +0.09 [-0.15, +0.33] | 0.3% |
| Success, lane trimmed at the receiver end only | 341 | 32.8, 26.9, 23.4 | +58% [+48, +69] | 7.9% | 341 | 32.8, 26.9, 23.4, 23.9 | +50% [+40, +61] | +0.49 [+0.39, +0.60] | 0.9% |
| Choice coefficients times 0.5 | 341 | 28.5, 23.9, 21.7 | +47% [+39, +55] | 7.3% | 341 | 28.5, 23.9, 21.7, 22.1 | +39% [+32, +46] | +0.36 [+0.23, +0.48] | 0.0% |
| Choice coefficients times 2 | 341 | 36.1, 29.7, 24.3 | +85% [+64, +114] | 18.8% | 341 | 36.1, 29.7, 24.3, 24.7 | +79% [+60, +107] | +0.38 [+0.20, +0.58] | 1.8% |
| Threat surface on a 10 m grid | 341 | 32.2, 26.8, 23.1 | +66% [+55, +81] | 12.9% | 341 | 32.2, 26.8, 23.1, 23.6 | +57% [+45, +73] | +0.50 [+0.35, +0.65] | 0.6% |
| Threat surface shrinkage k 80 | 341 | 32.0, 26.2, 23.0 | +56% [+45, +67] | 11.1% | 341 | 32.0, 26.2, 23.0, 23.4 | +48% [+38, +59] | +0.47 [+0.34, +0.59] | 0.6% |
| Threat surface outcome goal | 341 | 5.3, 4.4, 3.7 | +76% [+57, +102] | 19.4% | 341 | 5.3, 4.4, 3.7, 3.7 | +72% [+54, +99] | +0.04 [-0.00, +0.07] | 2.6% |
| Threat surface interpolated to 1 m | 341 | 30.8, 25.2, 22.2 | +54% [+43, +67] | 9.1% | 341 | 30.8, 25.2, 22.2, 22.4 | +49% [+38, +62] | +0.26 [+0.06, +0.41] | 0.3% |

## Offside

The static plan puts a non-passer offside who was onside at the actual positions in 10.5% of passes (358); 66.0% of those attackers are back onside after the reaction. Of the 405 passes where static plan backfires, 70 involve a new offside. Without these passes fixed-reach plan removes +58% beyond static plan.


### Real movement, default

Moved and detected defenders 19109 player instances, of which static plan and fixed-reach plan are more than 1.5 m apart 10206 player instances.

| Metric | Value |
|---|---|
| Actual position closer to fixed-reach plan | 54.2% [53.1, 55.3] |
| Control, keep running at the original velocity with no adjustment (a = c) | 57.0% |
| Control, uniform over the reachable disc | 52.0% |
| Control, actual displacements shuffled across players (200 times) | 53.4% [52.5, 54.1], share of shuffles at or above the actual value 1.0% |
| Control, adjustment from the previous second (placebo) | 54.3%, actual minus placebo -0.1 percentage points [-1.1, 1.0] |
| Position 0.3 s after release closer to fixed-reach plan | 54.4% [53.4, 55.4] |
| Position 0.5 s after release closer to fixed-reach plan | 54.2% [53.3, 55.1] |
| Passes with all players detected only | 54.2% [52.8, 55.8], uniform control 52.0% (4493 player instances) |
| Cosine difference fixed-reach plan minus static plan | 0.0018 [-0.0045, 0.0087] |
| Cosine difference, shuffle control | -0.0029 [-0.0121, 0.0057], share of shuffles at or above the actual value 20.5% |
| Cosine difference, previous-second placebo | 0.0082 [-0.0004, 0.0162] |
| Cosine difference, 0.3 s and 0.5 s after release | 0.0207 [0.0156, 0.0262], 0.0229 [0.0177, 0.0279] |
| Matches (of 20) where the share closer to fixed-reach plan exceeds the uniform control | 17 |
| fixed-reach plan relative to static plan, toward own goal and toward the ball (m, pairs more than 1.5 m apart) | 0.14 [0.08, 0.20], 0.46 [0.41, 0.51] |
| Actual adjustment toward own goal and toward the ball (m) | 0.08, 0.31 |

The interval for closer to fixed-reach plan and the interval for the same number in the robustness table are resampled separately, so the last digit can differ by 0.1.

Grouped by distance rank to the ball (exploratory)

| Group | Player instances | Closer to fixed-reach plan | Uniform control | Difference interval | Cosine difference | Cosine difference interval |
|---|---|---|---|---|---|---|
| Rank 1 | 1586 | 62.5% | 54.2% | [5.6, 10.8] | 0.0619 | [0.0439, 0.0834] |
| Rank 2-3 | 3789 | 51.2% | 50.7% | [-0.5, 1.6] | -0.0139 | [-0.0281, 0.0010] |
| Rank 4-6 | 4831 | 53.7% | 52.2% | [0.3, 2.8] | -0.0101 | [-0.0226, 0.0028] |

By defensive phase

| Phase | Player instances | Closer to fixed-reach plan | Uniform control | Cosine difference |
|---|---|---|---|---|
| low_block | 7785 | 54.1% | 52.0% | -0.0003 |
| defending_set_play | 807 | 53.5% | 50.9% | 0.0353 |
| chaotic | 545 | 55.2% | 52.6% | -0.0246 |
| defending_quick_break | 469 | 51.3% | 51.7% | -0.0187 |
| defending_transition | 334 | 57.9% | 52.7% | 0.0089 |
| medium_block | 218 | 53.7% | 51.3% | 0.0392 |
| defending_direct | 41 | 73.2% | 55.6% | 0.0857 |
| high_block | 7 | 28.6% | 40.2% | 0.0351 |

### Real movement, reaction-only plan in place of fixed-reach plan

Actual position closer to reaction-only plan than to static plan 51.2% [49.7, 52.7] (7035 player instances with the two more than 1.5 m apart); controls, keep running 52.4%, uniform over the disc 50.6%, shuffled 50.9%; cosine difference reaction-only plan minus static plan -0.0023 [-0.0098, 0.0056]. Like the fixed-reach plan version, this gives no support for real defenders adjusting towards either plan.

### Real movement, the robust plan against the static plan

Actual position closer to the robust plan than to static plan 49.0% [47.6, 50.4] (6724 player instances with the two more than 1.5 m apart); controls, keep running 48.4%, uniform over the disc 49.3%, shuffled 48.8%; cosine difference robust plan minus static plan -0.0065 [-0.0147, 0.0027].

## The main model's set-ups judged by every danger model variant

Staying put, the static plan and the robust plan as the main model placed them, not searched again, judged with each variant on the 341 passes of the variant runs (acup.variant_judge); base is the main model on the same passes.

| variant | static plan worse than staying put, 0.875 m | 3.5 m | real movement | robust plan worse, 0.875 m | 3.5 m | real movement | robust plan removes beyond the static plan, 3.5 m | real movement |
|---|---|---|---|---|---|---|---|---|
| base | 2.1% | 10.3% | 1.5% | 0.29% | 0.88% | 0.00% | +45% [+36, +55] | +11% [+8, +15] |
| choice_flat | 1.2% | 8.8% | 0.9% | 0.00% | 0.29% | 0.00% | +39% [+31, +47] | +10% [+6, +14] |
| choice_sharp | 7.0% | 12.9% | 4.1% | 2.05% | 2.05% | 2.05% | +48% [+37, +63] | +12% [+8, +17] |
| success_lane_mid_press | 3.8% | 12.3% | 1.8% | 0.29% | 0.88% | 0.59% | +52% [+41, +64] | +14% [+10, +19] |
| success_lane_trim | 2.9% | 11.7% | 1.8% | 0.59% | 2.93% | 0.88% | +47% [+36, +60] | +10% [+7, +15] |
| success_nolane | 13.5% | 23.2% | 11.7% | 10.56% | 14.66% | 10.85% | +39% [+26, +56] | +9% [+5, +13] |
| success_raw | 6.5% | 15.8% | 5.3% | 5.57% | 9.68% | 5.57% | +33% [+22, +46] | +7% [+3, +10] |
| success_shaw | 2.1% | 10.3% | 1.2% | 0.29% | 1.47% | 0.00% | +43% [+35, +53] | +12% [+8, +16] |
| threat_coarse | 3.2% | 12.3% | 1.5% | 1.17% | 2.64% | 0.88% | +40% [+30, +52] | +11% [+8, +15] |
| threat_goal | 8.2% | 16.1% | 7.6% | 5.87% | 6.74% | 4.99% | +40% [+29, +53] | +12% [+5, +21] |
| threat_interp | 1.2% | 9.4% | 0.9% | 0.29% | 1.47% | 0.29% | +40% [+31, +50] | +11% [+8, +16] |
| threat_smooth | 1.8% | 10.9% | 1.5% | 0.59% | 1.17% | 0.00% | +45% [+35, +55] | +11% [+8, +15] |

Over the 11 variants other than base the robust plan removes +33% (success_raw) to +52% (success_lane_mid_press) more danger than the static plan at 3.5 m. Under real movement it ends worse than staying put in at least 0.9 of the static plan's share of passes under 2 of them (success_nolane, success_raw).

## The spots DataBallPy suggests, held to the same tests

DataBallPy's frame optimisation with the set-up of its own tutorial moved the defenders the plans move on 341 passes (20 matches; acup.databallpy_run). It moved them 0.91 m at the median (42% under 0.5 m, at most 5.2 m). Every value below is the package's danger model, not DataBallPy's own objective, so a set-up can end worse than staying put here because the two objectives differ as well as because the attack reacts.

| Test | Staying put | Static plan | Robust plan | DataBallPy | Static plan worse | by a point | Robust plan worse | by a point | DataBallPy worse | by a point |
|---|---|---|---|---|---|---|---|---|---|---|
| attack still | 21.82 | 14.57 | 15.28 | 22.33 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 50.7% [45.4, 55.5] | 29.6% [25.0, 33.9] |
| real movement (test draws) | 21.32 | 15.67 | 15.04 | 21.80 | 1.5% [0.3, 2.8] | 0.6% [0.0, 1.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 51.9% [47.0, 56.3] | 27.9% [23.6, 31.8] |
| reaction within 0.875 m | 25.18 | 18.32 | 17.16 | 25.55 | 2.1% [0.9, 3.4] | 0.9% [0.0, 1.9] | 0.3% [0.0, 0.9] | 0.0% [0.0, 0.0] | 52.2% [47.3, 56.7] | 28.7% [23.5, 33.7] |
| reaction within 1.75 m | 27.88 | 21.32 | 19.57 | 28.28 | 4.7% [3.1, 6.1] | 3.2% [1.9, 4.5] | 0.9% [0.0, 1.9] | 0.0% [0.0, 0.0] | 55.4% [49.9, 60.6] | 30.5% [24.8, 35.2] |
| reaction within 2.5 m | 29.81 | 23.56 | 21.52 | 30.30 | 7.0% [4.7, 9.5] | 5.0% [3.0, 6.9] | 0.3% [0.0, 0.9] | 0.0% [0.0, 0.0] | 54.3% [49.1, 59.1] | 31.7% [27.0, 35.9] |
| reaction within 3.5 m | 32.93 | 26.84 | 24.11 | 33.38 | 10.3% [7.3, 13.3] | 6.2% [3.4, 9.0] | 0.9% [0.0, 1.9] | 0.0% [0.0, 0.0] | 52.5% [48.6, 56.0] | 32.0% [27.9, 35.7] |
| reaction within 5.25 m | 37.05 | 31.47 | 28.92 | 37.55 | 17.0% [13.6, 20.3] | 11.4% [8.3, 14.2] | 4.4% [2.7, 6.1] | 2.1% [0.7, 3.5] | 51.0% [47.0, 55.2] | 33.1% [29.9, 35.9] |

## A centre-back stepped up alone, in the real matches

Passes where a centre-back stood 1.5 to 12 m nearer the ball than the deepest outfield defender while an attacker stood within 1 m of that defender's line: 292 of 3407 passes, in 20 matches. Shot rate after them 16.4%, -4.0 points [-8.1, +0.5] against the other passes with the ball in the same of nine cells (acup.real_linebreak). Other thresholds: step1_level1 -4.0 [-7.9, -0.1] (452 passes); step2_level1 -3.9 [-8.2, +0.6] (194 passes); step1.5_level0.5 -6.3 [-10.8, -1.4] (143 passes); step1.5_level1.5 -1.2 [-5.2, +2.6] (454 passes).

## Real attackers and the model's reaction

Detected candidate receivers 11342 instances (model reaction at least 0.5 m). Their real displacement in the second before release (median 0.81 m) against the model's best reaction (median 3.40 m), both from the reach centre. Mean cosine +0.0245 [+0.0132, +0.0363], shuffled within matches -0.0015 [-0.0137, +0.0101]; 17 of 20 matches above the shuffle. The direction leans the model's way; the size is a small fraction of the model reaction, so the reaction is an upper bound on how far attackers move.

## Defenders at the edge of the lane term

The lane term leaves out the first 2 m from the ball. Distance of each moved defender from the ball (20,316 defender instances), and the reaction-only plan's gain over the static plan split by whether its nearest moved defender stands 2 to 2.5 m from the ball.

| Distance to the ball (m) | actual | static plan | fixed-reach plan | reaction-only plan |
|---|---|---|---|---|
| 0 to 1 | 164 | 46 | 49 | 49 |
| 1 to 1.5 | 336 | 96 | 106 | 73 |
| 1.5 to 2 | 555 | 424 | 621 | 558 |
| 2 to 2.5 | 663 | 914 | 1126 | 1228 |
| 2.5 to 3 | 646 | 639 | 748 | 731 |
| 3 to 4 | 1195 | 1233 | 1433 | 1441 |
| 4 to 6 | 2134 | 2405 | 2407 | 2311 |
| 6 to 10 | 4140 | 4349 | 3677 | 3808 |
| 10 to 30.5 | 10483 | 10178 | 10131 | 10099 |

The reaction-only plan removes +63% beyond static plan in the 1046 passes where its nearest moved defender stands 2 to 2.5 m from the ball, and +54% in the other 2361.

The robust plan puts 1,271 moved defenders 2 to 2.5 m from the ball; it removes +61% beyond static plan in the 1067 passes where its nearest moved defender stands there, and +51% in the other 2340.

## No offside tolerance

The model counts an attacker offside only beyond 0.2 m past the line. The stored spots judged again with no tolerance (not searched again; 3407 passes, acup.offside_tol), against the default.

| | Staying put | static plan | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond static plan | fixed-reach plan removes beyond static plan | static plan worse than staying put | fixed-reach plan worse | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|---|
| 0.2 m (default) | 30.90 | 25.46 | 22.06 | 22.37 | +57% | +63% | 11.9% | 0.23% | 0.68% |
| no tolerance | 30.82 | 25.40 | 22.24 | 22.53 | +53% [+49, +57] | +58% [+54, +63] | 11.8% | 0.73% | 1.00% |

At 0.875 m with no tolerance reaction-only plan removes +16% [+15, +17] beyond static plan. Staying put scores higher with no tolerance in 123 passes; in 33 of them the danger with the attack still rises too (a receiver who becomes offside leaves a pick-weighted average he was pulling down), in the rest the reaction changes.

The featured pass 1996435 8_828 with no tolerance, staying put 43.4, static plan 54.5, reaction-only plan 28.0 after the reaction within 0.875 m (default 43.4, 54.5, 28.0) and 55.3, 62.9, 35.3 within 3.5 m (default 55.7, 64.1, 35.6), attack still 38.7, 23.6, 26.6.

Another featured pass of the page 2010085 8_693 with no tolerance, staying put 21.6, static plan 34.5, reaction-only plan 10.7 after the reaction within 0.875 m (default 21.6, 35.1, 10.9) and 35.5, 35.6, 16.7 within 3.5 m (default 35.5, 36.2, 16.7), attack still 15.6, 4.3, 7.6.

Another featured pass of the page 1959846 8_835 with no tolerance, staying put 34.2, static plan 43.0, reaction-only plan 28.3 after the reaction within 0.875 m (default 34.2, 43.0, 28.3) and 42.9, 46.7, 36.4 within 3.5 m (default 42.9, 46.7, 36.7), attack still 30.2, 19.3, 22.4.

## Two set-ups the package did not search

Every moved defender at the centre of his reachable disc (carry on, mean move 1.1 m), or 2 m towards the nearest reacting receiver inside his disc (mark, 1.9 m), judged like the plans (3407 passes, acup.naive_setups).

| Reach of the reaction | Staying put | Carry on | Mark | static plan | reaction-only plan | Carry on worse than staying put | Mark worse | static plan worse | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|---|
| attack still | 20.51 | 21.48 | 19.68 | 13.78 | 14.49 | 62.8% | 37.7% | 0.0% | 0.3% |
| 0.875 m | 23.75 | 24.93 | 23.12 | 17.58 | 16.54 | 64.3% | 41.4% | 3.6% | 0.0% |
| 3.5 m | 30.90 | 32.51 | 30.79 | 25.46 | 22.37 | 65.9% | 46.9% | 11.9% | 0.7% |

## A coach's rule, block the pass to the most dangerous receiver

The defender nearest to the line from the ball to the most dangerous receiver (the largest share of the danger at the actual positions) steps onto the counted stretch of that line, inside his reachable disc, the same reach the plans have; lane_block2 does the same for the two most dangerous receivers, one defender each (3407 passes, acup.lane_block). The moved defender travels 2.1 m on average and ends on the line in 57.9% of passes.

| Reach of the reaction | Staying put | Lane block | Two lanes | static plan | fixed-reach plan | reaction-only plan | Lane block worse | worse by a point | Two lanes worse | worse by a point | static plan worse | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attack still | 20.51 | 19.45 | 18.42 | 13.78 | 15.65 | 14.49 | 36.8% | 24.6% | 29.6% | 20.7% | 0.0% | 0.26% |
| 0.875 m | 23.75 | 22.99 | 22.11 | 17.58 | 17.76 | 16.54 | 41.4% | 27.3% | 35.6% | 25.5% | 3.6% | 0.03% |
| 1.75 m | 26.25 | 25.69 | 24.84 | 20.29 | 19.38 | 18.44 | 42.9% | 29.6% | 37.2% | 27.4% | 5.7% | 0.18% |
| 2.5 m | 28.27 | 27.84 | 27.02 | 22.57 | 20.56 | 20.28 | 44.2% | 30.6% | 38.3% | 28.9% | 8.2% | 0.15% |
| 3.5 m | 30.90 | 30.51 | 29.79 | 25.46 | 22.06 | 22.37 | 44.9% | 30.7% | 39.8% | 30.1% | 11.9% | 0.68% |
| 5.25 m | 35.01 | 34.68 | 33.99 | 30.15 | 26.81 | 27.25 | 46.0% | 30.3% | 40.6% | 31.8% | 18.6% | 4.61% |

## A drop-back rule, every moved defender a step nearer his goal

Every moved defender goes from the centre of his reachable disc 0.75, 1.5, 3 m straight towards the centre of the goal his team defends, inside his disc; 1.5 m is the main rule, fixed with the other two before the run (3407 passes, acup.naive_setups --drop). The main rule moves a defender 1.7 m on average, 1.3 m nearer his goal line.

| Reach of the reaction | Staying put | Drop 0.75 m | Drop 1.5 m | Drop 3 m | static plan | reaction-only plan | robust plan | Drop 0.75 m worse | Drop 1.5 m worse | Drop 3 m worse | static plan worse | reaction-only plan worse | robust plan worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attack still | 20.51 | 21.40 | 21.39 | 21.46 | 13.78 | 14.49 | 14.40 | 61.7% | 59.8% | 58.7% | 0.0% | 0.26% | 0.38% |
| 0.875 m | 23.75 | 24.72 | 24.63 | 24.59 | 17.58 | 16.54 | 16.32 | 62.4% | 60.2% | 57.5% | 3.6% | 0.03% | 0.09% |
| 3.5 m | 30.90 | 32.25 | 32.10 | 31.98 | 25.46 | 22.37 | 22.51 | 63.4% | 60.9% | 57.5% | 11.9% | 0.68% | 0.85% |
| real movement | 20.13 | 21.19 | 21.19 | 21.32 | 14.88 | 14.61 | 14.27 | 64.1% | 63.0% | 61.3% | 1.2% | 0.12% | 0.00% |

The last row holds the receivers to their real movement instead of a reply, each at the centre of his run plus a real deviation from the other passes of the same match, the 20 test draws of acup.expected_plan, the same draws as every other real-movement number here.

## Real defenders against the reply-aware advice (pre-registered, H7, H8 and H9)

Does a real defence that stands further from the reply-aware advice concede a shot more often? d_RA is the mean distance from the real positions of the defenders the camera saw to their reply-aware spots, the outcome SkillCorner's lead_to_shot. M1 is a logit on d_RA, the ball's zone (nine cells) and the number of defenders, M2 adds the distances to the static advice and to where the runs were going. P1 asks M2's d_RA coefficient to be above 0 with its interval from resampling the 20 matches (2000 times) above 0, P2 asks M1's to beat 95% of 200 fake policies that shuffle the advice within each match (acup.real_moments_test, rules in docs/preregistrations.md). H7 takes the moved defenders at the release and the robust plan's spots, H8 every second of a possession with each of the six defenders nearest the ball advised alone, H9 the same moments with the six solved together, first on 2 m grids, then at the resolution of results/engine.

| Check | Sample | Shot rate | Mean d_RA (m) | M1 d_RA | M2 d_RA | Fake policies, 95th percentile | p | P1 | P2 | Passed |
|---|---|---|---|---|---|---|---|---|---|---|
| H7, at the release | 3,363 passes | 17.5% | 2.88 | +0.020 [-0.169, 0.194] | -0.003 [-0.268, 0.283] | +0.123 | 0.338 | no | no | no |
| H8, every second of a possession | 7,752 moments | 22.1% | 2.74 | +0.266 [0.117, 0.410] | +0.235 [0.073, 0.400] | +0.198 | 0.005 | yes | yes | yes |
| H9, every second, the joint plan on 2 m grids | 7,752 moments | 22.1% | 2.40 | +0.210 [0.067, 0.361] | +0.154 [0.010, 0.299] | +0.229 | 0.109 | yes | no | no |
| H9, every second, the joint plan at full resolution | 7,752 moments | 22.1% | 2.84 | +0.281 [0.178, 0.398] | +0.201 [0.066, 0.335] | +0.195 | 0.005 | yes | yes | yes |

Around H8, none of it part of the verdict.

- Without the ball's zone, M1's d_RA coefficient is +0.085 [-0.065, 0.223] and M2's +0.112 [-0.055, 0.262].
- On the first tested moment of each possession only (3,478 moments), M1 gives +0.366 (standard error 0.102) and M2 +0.374 (0.126).
- Leaving out one match at a time, M1's coefficient ranges from +0.231 to +0.317 and M2's from +0.192 to +0.292.
- By quartile of d_RA (edges 2.47, 2.75, 3.03 m), the share of moments whose possession ends in a shot is 22.8%, 20.7%, 21.1%, 23.9%, not rising steadily.
- In M2 the static advice's coefficient is +0.050 [-0.113, 0.219], and d_RA's minus it +0.185 [-0.105, 0.469], so the data do not tell the two kinds of advice apart.
- The secondary label, the ball in the penalty area under the attack's control within 3 s, gives M2 +0.209 [0.052, 0.371].


## A judge learned from real outcomes (pre-registered, H10)

A gradient-boosted model of lead_to_shot from player and ball positions only, on every second of possession in the 20 matches, each prediction from the model fitted without that match (acup.learned_judge, rules in docs/preregistrations.md). Gate 1 asks it to rank shots better than the same model on the ball alone, on attacking-third moments; gate 2 scores the stored set-ups of every pass with the model that did not see its match.

| Moments | n | AUC, positions | AUC, ball only | Difference |
|---|---|---|---|---|
| attacking third | 7,938 | 0.713 [0.683, 0.744] | 0.696 [0.671, 0.722] | +0.018 [0.001, 0.033] |
| whole pitch | 31,465 | 0.853 [0.841, 0.865] | 0.830 [0.817, 0.844] | +0.024 [0.017, 0.030] |

Gate 1 passed.

| Set-up | Learned danger, attack still | after the stored reply within 3.5 m | worse than staying put after the reply |
|---|---|---|---|
| staying put | 19.3% | 19.5% | |
| static plan | 17.7% | 18.3% | 44.3% |
| fixed-reach plan | 17.6% | 17.8% | 40.2% |
| robust plan | 17.4% | 17.6% | 39.8% |

Over the 3,407 passes, fixed-reach plan minus static plan after the reply is -0.0056 [-0.0086, -0.0029], and fixed-reach plan's share worse than staying put minus static plan's is -4.1 points [-6.1, -2.1]; gate 2 passed. The reply is the one the hand-built model chose, stored with the plans, not a reply searched under the learned model.

H11 scores the robust plan after the solver's own reply to its spots, the reply rule of the stored replies of staying put and static plan. B minus static plan after the reply is -0.0073 [-0.0096, -0.0049], and B's share worse than staying put minus static plan's is -4.5 points [-6.1, -2.8]; H11 passed. With the larger of the two replies for B, not part of the verdict, -0.0082 [-0.0105, -0.0059] and -5.5 points [-7.0, -3.9]. The stored value at 3.5 m is recomputed at the stored spots within 7.2e-16.

## Moved defenders standing still

The stored static plan, fixed-reach plan and reaction-only plan spots judged again with the velocity of every moved defender set to zero, not searched again (682 passes, acup.moved_v0).

| Reach of the reaction | Staying put | static plan | static plan, standing | fixed-reach plan | fixed-reach plan, standing | reaction-only plan | reaction-only plan, standing | reaction-only plan removes beyond static plan | standing |
|---|---|---|---|---|---|---|---|---|---|
| attack still | 20.94 | 14.15 | 14.55 | 16.05 | 16.21 | 14.94 | 15.29 | -12% [-13, -10] | -12% [-13, -10] |
| 0.875 m | 24.36 | 18.15 | 18.39 | 18.15 | 18.39 | 16.96 | 17.45 | +19% [+14, +24] | +16% [+12, +20] |
| 1.75 m | 26.98 | 20.97 | 21.22 | 19.92 | 20.33 | 18.96 | 19.59 | +33% [+26, +43] | +28% [+22, +37] |
| 2.5 m | 29.03 | 23.30 | 23.58 | 21.12 | 21.75 | 20.87 | 21.57 | +42% [+35, +52] | +37% [+30, +46] |
| 3.5 m | 31.69 | 26.25 | 26.58 | 22.64 | 23.56 | 23.00 | 23.80 | +60% [+50, +74] | +54% [+45, +68] |
| 5.25 m | 36.01 | 31.11 | 31.46 | 27.41 | 27.97 | 27.96 | 28.42 | +64% [+53, +80] | +67% [+55, +83] |

Passes ending worse than staying put (%), at all and by a point or more, with the velocity kept and set to zero (standing).

| Reach of the reaction | static plan worse | standing | static plan by 1 pt | standing | fixed-reach plan worse | standing | fixed-reach plan by 1 pt | standing | reaction-only plan worse | standing | reaction-only plan by 1 pt | standing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attack still | 0.00% | 0.15% | 0.00% | 0.00% | 3.52% | 3.96% | 0.88% | 1.17% | 0.59% | 0.59% | 0.15% | 0.15% |
| 0.875 m | 3.81% | 4.11% | 2.20% | 2.20% | 1.32% | 2.35% | 0.15% | 0.44% | 0.00% | 0.29% | 0.00% | 0.29% |
| 1.75 m | 6.45% | 7.48% | 4.25% | 4.99% | 0.59% | 2.35% | 0.15% | 0.44% | 0.29% | 0.88% | 0.00% | 0.15% |
| 2.5 m | 9.53% | 11.14% | 6.16% | 6.45% | 0.44% | 1.61% | 0.00% | 0.44% | 0.15% | 1.03% | 0.15% | 0.29% |
| 3.5 m | 12.17% | 13.93% | 8.80% | 9.09% | 0.15% | 1.91% | 0.15% | 0.88% | 0.59% | 2.49% | 0.15% | 0.29% |
| 5.25 m | 17.60% | 19.79% | 12.17% | 14.22% | 1.03% | 4.11% | 0.73% | 2.05% | 3.08% | 5.43% | 1.03% | 2.93% |

### Moved defenders standing still, searched again

On the same 682 passes the static plan, the plan made for real movement (E) and the robust plan (lam 0.5) were searched again with every moved defender standing still at his new spot (his own velocity back only on his own spot), from the same starts and with the same grids and draws, and judged with the same rule (acup.moved_v0_search). "Stored" is the stored spots judged with that rule. A change is the new search minus the stored spots on the same passes, in points, with its interval over the same match resamples.

| Reading | Staying put (danger, %) | static plan worse, stored | static plan worse, searched again | change | robust plan worse, stored | robust plan worse, searched again | change | E worse, searched again | robust plan beyond static plan, stored | searched again |
|---|---|---|---|---|---|---|---|---|---|---|
| reaction within 0.875 m | 24.4 | 4.11% | 3.96% | -0.15 [-1.13, +0.90] | 0.29% | 0.00% | -0.29 [-0.74, +0.00] | 0.88% | +18.7% [+14.6, +23.3] | +23.3% [+19.6, +27.3] |
| reaction within 3.5 m | 31.7 | 13.93% | 12.90% | -1.03 [-2.72, +0.72] | 2.64% | 1.47% | -1.17 [-2.28, -0.15] | 6.01% | +52.2% [+43.0, +64.6] | +58.0% [+48.5, +69.7] |
| real movement (test draws) | 20.6 | 2.05% | 1.32% | -0.73 [-1.42, +0.00] | 0.29% | 0.00% | -0.29 [-0.71, +0.00] | 0.00% | +11.3% [+8.3, +14.9] | +13.6% [+11.0, +16.2] |

Of the 4,057 defenders the plans may move, the share each plan leaves where he stood, among those running at release and the slower ones.

| Speed at release | defenders | static plan, stored | static plan, searched again | E, searched again | robust plan, stored | robust plan, searched again |
|---|---|---|---|---|---|---|
| 2 m/s or more | 2,550 | 0.27% | 5.33% | 2.71% | 0.08% | 1.92% |
| under 2 m/s | 1,507 | 0.13% | 0.93% | 0.86% | 0.46% | 0.73% |
| 4 m/s or more | 943 | 0.42% | 6.57% | 3.39% | 0.00% | 2.44% |
| under 4 m/s | 3,114 | 0.16% | 2.83% | 1.61% | 0.29% | 1.19% |

## Placement error

Every moved defender's spot moved at random within 0.5 m, 3 draws per pass and plan, one pass in 5 (682 passes, acup.jitter).

| Reach of the reaction | Staying put | static plan exact | static plan moved | reaction-only plan exact | reaction-only plan moved | reaction-only plan removes beyond static plan, exact | moved | static plan worse, exact | moved | reaction-only plan worse, exact | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.875 m | 24.36 | 18.15 | 18.46 | 16.96 | 17.34 | +19% | +19% | 3.8% | 5.1% | 0.0% | 0.1% |
| 3.5 m | 31.69 | 26.25 | 26.51 | 23.00 | 23.58 | +60% | +56% | 12.2% | 13.4% | 0.6% | 0.7% |

## The plans against real movement, no search

Each reacting receiver at the centre of his run plus a real deviation drawn from the receivers of the other passes of the same match (20 draws per pass, 3407 passes, acup.real_moves); nothing is searched. The check row puts every receiver at his own position and gives the danger with the attack still. Worse than staying put is read on the mean of the draws of each pass, and on single draws.

| | Staying put | static plan | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond static plan | fixed-reach plan removes beyond static plan | static plan worse | fixed-reach plan worse | reaction-only plan worse | static plan worse by a point | reaction-only plan worse by a point | static plan worse, single draws | reaction-only plan worse, single draws |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real deviations, shuffled within the match | 20.13 | 14.88 | 15.49 | 14.61 | +5% [+4, +6] | -12% [-13, -10] | 1.23% | 2.00% | 0.12% | 0.50% | 0.03% | 2.97% | 1.01% |
| own positions (check) | 20.51 | 13.78 | 15.65 | 14.49 | -11% [-11, -10] | -28% [-29, -27] | 0.00% | 2.82% | 0.26% | 0.00% | 0.03% |  |  |

## A static plan that does not peek, against real movement

S_c is the static search with the reacting receivers at the centres of their runs, where their state one second before release was taking them, everyone else as recorded (acup.real_moves_centre, 3407 passes, the same 20 draws per pass as above). Its spots are 1.2 m from static plan on average.

| | Staying put | static plan | S_c | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond S_c | reaction-only plan minus S_c (points) | S_c removes beyond static plan | static plan worse | S_c worse | reaction-only plan worse | S_c worse, single draws | reaction-only plan worse, single draws |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real deviations, shuffled within the match | 20.13 | 14.88 | 14.48 | 15.49 | 14.61 | -2.2% [-2.9, -1.5] | +0.12 [+0.08, +0.16] | +7.6% [+6.5, +9.0] | 1.23% | 0.56% | 0.12% | 2.02% | 1.01% |
| attack still, real positions | 20.51 | 13.78 | 14.90 | 15.65 | 14.49 | +7.2% [+5.5, +9.0] | -0.40 [-0.50, -0.31] | -16.6% [-18.0, -15.3] | 0.00% | 3.05% | 0.26% |  |  |

Under the draws reaction-only plan's mean is below S_c's in 1 of 20 matches.

## Our receiver values against SkillCorner's passing options

Each SkillCorner passing option of an analysed pass paired with our row for the same player at the release frame (acup.sc_agree), 9,777 pairs on 3,341 passes. A served option's values are at the pass (100.0% at our frame); an unserved one's at SkillCorner's own passing moment, within 5 frames of ours for 66.4% of all pairs. Spearman over all pairs; Kendall's tau-b of the two orderings within a pass (three options or more, mean over matches); the share of those passes where both rank the same option first (chance in brackets); the Spearman given the receiver's place (each rank minus its mean over the 40 nearest pairs in place and distance from the ball), and given the pass (the 40 nearest pairs in the ball's place and the receiver's). Our threat depends on the place alone, so its last two columns show how much place each leaves in.

| Pairs | Measure | n | Spearman | Within a pass, tau | Same first option | Given distance | Given the place | Given the pass |
|---|---|---|---|---|---|---|---|---|
| all | our p, xpass_completion | 9,777 | 0.72 [0.70, 0.73] | 0.49 [0.47, 0.51] | 62.1% (28.1%) | 0.71 | 0.47 [0.45, 0.49] | 0.45 [0.43, 0.47] |
| all | our V, xthreat | 9,777 | 0.82 [0.80, 0.84] | 0.67 [0.65, 0.70] | 69.8% (28.1%) | 0.82 | 0.02 [0.00, 0.04] | 0.05 [0.03, 0.08] |
| all | our w, passing_option_score | 9,777 | 0.46 [0.45, 0.47] | 0.32 [0.30, 0.34] | 51.7% (28.1%) | 0.34 | 0.32 [0.31, 0.33] | 0.32 [0.30, 0.33] |
| within 5 frames | our p, xpass_completion | 6,494 | 0.75 [0.73, 0.76] | 0.43 [0.37, 0.50] | 62.5% (31.4%) | 0.74 | 0.53 [0.51, 0.54] | 0.53 [0.51, 0.54] |
| within 5 frames | our V, xthreat | 6,494 | 0.81 [0.79, 0.83] | 0.63 [0.59, 0.67] | 70.1% (31.4%) | 0.80 | 0.03 [0.00, 0.06] | 0.06 [0.02, 0.09] |
| within 5 frames | our w, passing_option_score | 6,494 | 0.51 [0.49, 0.53] | 0.37 [0.33, 0.41] | 56.2% (31.4%) | 0.39 | 0.37 [0.35, 0.39] | 0.37 [0.35, 0.40] |
| unserved, within that | our p, xpass_completion | 3,194 | 0.70 [0.68, 0.73] | 0.47 [0.35, 0.58] | 64.0% (30.6%) | 0.70 | 0.43 [0.39, 0.47] | 0.45 [0.42, 0.49] |
| unserved, within that | our V, xthreat | 3,194 | 0.81 [0.78, 0.83] | 0.62 [0.55, 0.69] | 63.4% (30.6%) | 0.80 | 0.02 [-0.02, 0.06] | 0.05 [0.01, 0.10] |
| unserved, within that | our w, passing_option_score | 3,194 | 0.35 [0.31, 0.37] | 0.33 [0.25, 0.41] | 50.9% (30.6%) | 0.22 | 0.21 [0.18, 0.24] | 0.21 [0.18, 0.25] |

## How the plans move defenders, by position

Every moved defender of every pass (20,316), his position from SkillCorner's role for the match (acup.roles). Metres, static plan and robust plan side by side: how far he moves, the part of that move towards his own goal line, towards the ball and towards the nearer touchline, and how much nearer (negative) he ends to the line from the ball to the main threat than where he stood; the last column is the robust plan's spot against the static plan's for the same defender, with the interval over matches.

| Position | n | Move | Towards own goal | Towards the ball | Towards the touchline | To the main threat's line | Robust minus static, to that line |
|---|---|---|---|---|---|---|---|
| Centre-back | 4,380 | 2.97, 2.99 | -1.75, -1.75 | +0.60, +0.88 | -0.24, -0.03 | -0.83, -0.96 | -0.12 [-0.16, -0.08] |
| Full-back | 3,413 | 2.93, 2.88 | -1.02, -0.99 | +0.65, +0.85 | -0.22, -0.04 | -0.72, -0.80 | -0.08 [-0.12, -0.04] |
| Defensive midfielder | 1,914 | 2.77, 2.77 | -0.23, -0.26 | +0.04, +0.35 | -0.20, +0.00 | -0.12, -0.33 | -0.21 [-0.27, -0.13] |
| Wide midfielder | 4,245 | 2.74, 2.76 | -0.09, -0.12 | +0.10, +0.40 | -0.11, +0.04 | -0.24, -0.42 | -0.18 [-0.24, -0.13] |
| Attacking midfielder | 812 | 2.84, 2.91 | +0.47, +0.51 | +0.35, +0.48 | -0.20, -0.25 | -0.36, -0.50 | -0.15 [-0.28, -0.02] |
| Wide attacker | 3,145 | 2.87, 2.86 | +0.42, +0.38 | +0.25, +0.49 | -0.15, -0.11 | -0.24, -0.43 | -0.19 [-0.24, -0.14] |
| Centre-forward | 2,407 | 3.05, 3.13 | +1.05, +1.24 | +0.51, +0.71 | -0.20, -0.18 | -0.60, -0.77 | -0.18 [-0.24, -0.10] |
| All | 20,316 | 2.89, 2.90 | -0.38, -0.37 | +0.38, +0.63 | -0.18, -0.05 | -0.48, -0.64 | -0.15 [-0.17, -0.13] |

## In the real matches, the main threat's lane at the release and the shots that followed

Defined before looking at the outcome (acup.real_lane). For each of 3,407 passes, how far the nearest outfield defender stood from the line from the ball to where the main threat's run was taking him, with the model's lane function (2 m left out at each end, capped at 4 m) and with no end left out. Shot after the pass (lead_to_shot), exposed passes against the others in the same of nine cells of the ball's place, weighted to the exposed passes' cells, with the interval over matches. Borne out only if the three thresholds point the same way and no interval holds 0.

| Lane | Open by at least | Passes | Shot rate | Others | Difference, same cell (points) |
|---|---|---|---|---|---|
| model's lane | 1 m | 2,706 | 17.0% | 19.0% | +1.7 [-2.2, +5.6] |
| model's lane | 2 m | 1,775 | 16.7% | 18.3% | +0.2 [-2.8, +3.4] |
| model's lane | 3 m | 1,078 | 15.9% | 18.2% | -1.3 [-4.4, +1.9] |
| no end left out | 1 m | 2,307 | 17.1% | 18.2% | +1.9 [-1.4, +5.6] |
| no end left out | 2 m | 1,201 | 15.8% | 18.3% | +0.2 [-2.2, +2.6] |
| no end left out | 3 m | 490 | 14.3% | 18.0% | -0.3 [-3.6, +2.6] |

The rule fixed beforehand is not met for the model's lane and not met with no end left out. Logistic models of the shot with each match left out, AUC 0.649 with the ball's cell alone, 0.647 with the model's lane added and 0.650 with the untrimmed one.

## The lane term in the real passes

Every attacking-third pass (3,418), the nearest defender's distance to the line of the pass with 2 m left out at each end and capped at 4 m, the success model's own lane feature (acup.lane_rule). Real success of passes with a defender on the line against passes whose line is open (the cap), inside tenths of the success predicted without the lane term, each match left out of the fit that predicts it, with the interval over matches (2,000 resamples, seed 7).

| Line taken within | Tenths weighted by | On the line | Open | Success on the line | Success open | Open minus on the line, same tenth (points) | Tenths where on the line is lower |
|---|---|---|---|---|---|---|---|
| 1 m | on-the-line passes | 660 | 782 | 48.8% | 93.1% | +37.3 [+26.8, +46.1] | 10 of 10 |
| 0.5 m | on-the-line passes | 304 | 782 | 45.1% | 93.1% | +40.2 [+28.2, +50.9] | 10 of 10 |
| 1.5 m | on-the-line passes | 1,033 | 782 | 55.4% | 93.1% | +31.2 [+22.4, +38.5] | 10 of 10 |
| 1 m | harmonic mean of the two counts | 660 | 782 | 48.8% | 93.1% | +26.9 [+20.2, +34.2] | 10 of 10 |

The model's own reading, with each match left out and the control grid fixed at the full fit's set (31), predicts the same passes at 64.0% with the line taken at 0.5 m and 91.0% with it open, 27.1 points apart; the lane coefficient is 0.54 to 0.57 per metre over the 20 fits. Defenders do not stand at random, so these are associations, not the effect of moving a defender onto the line.

## Two tests the plans were not built for

The stored spots judged again, nothing searched (acup.out_of_sample).

Real movement with each receiver's deviation drawn from the other 19 matches instead of his own match, the same seeds and 20 draws per pass (3407 passes). The own-match row is the published test recomputed from the stored spots.

| Pool | Staying put | static plan | S_c | E | B | static plan worse | S_c worse | E worse | B worse | static plan worse, single draws | S_c worse, single draws | B worse, single draws | B minus S_c (points) | B removes beyond S_c | Matches B below S_c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own match | 20.13 | 14.88 | 14.48 | 14.08 | 14.27 | 1.23% | 0.56% | 0.00% | 0.00% |  |  |  | -0.22 [-0.26, -0.18] | +3.8% [+3.1, +4.5] | 20 of 20 |
| other 19 matches | 20.16 | 14.89 | 14.49 | 14.09 | 14.27 | 1.23% | 0.47% | 0.00% | 0.03% | 2.93% | 1.94% | 0.51% | -0.22 [-0.25, -0.18] | +3.8% [+3.3, +4.3] | 20 of 20 |

The reaction with each receiver's disc centred where he stood at release instead of where his run was taking him, judged as everywhere (3407 passes); the run-centre rows are the published values on the same passes.

| Radius | Disc centre | Staying put | static plan | B | static plan worse | B worse | static plan worse by a point | B worse by a point | B removes beyond static plan | B minus static plan (points) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.875 m | run | 23.75 | 17.58 | 16.32 | 3.58% | 0.09% | 1.94% | 0.03% | +20.5% [+18.9, +22.3] | -1.26 |
| 0.875 m | release | 23.72 | 17.11 | 16.68 | 2.03% | 0.32% | 1.26% | 0.06% | +6.6% [+5.3, +8.0] | -0.43 |
| 1.75 m | run | 26.25 | 20.29 | 18.34 | 5.72% | 0.23% | 3.43% | 0.00% | +32.7% [+30.4, +35.1] | -1.95 |
| 1.75 m | release | 26.43 | 20.18 | 18.96 | 4.40% | 0.62% | 2.47% | 0.09% | +19.6% [+17.9, +21.0] | -1.22 |

## A plan made for real movement

E is the static plan's search with the objective changed to the mean danger over 20 draws of real movement (planning draws apart from the test draws), from three starts (3407 passes, acup.expected_plan). Test draws:

| Staying put | static plan | S_c | fixed-reach plan | reaction-only plan | E | E removes beyond S_c | reaction-only plan removes beyond S_c | reaction-only plan minus E (points) | static plan worse | S_c worse | reaction-only plan worse | E worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20.13 | 14.88 | 14.48 | 15.49 | 14.61 | 14.08 | +7.2% [+6.5, +7.8] | -2.2% [-2.9, -1.5] | +0.53 [+0.49, +0.57] | 1.23% | 0.56% | 0.12% | 0.00% |

The same plans after the reaction (judged as everywhere):

| Reach of the reaction | Staying put | static plan | S_c | fixed-reach plan | reaction-only plan | E | static plan worse | S_c worse | reaction-only plan worse | E worse | E worse by a point |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.875 m | 23.75 | 17.58 | 17.38 | 17.76 | 16.54 | 16.53 | 3.6% | 3.8% | 0.03% | 0.5% | 0.1% |
| 1.75 m | 26.25 | 20.29 | 20.12 | 19.38 | 18.44 | 19.06 | 5.7% | 6.0% | 0.18% | 1.5% | 0.6% |
| 2.5 m | 28.27 | 22.57 | 22.51 | 20.56 | 20.28 | 21.30 | 8.2% | 8.0% | 0.15% | 2.9% | 1.5% |
| 3.5 m | 30.90 | 25.46 | 25.54 | 22.06 | 22.37 | 24.17 | 11.9% | 12.0% | 0.68% | 5.3% | 3.0% |
| 5.25 m | 35.01 | 30.15 | 30.38 | 26.81 | 27.25 | 28.91 | 18.6% | 19.4% | 4.61% | 12.4% | 8.0% |

## The reaction-only search started again from its own spots

On 30 passes of the one-in-five sample the reaction-only plan's search, started from its stored spots with its own objective, moved the defenders in 2; the objective fell by 0.067 points on average and by 1.96 at most; after the reaction within 3.5 m the passes that moved changed by -0.02, -1.28 points (acup.robust_restart). A small sample.

## Plans between the plan made for real movement and the reaction-only plan (lam 0.5 is the robust plan)

lam times the mean danger over the planning draws of real movement plus (1 - lam) times the mean danger after the solver's reactions within 0.875, 1.75 and 3.5 m, searched like the reaction-only plan from the best of three set-ups (where they stood, reaction-only plan, E), one search per lam (E itself had three searches) (acup.blend_plan).

| lam | Passes | Test draws, blend | reaction-only plan | E | S_c | Blend worse than staying put (draws) | After the reaction within 3.5 m, blend | reaction-only plan | E | S_c | Blend worse (3.5 m) | by a point |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 3407 | 14.43 | 14.61 | 14.08 | 14.48 | 0.09% | 22.32 | 22.37 | 24.17 | 25.54 | 0.53% | 0.12% |
| 0.5 | 3407 | 14.27 | 14.61 | 14.08 | 14.48 | 0.00% | 22.51 | 22.37 | 24.17 | 25.54 | 0.85% | 0.23% |
| 0.75 | 682 | 14.56 | 15.04 | 14.52 | 14.91 | 0.00% | 23.70 | 23.00 | 24.88 | 26.13 | 1.17% | 0.73% |

Weighted by how far real receivers change course (as the radius table), lam 0.25: mean danger stay 23.72, static plan 17.48, S_c 17.59, reaction-only plan 16.62, E 16.76, B 16.51; worse than staying put static plan 3.41% (1.95% by a point), S_c 4.25% (2.54% by a point), reaction-only plan 0.13% (0.01% by a point), E 0.85% (0.33% by a point), B 0.17% (0.03% by a point).
Weighted by how far real receivers change course (as the radius table), lam 0.5: mean danger stay 23.72, static plan 17.48, S_c 17.59, reaction-only plan 16.62, E 16.76, B 16.46; worse than staying put static plan 3.41% (1.95% by a point), S_c 4.25% (2.54% by a point), reaction-only plan 0.13% (0.01% by a point), E 0.85% (0.33% by a point), B 0.20% (0.05% by a point).
Weighted by how far real receivers change course (as the radius table), lam 0.75: mean danger stay 24.31, static plan 18.03, S_c 18.02, reaction-only plan 17.07, E 17.23, B 16.93; worse than staying put static plan 3.70% (2.29% by a point), S_c 4.28% (2.36% by a point), reaction-only plan 0.21% (0.04% by a point), E 1.01% (0.47% by a point), B 0.31% (0.05% by a point).

## Players almost on top of each other

The model treats players as points. Share of passes where two reacting receivers end within 1 m of each other after the reaction within 3.5 m (the larger of the two reactions), and where two moved defenders stand within 1 m of each other (3407 passes, acup.overlap).

| | Staying put | static plan | fixed-reach plan | reaction-only plan |
|---|---|---|---|---|
| two receivers within 1 m after the reaction | 9.3% (317) | 6.7% (228) | 6.5% (221) | 5.5% (188) |
| two moved defenders within 1 m | 0.9% (30) | 7.6% (258) | 10.9% (372) | 9.6% (328) |

## The order of the receivers in the reaction

Every order of the reacting receivers (up to 24) for both reaction searches, the highest kept, one pass in 5 (682 passes, acup.reply_orders).

| Reaction | Staying put | static plan | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond static plan | fixed-reach plan removes beyond static plan | static plan worse than staying put | fixed-reach plan worse | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|---|
| scene order (stored) | 31.69 | 26.25 | 22.64 | 23.00 | +60% | +66% | 12.2% | 0.15% | 0.59% |
| best of all orders | 31.71 | 26.28 | 22.73 | 23.07 | +59% | +65% | 12.0% | 0.15% | 0.59% |

Passes where another order finds a higher reaction, staying put 125 (18.3%, mean 0.02 points, at most 1.8); static plan 135 (19.8%, mean 0.03 points, at most 8.9); fixed-reach plan 198 (29.0%, mean 0.09 points, at most 10.1); reaction-only plan 161 (23.6%, mean 0.07 points, at most 4.8).

The robust plan (lam 0.5) on the same 682 passes, every order of its reacting receivers, next to staying put and static plan.

| Reaction | Staying put | static plan | Robust | Robust removes beyond static plan | static plan worse than staying put | Robust worse |
|---|---|---|---|---|---|---|
| scene order (stored) | 31.69 | 26.25 | 23.15 | +57% | 12.2% | 0.73% |
| best of all orders | 31.71 | 26.28 | 23.22 | +56% | 12.0% | 0.73% |

Passes where another order finds a higher reaction to the robust plan, 153 (22.4%, mean 0.07 points, at most 9.2; 12 by more than a point).

The same on every pass (3407 passes, acup.reply_orders --every 1).

| Reaction | Staying put | static plan | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond static plan | fixed-reach plan removes beyond static plan | static plan worse than staying put | fixed-reach plan worse | reaction-only plan worse |
|---|---|---|---|---|---|---|---|---|---|
| scene order (stored) | 30.90 | 25.46 | 22.06 | 22.37 | +57% | +63% | 11.9% | 0.23% | 0.68% |
| best of all orders | 30.92 | 25.49 | 22.17 | 22.46 | +56% | +61% | 11.9% | 0.32% | 0.76% |

Passes where another order finds a higher reaction, staying put 606 (17.8%, mean 0.02 points, at most 2.5); static plan 650 (19.1%, mean 0.03 points, at most 19.4); fixed-reach plan 929 (27.3%, mean 0.11 points, at most 23.9); reaction-only plan 753 (22.1%, mean 0.08 points, at most 23.5).

The robust plan on every pass (3407 passes).

| Reaction | Staying put | static plan | Robust | Robust removes beyond static plan | static plan worse than staying put | Robust worse |
|---|---|---|---|---|---|---|
| scene order (stored) | 30.90 | 25.46 | 22.51 | +54% | 11.9% | 0.85% |
| best of all orders | 30.92 | 25.49 | 22.59 | +53% | 11.9% | 0.91% |

Passes where another order finds a higher reaction to the robust plan, 732 (21.5%, mean 0.08 points, at most 24.7; 51 by more than a point).

## The defence searches are local too

With the attack still the reaction-only spots score lower than the static ones in 170 passes (24 by more than a point, at most 10.4), and the fixed-reach spots in 47; the static search, started from where the defenders stood, misses them. A bound at no cost, each pass taking the best of the three stored set-ups for each plan's own target (static plan replaced in 183 passes, reaction-only plan in 349).

| | static plan after the reaction (3.5 m) | reaction-only plan | reaction-only plan removes beyond static plan (3.5 m) | Weighted by real deviation | static plan worse than staying put | reaction-only plan worse |
|---|---|---|---|---|---|---|
| stored plans | 25.46 | 22.37 | +57% [+52, +62] | +14% [+13, +15] | 11.89% | 0.68% |
| best of the three | 25.26 | 22.32 | +52% [+48, +57] | +13% [+12, +14] | 11.24% | 0.79% |

## The robust plan after its own multistart, against the static plan after its own

The robust plan's search started again from static plan and fixed-reach plan where they beat it on its objective (65 passes changed), the static plan after its multistart and then started from the robust spots (41 passes changed) (acup.blend_multistart).

| True radius | robust plan | stored | static plan | stored | robust plan removes beyond static plan | stored spots against stored spots | robust plan worse than staying put | static plan worse |
|---|---|---|---|---|---|---|---|---|
| 0 m | 14.40 | 14.40 | 13.62 | 13.78 | -11% [-12, -11] | -9% [-10, -9] | 0.38% | 0.0% |
| 0.875 m | 16.31 | 16.32 | 17.44 | 17.58 | +18% [+17, +19] | +21% [+19, +22] | 0.09% | 3.3% |
| 1.75 m | 18.33 | 18.34 | 20.16 | 20.29 | +30% [+28, +32] | +33% [+30, +35] | 0.26% | 5.5% |
| 2.5 m | 20.27 | 20.28 | 22.44 | 22.57 | +37% [+34, +40] | +40% [+37, +43] | 0.32% | 8.0% |
| 3.5 m | 22.49 | 22.51 | 25.31 | 25.46 | +50% [+46, +55] | +54% [+50, +59] | 0.85% | 11.2% |
| 5.25 m | 27.40 | 27.44 | 30.01 | 30.15 | +52% [+47, +58] | +56% [+50, +62] | 4.93% | 18.3% |

The robust plan (B in the keys), moved v0 check (682 passes), after the reaction within 3.5 m, stay 31.69, static plan 26.25, S_v0 26.58, B 23.15, B_v0 23.91, B_worse 0.73, B_worse_1pp 0.44, B_v0_worse 2.64, B_v0_worse_1pp 1.32, B_over_S 56.96, B_v0_over_S_v0 52.20.
The robust plan (B in the keys), jitter check (682 passes), after the reaction within 3.5 m, stay 31.69, static plan 26.25, S_jit 26.51, B 23.15, B_jit 23.74, B_worse 0.73, B_jit_worse 1.27, B_jit_minus_exact_pp 0.60, B_over_S 56.96, B_over_S_jit 53.25.
The robust plan (B in the keys), offside tol0 check (3407 passes), after the reaction within 3.5 m, stay 30.82, static plan 25.40, B 22.62, B_over_S 51.38, B_worse 1.14.

Every draw of real movement changed (acup.seed_check, 682 passes, one in five), after the reaction within 3.5 m the robust plan removes 57.0% / 57.2% more danger than the static plan (published / new draws) and ends worse than staying put on 0.73% / 1.03%; under each set's test draws it is -0.19 / -0.20 points against the static plan that does not peek (S_c), below it in 18 / 20 of 20 matches.

The static plan searched with a 1 m offside margin (acup.static_margin, 682 passes, judged under the usual 0.2 m rule) ends worse than staying put on 3.1% of passes after the reaction within 0.875 m and 12.3% within 3.5 m (the static plan 3.8% and 12.2%); the robust plan removes 22% and 55% more danger than it. Under the test draws of real movement its mean danger is 15.42% against 14.71% for the robust plan and 20.63% for staying put.

Each search started again from the other plans' spots (acup.multistart), the best on each plan's own target kept, judged at every radius.

| Version | static plan | fixed-reach plan | reaction-only plan | reaction-only plan removes beyond static plan (3.5 m) | fixed-reach plan removes beyond static plan | Weighted | static plan worse | fixed-reach plan worse | reaction-only plan worse | static plan losing on its own target | Passes changed static plan, fixed-reach plan, reaction-only plan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stored plans | 25.46 | 22.06 | 22.37 | +57% [+52, +62] | +63% [+58, +68] | +14% [+13, +15] | 11.89% | 0.23% | 0.68% | 183 | - |
| static plan started again (every pass) | 25.31 | 22.06 | 22.37 | +53% [+48, +58] | +58% [+54, +63] | +12% [+11, +13] | 11.18% | 0.23% | 0.68% | 0 | 1560 of 3407, 0 of 0, 0 of 0 |
| plus reaction-only plan started again where beaten | 25.31 | 22.06 | 22.37 | +53% [+48, +58] | +58% [+54, +63] | +12% [+11, +13] | 11.18% | 0.23% | 0.68% | 0 | 1560 of 3407, 0 of 0, 0 of 0 |

## The featured pass (1996435 8_828) under every danger model

The static plan, reaction-only plan and robust plan spots found with the main model, not searched again, judged by each danger model variant, each fitted once on all 20 matches (the larger of the two reactions). "base" is the main model.

| Model | 0.875 m, staying put | static plan | reaction-only plan | robust plan | 3.5 m, staying put | static plan | reaction-only plan | robust plan |
|---|---|---|---|---|---|---|---|---|
| base | 43.4 | 54.5 | 28.0 | 28.5 | 55.7 | 64.1 | 35.6 | 35.2 |
| choice_flat | 36.4 | 40.8 | 28.2 | 28.8 | 46.0 | 48.8 | 34.3 | 34.2 |
| choice_sharp | 50.3 | 64.1 | 25.9 | 26.1 | 60.8 | 69.8 | 34.4 | 33.8 |
| success_lane_mid_press | 40.9 | 56.9 | 27.4 | 27.9 | 53.6 | 66.0 | 35.1 | 34.6 |
| success_lane_trim | 42.5 | 56.4 | 29.1 | 29.7 | 55.9 | 66.7 | 38.6 | 38.0 |
| success_nolane | 43.0 | 42.6 | 36.6 | 36.4 | 56.4 | 54.8 | 52.3 | 51.2 |
| success_raw | 33.9 | 26.5 | 28.1 | 28.1 | 44.2 | 38.8 | 39.2 | 38.0 |
| success_shaw | 43.3 | 54.5 | 28.1 | 28.6 | 55.7 | 64.2 | 35.7 | 35.3 |
| threat_coarse | 40.8 | 50.9 | 24.0 | 24.5 | 55.6 | 64.1 | 39.6 | 39.4 |
| threat_goal | 16.7 | 21.2 | 7.8 | 7.7 | 17.6 | 22.0 | 9.3 | 9.2 |
| threat_interp | 42.6 | 53.5 | 28.6 | 29.5 | 55.6 | 64.4 | 35.3 | 34.8 |
| threat_smooth | 42.5 | 53.4 | 27.1 | 27.8 | 54.1 | 62.3 | 35.6 | 35.6 |

Of the 11 variants, static plan is worse than staying put under 9 at 0.875 m and 9 at 3.5 m; the robust plan is below staying put under 11 and 11, reaction-only plan under 11 and 11.

## Another featured pass of the page (2010085 8_693) under every danger model

The static plan, reaction-only plan and robust plan spots found with the main model, not searched again, judged by each danger model variant, each fitted once on all 20 matches (the larger of the two reactions). "base" is the main model.

| Model | 0.875 m, staying put | static plan | reaction-only plan | robust plan | 3.5 m, staying put | static plan | reaction-only plan | robust plan |
|---|---|---|---|---|---|---|---|---|
| base | 21.6 | 35.1 | 10.9 | 11.1 | 35.5 | 36.2 | 16.7 | 16.0 |
| choice_flat | 16.6 | 23.3 | 11.1 | 11.4 | 24.5 | 24.5 | 15.2 | 14.8 |
| choice_sharp | 25.7 | 38.9 | 9.4 | 9.4 | 40.1 | 38.8 | 20.0 | 18.9 |
| success_lane_mid_press | 22.2 | 34.9 | 11.4 | 11.6 | 35.7 | 36.1 | 17.2 | 16.6 |
| success_lane_trim | 22.6 | 32.4 | 11.0 | 11.1 | 35.6 | 34.3 | 17.1 | 16.4 |
| success_nolane | 21.5 | 22.0 | 18.7 | 18.4 | 28.0 | 23.7 | 23.3 | 23.8 |
| success_raw | 18.9 | 14.8 | 17.9 | 18.2 | 28.4 | 22.5 | 23.9 | 24.9 |
| success_shaw | 21.8 | 35.3 | 11.0 | 11.2 | 35.4 | 36.3 | 16.8 | 16.2 |
| threat_coarse | 26.3 | 42.1 | 12.2 | 12.8 | 42.6 | 43.4 | 19.7 | 18.8 |
| threat_goal | 1.3 | 2.0 | 1.1 | 1.0 | 4.4 | 4.2 | 2.4 | 2.4 |
| threat_interp | 18.7 | 30.1 | 10.6 | 10.8 | 32.2 | 31.1 | 16.0 | 15.1 |
| threat_smooth | 21.2 | 34.1 | 10.9 | 11.1 | 34.4 | 35.2 | 17.2 | 16.5 |

Of the 11 variants, static plan is worse than staying put under 10 at 0.875 m and 4 at 3.5 m; the robust plan is below staying put under 11 and 11, reaction-only plan under 11 and 11.

## Another featured pass of the page (1959846 8_835) under every danger model

The static plan, reaction-only plan and robust plan spots found with the main model, not searched again, judged by each danger model variant, each fitted once on all 20 matches (the larger of the two reactions). "base" is the main model.

| Model | 0.875 m, staying put | static plan | reaction-only plan | robust plan | 3.5 m, staying put | static plan | reaction-only plan | robust plan |
|---|---|---|---|---|---|---|---|---|
| base | 34.2 | 43.0 | 28.3 | 28.2 | 42.9 | 46.7 | 36.7 | 36.7 |
| choice_flat | 33.5 | 36.2 | 27.2 | 27.1 | 39.9 | 39.4 | 32.8 | 32.9 |
| choice_sharp | 33.6 | 50.9 | 28.9 | 28.8 | 44.8 | 53.4 | 38.2 | 38.8 |
| success_lane_mid_press | 37.0 | 35.0 | 28.4 | 28.4 | 44.8 | 41.4 | 43.8 | 43.9 |
| success_lane_trim | 38.3 | 39.2 | 32.1 | 32.1 | 46.8 | 46.6 | 49.1 | 49.2 |
| success_nolane | 48.8 | 45.5 | 43.8 | 43.8 | 57.3 | 56.4 | 59.4 | 59.4 |
| success_raw | 39.8 | 51.4 | 33.5 | 33.5 | 46.0 | 61.6 | 53.1 | 53.2 |
| success_shaw | 34.5 | 43.5 | 28.5 | 28.4 | 42.8 | 47.2 | 36.8 | 36.8 |
| threat_coarse | 31.3 | 40.5 | 26.1 | 26.1 | 36.6 | 44.1 | 35.4 | 34.3 |
| threat_goal | 4.8 | 7.3 | 4.0 | 4.0 | 6.2 | 8.1 | 5.3 | 5.3 |
| threat_interp | 34.9 | 33.2 | 27.6 | 27.6 | 40.1 | 42.1 | 38.0 | 38.0 |
| threat_smooth | 34.4 | 33.8 | 27.4 | 27.4 | 41.9 | 38.8 | 42.7 | 42.8 |

Of the 11 variants, static plan is worse than staying put under 7 at 0.875 m and 6 at 3.5 m; the robust plan is below staying put under 11 and 7, reaction-only plan under 11 and 7.

## Is the danger a fair chance of a shot

3407 passes, actual shot rate 17.4%, mean danger at the actual positions 20.5% (acup.shotcheck). Calibration by tenth of passes, the model value against the actual shot rate. The first column uses the parameters fitted on all 20 matches (the values of results/engine); the second uses the parameters fitted without each pass's match.

| Tenth | Model, all matches | Actual | Model, match left out | Actual |
|---|---|---|---|---|
| 1 | 7.4% | 4.7% | 7.4% | 5.3% |
| 2 | 10.7% | 7.0% | 10.7% | 6.7% |
| 3 | 13.0% | 9.1% | 13.0% | 10.0% |
| 4 | 14.9% | 12.0% | 14.9% | 12.6% |
| 5 | 16.7% | 15.3% | 16.7% | 14.7% |
| 6 | 18.9% | 20.2% | 18.9% | 19.9% |
| 7 | 21.6% | 20.2% | 21.6% | 21.1% |
| 8 | 25.6% | 23.8% | 25.6% | 22.9% |
| 9 | 31.4% | 24.6% | 31.4% | 24.0% |
| 10 | 44.7% | 37.2% | 44.6% | 37.0% |

The model is too high at both ends (lowest tenth 7.4% against 4.7%, highest 44.7% against 37.2%); leave-one-match-out AUC of the danger alone 0.678, of the ball position alone 0.686.

## Why the static plan backfires

The 405 passes where the static plan ends worse than staying put (larger of the two reactions, 3.5 m), sorted by a fixed rule on the receiver who gains most (acup.mechanisms). Base rate 11.9%. Shots followed 17.0% of these passes, 17.4% of all.

| Class | Passes | Share | Mean extra danger (points) | Gainer is the main threat | Backfire rate when the rule fires on any pass | Same, gainer is the main threat |
|---|---|---|---|---|---|---|
| SPRUNG_TRAP (sprung an offside trap the attacker steps back out of) | 51 | 12.6% | 4.86 | 56.9% | 43.2% [36.4, 50.0] (51 of 118) | 63.0% [52.6, 77.1] (29 of 46) |
| LEFT_THE_RUNNER (let go of a man who was going to run anyway) | 70 | 17.3% | 2.16 | 54.3% | 12.0% [8.7, 15.3] (70 of 583) | 46.9% [33.9, 58.0] (38 of 81) |
| OPENED_A_POCKET (opened a new pocket) | 158 | 39.0% | 3.53 | 44.3% | 10.3% [8.7, 11.7] (158 of 1540) | 38.5% [31.8, 44.7] (70 of 182) |
| FUNNELLED (closed the other options and funnelled the ball to a more dangerous man) | 65 | 16.1% | 2.45 | 40.0% | 10.5% [8.4, 12.5] (65 of 620) | 14.6% [10.2, 19.6] (26 of 178) |
| OTHER (other) | 61 | 15.1% | 2.78 | 24.6% | 11.2% [8.8, 13.8] (61 of 542) | 46.9% [31.2, 64.5] (15 of 32) |

Who loses cover matters more than how the plan moves. When the gainer is the main threat the plan backfires on 34.3% [31.0, 37.5] of passes (178 of 519), otherwise on 7.9% [7.1, 8.6] (227 of 2884).

Warnings computed from the plan alone, without the reaction to it

| Warning | Passes (share of all) | Backfire rate | Lift |
|---|---|---|---|
| static plan newly puts a reacting receiver offside | 310 (9.1%) | 20.3% [17.1, 23.8] | 1.71 |
| cover of the main threat at least 0.2 s later | 267 (7.8%) | 23.6% [18.9, 28.7] | 1.98 |
| with the attack still static plan already raises the main threat by a point or more | 163 (4.8%) | 26.4% [19.6, 32.9] | 2.22 |
| static plan promises less than half a point | 11 (0.3%) | 27.3% [0.0, 53.3] | 2.29 |
| static plan widens the lane to the main threat by 1 m or more | 57 (1.7%) | 64.9% [52.9, 77.2] | 5.46 |
| static plan promises at least five points (reference) | 1763 (51.7%) | 9.1% [7.9, 10.4] | 0.77 |
| any of the three warnings | 556 (16.3%) | 20.5% [17.5, 23.4] | 1.72 |
| none of the three warnings | 2851 (83.7%) | 10.2% [9.3, 11.2] | 0.86 |

Lanes. The static plan pulls the nearest defender at least 1 m further off the line from the ball to a receiver in

| Line to | Backfiring passes | Other passes | Backfire rate when it happens |
|---|---|---|---|
| the gainer, at his spot after each reaction | 37.5% (152 of 405) | 47.9% (1437 of 2998) | 9.6% [8.0, 11.1] |
| the gainer, at his spot against staying put | 20.7% (84 of 405) | 36.8% (1104 of 2998) | 7.1% [5.6, 8.6] |
| the main threat, at his spot against staying put (needs no reaction to static plan) | 9.1% (37 of 405) | 0.7% (20 of 3002) | 64.9% [52.9, 77.2] |

The lane to the main threat at several widenings

| Widened by at least | Passes (share of all) | Backfire | Backfire rate |
|---|---|---|---|
| 0.5 m | 140 (4.1%) | 71 | 50.7% [42.1, 59.3] |
| 0.75 m | 95 (2.8%) | 53 | 55.8% [45.5, 66.3] |
| 1 m | 57 (1.7%) | 37 | 64.9% [52.9, 77.2] |
| 1.5 m | 23 (0.7%) | 21 | 91.3% [75.0, 100.0] |
| 2 m | 6 (0.2%) | 6 | 100.0% [100.0, 100.0] |

The same widenings with the backfire read under the other tests (the passes picked are the same; all passes in the last row)

| Widened by at least | Passes | Reaction within 3.5 m | Reaction within 0.875 m | Real movement (mean of the 20 test draws) |
|---|---|---|---|---|
| 0.5 m | 140 | 50.7% [42.1, 59.3] | 13.6% [6.6, 20.5] | 7.1% [2.8, 11.7] |
| 0.75 m | 95 | 55.8% [45.5, 66.3] | 14.7% [6.9, 23.6] | 8.4% [3.0, 14.9] |
| 1 m | 57 | 64.9% [52.9, 77.2] | 21.1% [10.3, 32.3] | 14.0% [4.8, 25.0] |
| 1.5 m | 23 | 91.3% [75.0, 100.0] | 34.8% [15.8, 48.4] | 26.1% [9.1, 41.2] |
| 2 m | 6 | 100.0% [100.0, 100.0] | 83.3% [50.0, 100.0] | 66.7% [0.0, 100.0] |
| all passes | 3407 | 11.9% | 3.6% | 1.2% |

The reaction can keep or move a receiver offside, because dropping an option below the average raises the danger. It leaves at least one reacting receiver offside after staying put in 20.5% of passes, after static plan in 18.5%, after reaction-only plan in 11.2%; without any of these passes static plan backfires in 10.8% (2518 passes).

The reaction-only plan on the same passes (judged; at 0.875 m from the radius table)

| Class | Passes | Reaction-only plan below staying put | Staying put minus reaction-only plan (points) | Static plan minus reaction-only plan (points) | Gainer's rise under the static plan, under the reaction-only plan (points) | At 0.875 m, static plan worse than staying put | At 0.875 m, robust plan below staying put |
|---|---|---|---|---|---|---|---|
| SPRUNG_TRAP | 51 | 98.0% | +6.72 | +11.58 | +10.82, -6.81 | 49.0% | 100.0% |
| LEFT_THE_RUNNER | 70 | 95.7% | +4.42 | +6.58 | +5.61, -3.09 | 17.1% | 98.6% |
| OPENED_A_POCKET | 158 | 96.2% | +5.39 | +8.92 | +9.33, -3.54 | 17.7% | 100.0% |
| FUNNELLED | 65 | 92.3% | +3.16 | +5.60 | +8.77, -2.43 | 15.4% | 100.0% |
| OTHER | 61 | 91.8% | +3.77 | +6.55 | +9.17, +0.26 | 8.2% | 100.0% |
| ALL | 405 | 95.1% | +4.79 | +7.96 | +8.76, -3.12 | 19.8% | 99.8% |

Sensitivity. With the solver's reaction alone (exact same spot for LEFT_THE_RUNNER) 392 passes backfire (SPRUNG_TRAP 51, LEFT_THE_RUNNER 41, OPENED_A_POCKET 174, FUNNELLED 67, OTHER 59); on the judged backfires the two give the same class for 85.2%. With own-share cut-offs of 0.6/0.4 and 0.75/0.25 the classes are 0.60_0.40 SPRUNG_TRAP 51, LEFT_THE_RUNNER 71, OPENED_A_POCKET 171, FUNNELLED 75, OTHER 37; 0.67_0.33 SPRUNG_TRAP 51, LEFT_THE_RUNNER 70, OPENED_A_POCKET 158, FUNNELLED 65, OTHER 61; 0.75_0.25 SPRUNG_TRAP 51, LEFT_THE_RUNNER 66, OPENED_A_POCKET 149, FUNNELLED 57, OTHER 82.

## One defender at a time (the page's first screen)

20,316 defender-and-pass cases, judged at 3.5 m. Mean after the reaction, staying put 30.88, static plan 29.17, fixed-reach plan 28.40, reaction-only plan 28.59, B (the robust plan for him alone) 28.63. Worse than staying put, static plan 16.3% (by a point or more 4.3%), fixed-reach plan 1.6% (0.16%), reaction-only plan 6.1% (0.64%), B 7.5% (0.83%). Under the test draws of real movement, worse than staying put, static plan 5.8%, B 3.5%.

