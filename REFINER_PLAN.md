# A refiner from main's theory: plan for review (not committed)

Branch `refine-main` from main 6547c87. Main has the theory (`docs/source/theory/refiner.rst`) and no refiner code.
The new code implements that page's "The method", steps 1-6, and nothing else.

## What main specifies

The unknowns per population k are volume integrals, 16 numbers: V, Y1 = int F dmu (9), YC = int F^T F dmu (6)
(`rf-moments`). Start: the indexer's populations (orientation g0 per reflection, position, spread, photon count).

1. One soft box per population and reflection: an anisotropic Gaussian about its predicted spot c_k, covariance
   `Sigma_W = (3 C sqrt(N) / 2) S` (`rf-window-aniso`), S from the indexer's error, spread and the instrument;
   faded to zero before unmeasured cells (`rf-fade`). Nothing merged.
2. Per box and dty row, five statistics: sum over cells of r_p phi_k,p f / (L P) (monitor too), f in
   {1, g - c_k, |g|^2 - |c_k|^2} (`rf-statistic`).
3. The model is linear (`rf-window`, `rf-linear`): for every population k' whose light reaches box k in row b,
   with chi = phi_k(g) * w_bk'(omega_h(g)) (window times the beam's weight of voxel k' in row b),
   `T_kb[f] = sum_k' |F_h|^2 [ chi(c_k') int f dmu_k' + f(c_k') grad chi(c_k') . m1_k' ]`,
   int f dmu = V, Y1 g0 - V c_k, g0^T YC g0 - V |c_k|^2;  m1 = Y1 g0 - V g0.
   G comes from geometry alone, fixed once from the indexer. No rendering, no trial points, no damping, no bound on V.
4. One weighted least-squares solve for all populations (per-box weights, `rf-box-bias`); error bars by the
   (row, frame) block sandwich (`rf-harris`).
5. Beam weights moved to each population's fitted mean omega and the solve repeated until the means stop moving,
   reported against their error bars (`rf-mean-omega`). Boxes never move.
6. Solve again with widths doubled; disagreement beyond noise means "not determined" (`rf-width-check`).

## Where refine-map departed (lessons, see memory refiner-lessons-2026-12)

- It renders every population at every trial point and steps per unit volume with Levenberg damping and backtracking;
  volumes reaching 0 are frozen. From any start but the truth (0.02 deg off, or the indexer's spreads) 115-380
  interior volumes collapsed. Main has none of this machinery: its solve is linear in V, Y1, YC.
- It merges boxes into regions (merge 0.25); main's soft boxes are never merged.
- Its weights are the data's plug-in variance plus a one-count floor; main's are the start's expected light
  (`rf-box-cov`). Plain data weights are fine at the truth (chi2 0.89/statistic); keep them first, as a left inverse
  ("its weights change efficiency, never the identity"), and add `rf-box-cov` once the solve works.
- No run had error bars (its covariance solve never converged). Here error bars are part of step 4, not an extra.
- Kept: its forward model, window reading and geometry agree with the phantom (truth chi2 0.89/statistic), so the
  cell reading (g per cell, L P, monitor) is reused after a check against it, not rewritten.

## Sizes (undeformed41: 8 grains of 3-359 voxels, 1257 voxels, 41 rows of 1.9 um, 3600 frames of 0.05 deg)

- Unknowns: 1257 x 16 = 20,112. About 900 lit reflections per population: 1.1 M boxes, about 2 rows each.
- Statistics: about 1.1 M x 2 x 5 = 11 M, highly redundant (the boxes of one grain's voxels coincide).
- G: each (box, row) meets the voxels of its reflection along that row's ray, about 10-40. Too many pairs to store
  (~10^8-10^9); G and G^T are applied matrix-free in jitted chunks, chi and grad chi recomputed (Gaussians), as
  the theory's factorisation into scalar projections allows ([Henningsson2023] cited on the page).
- Predicted precision (counting only, ~700 photons per voxel per spot, ~900 spots): rotation ~1e-4 deg, seen
  strains ~2 ue, the three weak combinations of `lim-seen-weak` 5-25 times more (10-50 ue). The truth-start check
  of refine-map got 5-13 ue, consistent.

## Code (new, small modules in `anri/refine/`, functions on arrays)

1. `boxes.py`: box centres, Sigma_W, fade, from the index's populations and the detector mask.
2. `statistics.py`: per (box, row) five statistics and their per-box 5 x 5 variance, one pass over the sparse cells.
3. `model.py`: G v and G^T u matrix-free (chi, grad chi per pair), jitted per chunk, lax.map over chunks.
4. `solve.py`: CG on the normal equations with a per-population 16 x 16 block preconditioner; sandwich error bars;
   the mean-omega loop; the doubled-width check.
5. A stage `anri refine` writing one HDF5 with provenance; theory proofs/code checks for each Code-line function.

## Test ladder (each judged by chi2 per statistic and error / sd; nothing tuned on the truth)

1. Truth populations, undeformed41: chi2 about 1 per statistic; estimate = truth within error bars.
2. One grain (83 voxels) from the ff1 index (0.038 deg median, spreads as indexed): converges in the mean-omega
   loop, no lost volumes, errors within error bars or flagged not determined.
3. Whole undeformed41 from the ff1 index. 4. moderate41 (deformed). 5. Real ID11 data (0N layer).
