# Brief: make the refiner's linear ("unit") path be main's linear model

Read AGENTS.md first and obey it (theory pages are the specification; maths on the page first with a sympy proof;
JAX; small timed runs; no installs; no push; do not change any default). Write only inside this worktree and /tmp.
Do not commit; leave changes in the working tree for review.

## The specification (main branch)

`MAIN_refiner.rst.txt` is main's `docs/source/theory/refiner.rst`. Its method (section "The method"), in short:

1. fixed soft boxes from the indexer, never re-made;
4. each box's statistics T_k[f] (f = 1, g - c_k, |g|^2 - |c_k|^2) are linear in every population's
   (V, Y1, metric), with coefficients chi(c) and grad chi(c), chi = window x beam weight w_b(omega_h(g))
   (eq. rf-window); one linear least-squares solve;
5. the beam's weights are moved to each population's own mean omega from its fitted first moment, and the solve is
   repeated until the means stop moving (eq. rf-mean-omega). The boxes stay where the indexer put them; only G's
   weights move. This is Gauss-Newton on the exact Gaussian beam weight;
6. doubled-width check (rf-width-check).

Note in rf-mean-omega's preamble: "In grad chi(c) the beam's factor contributes w' grad(dty o omega_h): the light
moves between rows by its first moment. So the indexer's error in a population's mean omega enters G linearly,
through m1, with a known coefficient."

## What this branch does (docs/source/theory/refiner.rst here, anri/refine/map.py, rays.py, solve.py)

- `response="unit"`: the design in `map.py::_pair_terms` without a `response` array calls `rays._window_design`:
  closed-form Gaussian window x Gaussian light (rf-kernel-exact), with the light's mass/mean/cov per (row, entry)
  rendered once in the catalogue at the anchor. The first-moment columns are a pure translation of the light's mean by
  D g ("unit slope"). As far as I can see the mass does NOT change with D, so the beam-weight derivative (light
  moving between dty rows when omega changes) is missing. Please verify this by reading the code, not trusting me.
- After each step the unit path re-renders the catalogue light at the new orientations (`evaluate` in
  `solve._fit_catalogue`), i.e. it is not main's fixed-G step 5 either.
- `response="rendered"` (default) uses forward-mode derivatives of rendered mass/mean/cov, Levenberg damping.

## Measured (undeformed phantom, 41x41 voxels, 1.9 um, 17 rings, sin theta 0.06-0.24, beam FWHM 1.9 um)

- One converged unit solve from the truth: grain-mean strain errors 14-42 ue, but per-voxel in-plane strain errors
  1,000-2,200 ue; linear chi2 after the solve ~145 per data value (main measured ~4.8 on its cell bed).
- From the indexer (0.12 deg orientation error): linear chi2 ~2,400 per value; 206 voxels emptied, strain off by
  2,500-27,000 ue.
- The rendered path from the truth fits to 0.84 per value within 0.001 deg / 30 ue of the truth.

## Task

A. Write down (in a short report, /tmp/codex_linear/REPORT.md) precisely which terms of main's G (rf-window,
   rf-mean-omega, the beam weight's derivative, rf-kernel terms) the branch's unit design contains and which it
   lacks, with file:line references. Estimate each missing term's size for the phantom above (beam sd 0.81 um, voxel
   radius up to 38 um from the axis, 0.12 deg indexer error, ~5e4 photons per window on the lowest ring).
B. If the beam-weight term or step 5 is missing: put the derivation on this branch's refiner.rst (a numbered
   equation with **Proof:** naming a sympy test you add to tests/theory/test_refiner.py, and **Code:**), then
   implement it as an opt-in `response="linear"` (the default stays "rendered"; keep "unit" working): main's fixed
   boxes, G with the beam weight evaluated at each population's current mean omega and its derivative, iterate the
   means (rf-mean-omega) without re-rendering the boxes, stop when the means stop moving against their error bars.
   Each linear solve runs PCG to its tolerance (not a fixed count): use max_iter large (30000).
C. Unit-level tests (tests/unit/refine): shapes, the new option, and that on the small bed in tests/unit/refine/bed.py
   the new path from the truth leaves chi2 per value near 1-5. Keep each test to seconds on CPU.

Compute rules: this machine is shared and has a hard CPU budget. Use at most 2 cores (`taskset -c 2-3`,
OMP_NUM_THREADS=2, XLA_FLAGS=--xla_cpu_multi_thread_eigen=false), JAX on CPU only (JAX_PLATFORMS=cpu) for your tests,
always a `timeout`, and no run longer than 10 minutes. The Python env is
/dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/Adam/miniconda3/envs/anri/bin/python (set PYTHONPATH to this
worktree). Do not touch /dtu/3d-imaging-center/projects/2022_QIM_PMP/raw_data_extern. Finish with REPORT.md listing
what you changed, what you verified, and what you could not.
