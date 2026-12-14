# Brief: make the refiner work from the indexer's start (open-ended)

Goal: on the undeformed phantom below, starting from the **indexer's** populations, get per-voxel orientation and
strain close to the truth (the full rendered fit started at the truth reaches 0.001 deg and 7-30 microstrain per voxel
and fits the data to the noise; nothing so far gets there from the indexer). Ideas from outside the written theory are
welcome, but say clearly what is outside it and why it is still sound.

Read AGENTS.md first. Hard rules: no installs, no push, no commits (leave changes in this worktree), write only in this
worktree and /tmp/codex_free. No smoothness/coupling priors in the final result (a coupled or filtered *start* or
continuation stage is fine if the final stage is unconstrained, and say so). Do not change any default in anri.
Never write under /dtu/3d-imaging-center/projects/2022_QIM_PMP/raw_data_extern.

## Compute limits (hard: a shared node with a 24 CPU-hour job limit across ALL processes; ~9 h are used)

- At most 2 cores: `taskset -c 4-5`, OMP_NUM_THREADS=2, XLA_FLAGS=--xla_cpu_multi_thread_eigen=false.
- GPU: `CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.2` (8 GB; other users share it). Never more.
- Always `timeout`; no single run over 25 minutes; at most ~3 CPU-hours total for everything you do. Stop by 08:15.
- Python: /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/Adam/miniconda3/envs/anri/bin/python, PYTHONPATH=this worktree.
- Log progress with timestamps to /tmp/codex_free/REPORT.md as you go.

## Data (read-only)

G=/dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/Adam/anri_runs/phantom/undeformed41/g1
- `$G/bed_sparse.h5` the data; `$G/mainonly_populations.h5` the indexer's start (main population per voxel);
  `$G/truthstart_populations.h5` the truth as a start; `$G/rot25_populations.h5` / `rot50` truth turned per grain by
  0.03 / 0.06 deg. `../truth.npz` the truth.
- Score any refine output: `python anri_runs/phantom/score.py OUT.h5 anri_runs/phantom/undeformed41/truth.npz LABEL`
  (run from /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/Adam).
- How I run the stage: /tmp/codex_free/check_step_cut_reference.py (env D=outdir P=populations F=sparse, CUT=1 BOUND=1
  RESPONSE=rendered WIN=11,15,15 REL=0.01 FULL=1 OUTER=n MAXIT=2000 CACHE=2147483648; it calls anri.refine.stages.refine).
  One outer step of the rendered fit takes ~11 s on the GPU plus ~50 s of catalogue building per run.
- Phantom: 41x41 voxels of 1.9 um (1257 in the sample), six grains, no orientation spread, strain 40-114 ue,
  17 rings (sin theta 0.06-0.24, lambda 0.284 A), beam FWHM 1.9 um, 0.05 deg frames, cut 1 count, convergence 80 urad,
  bandwidth ~9.4e-4. Spots are narrow in omega: about 0.1-0.15 of a frame.

## What is known (measured tonight)

1. Rendered fit (default response) from the truth: chi2 1.0e8 -> 1.18e5 for 1.41e5 values (noise level), 0 empty
   voxels, misorientation 0.0012 deg, strain error 7-30 ue. So the model and data agree; the data determine each voxel.
2. From truth turned 0.03 deg per grain: start chi2 1.7e10. The first Gauss-Newton step is accurate (predicted gain
   1.641e10, achieved 1.63e10) but ~98% of it is a *volume* change: starting volumes are right (median 246, truth 247),
   the step cuts them by a median of 189 (81 to zero, 274 below 20%). Afterwards the fit stalls at chi2 ~1.6e8 with 394
   empty voxels, strain errors ~1000 ue. Rotation directions are already 8% nonlinear at a tenth of the step.
3. From the indexer (0.12 deg median error): similar, worse (150-250 empty voxels, thousands of ue).
4. The "unit" linear response lacks the light's mass derivative (beam weight / omega binning): it sees directions as
   nearly null that the rendered model determines; Codex's earlier "linear" response (fixed light translated) gives chi2
   2.1e8 at the rendered optimum, so translating the indexed light is not accurate even for 0.001 deg moves.
5. Hypothesis under test now: frame binning. A cell is read at its frame centre, so for spots narrower than a frame the
   recorded omega-mean is a staircase in the true omega (main page rf-omega-saw, rf-omega-bound); the data's first
   moments are very precise (whitened by counting noise only) but biased by up to ~1/3 frame, so the chi2 landscape has
   frame-scale structure and the basin of a local fit may be a fraction of a frame (0.03 deg = 0.6 frame).
6. I am separately testing continuation through the weights (adding the start's model uncertainty T0^2 a^2 across the
   ring to the moment features' variance for a first stage, then ordinary weights). Don't duplicate exactly that.

## Task

Find out why the fit fails from 0.03 deg / the indexer and make something that works, with evidence (scores). Examples
of directions (yours may be better): a per-grain or per-domain rigid start stage followed by free per-voxel refinement;
a global/derivative-free search per voxel in rotation using the rendered objective; trust-region or volume-safeguarded
steps; coarse-to-fine in omega; fitting counts first; anything else. Prefer small experiments first (rot25, then the
indexer). Report what you tried, the numbers, what worked and what did not, and what you changed in the code.
