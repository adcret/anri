# Brief 2: a refiner start that works per voxel, on deformed grains and real data

Your first attempt (grain seed, then the rendered fit) worked on the undeformed phantom, but the maintainer rejects it as
a solution, rightly:

1. **It used the truth.** You set the indexer's orientation spread to zero because the brief said the phantom has none.
   Never use knowledge of the truth (spread, grain count, uniformity) in the method. Use only what the indexer and the
   data give.
2. **It relies on uniform grains.** A grain-mean orientation is a good start only when every voxel of a grain has the
   same orientation. Anri exists to measure orientation and strain that vary *inside* grains (see AGENTS.md:
   deformed metals, cells, walls, gradients of degrees). On a deformed grain, a grain-mean start leaves each voxel as
   far off as its own misorientation from the mean, often more than the 0.03 deg the rendered fit cannot cover.
3. **It must work on real ID11 data**, where nothing is known: no truth, spreads unknown, grains not uniform, a
   threshold (cut) on the data, sometimes two populations per voxel.

So the start, or the method that gets from the indexer to the answer, must work **per voxel** (or per population),
with no assumption that neighbours share an orientation. Grouping may be used only where it is provably harmless for
the final answer (e.g. a continuation stage whose result is then refined freely and which you show does not bias
intragranular variation), and you must test that on the deformed phantom.

## Target: the moderately deformed phantom, from its indexer

P=/dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/Adam/anri_runs/phantom/moderate41
- `$P/bed_sparse.h5` data (cut 4 counts, groups of 3: the data are censored; use the stage's bound_cut or its
  censoring correction as AGENTS.md and the page say), `$P/bed_populations.h5` the indexer's start (1596 populations,
  some voxels have two), `$P/truth.npz` the truth (intragranular orientation variation and strain; spreads), scan.json.
- Its earlier fit: catalogue 361 s, 2.58 M lit entries, 407,716 windows; it streamed (cache too small) and timed out
  after 2 h. Use pair caching (cache_bytes ~2-3 GB, pair_bytes 1 GB) and the renderer support from scan.json.
- Score with anri_runs/phantom/score.py (main population per voxel; check it handles this truth, fix only the scorer
  if it does not, and say so). Report misorientation to the truth AND the intragranular misorientation recovered
  (e.g. per-voxel misorientation to its grain mean, fitted vs true, correlated) and per-voxel strain errors.

## What is known (tonight, undeformed phantom)

- The rendered fit (default response) is right: from the truth it fits to the noise with 0.001 deg and 7-30 ue per voxel.
- From starts 0.03 deg or more off, the first Gauss-Newton step collapses the volumes: moment features (very precise)
  are mismatched by the orientation error, and shrinking V is the cheapest reduction (your own analysis: v = p.y/p.p).
- My continuation through the weights (anri_runs ... /tmp/claude-309034/s/971114532559/scratchpad/cut0/check_step_cut.py,
  ANNEAL_A, ANNEAL_E hooks): add T0^2 a^2 across the ring (+ strain terms) to the moment features' variance in the
  first stage. From 0.03 deg it gave 0 empty voxels and 80-109 ue in stage 1; jumping to plain weights after it went
  wrong; a gradual schedule is being tested by me now. You may use or improve it; don't just rerun it.
- Per-voxel ideas you might try: a per-voxel (per-population) rotation search on the rendered objective with
  neighbours held, counts-first stages, trust regions on the volume, a per-population line search, coarse windows.

## Compute limits (hard; the node's job dies at 24 CPU-hours total and ~11 h are used)

- 2 cores (`taskset -c 4-5`), OMP_NUM_THREADS=2, XLA_FLAGS=--xla_cpu_multi_thread_eigen=false;
  `CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3`.
- Always `timeout`; no run over 45 minutes; at most 2.5 CPU-hours in total for everything; stop by 08:30.
- Python /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/Adam/miniconda3/envs/anri/bin/python, PYTHONPATH this worktree.
- No installs, commits or pushes; no changed defaults; write only in this worktree and /tmp/codex_free.
- Never write under /dtu/3d-imaging-center/projects/2022_QIM_PMP/raw_data_extern.

Log to /tmp/codex_free/REPORT2.md as you go: what you tried, the numbers, what is inside or outside main's theory, and
what would carry over to real data. Be honest about failures.
