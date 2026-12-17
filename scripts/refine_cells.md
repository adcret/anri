# Reproducing the cell-wall benchmark

Run from the root of a checkout with the Anri development dependencies, including ImageD11.
Use a fresh output directory with room for intermediate files. The scripts are research
drivers. They do not change the indexing stages or introduce a spatial prior.

```sh
python -m scripts.refine_cells prepare cells --side 53
python -m scripts.refine_cells render cells --rows 28:29
python -m scripts.refine_cells render cells
python -m scripts.refine_cells assemble cells
python -m scripts.refine_cells index cells
```

Preparation checks the TensorMap against the generated orientations and sample-frame
strain and reports the predicted omega aperture. Rendering uses the main branch's window
kernels, whole motion-integrated frames, the same merge and the same Poisson keys as
the simulator. Sparse batches go to temporary files by frame before the readout, so all
contributors to one pixel meet before counting and segmentation. A row is published
only when complete. The second render command includes the other rows. Use a new directory
when changing the input or settings. Allow at least 40 GB of fast local scratch
per concurrent render in addition to the scan. The central row alone spooled over
35 GiB of light. Readout merges 18 frames at a time to limit host memory.
Changing this block length leaves the absolute frame and photon keys unchanged.

## What to check

The nominal 53 × 53 grid has pitch 0.5 µm and a disk of radius 13 µm with 2,121 occupied sites.
The generator uses eight grain seeds and sharp Voronoi cells of nominal size 1.5 µm.
Both the independent cell rotations and accumulating rotations have input scale 0.2°.
The intrinsic standard deviation per component is 0.1°. Twins and bending are off here.
The sample-frame strain is generated per grain with diagonal standard deviation 0.0003.
These are synthetic choices. Cell labels describe orientation domains and do not specify
a dislocation density. The detector pose follows the published Anri Al phantom fixture.
The Gaussian beam width and response in `refine_cells.toml` are benchmark inputs.

The theory page `docs/source/theory/refiner.rst` derives the expected transverse transfer,
the peak check and the wall statistics under `rf-profile-wall-transfer` through
`rf-profile-wall-rank`. Compare unthresholded expectations and recorded profiles across
several rows and reflections before interpreting a reconstruction. Check apparent modes
against the cell labels. No per-voxel orientation increments are added inside a cell.

## Reference profile fit and scoring

The dense reference fit uses the dominant index at each occupied site in the known disk.
Start on a small disk by repeating the above commands with a different directory
`small`, `--side 9` and no row restriction. The dense normal matrix alone on the 53 grid
would take 8.58 GiB, with several such arrays needed for the factorisation.

```sh
python -m scripts.refine_cells profile small --side 9
python -m scripts.check_cell_walls small/truth.npz small/estimates.npz small/walls
```

The solver reads the populations and detector data. Only the scoring command reads
`truth.npz`. A fit that exhausts its step budget or fails the rank or stationarity check
keeps its diagnostic history and omits the refined orientation. Inspect the reason, smallest
scaled eigenvalue, decrement and active variance boundaries. A finite source list can omit
contributors. Compare the coverage and stability under an expanded list.

The scorer also accepts a separate NPZ with `grid` (integer sample x,y coordinates) and
`index`, `refined` (crystal-to-sample rotations, N × 3 × 3). The JSON reports unmatched
sites and edges, angular errors, vector contrast, contact statistics, ranking and confusion
counts. The NPZ holds the paired edge and site data for plotting. The one-frame
threshold of 0.05° is a reporting convention. It is not a detection limit. A slope near
one alone cannot establish that the individual cells are resolved.
