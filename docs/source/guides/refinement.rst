Joint orientation and strain on a CPU
=====================================

A small set of indexed populations can be refined together from the pixels that they illuminate.
The fit uses counts, three components of the mean scattering vector, and the mean of the squared
scattering-vector length in each window. A rotation preserves the length of every sub-volume's
vector. Taking its square before averaging keeps orientation spread from appearing as lattice strain.
The full derivation and the conditions on the beam, detector and data are in :doc:`../theory/refiner`.

Reading a small scan
--------------------

The executable example ``tests/unit/refine/test_block.py`` starts with adjacent voxels of the shipped
deformed-quartz TensorMap. It writes one sparse ImageD11 file of simulated detector counts, then reads
that file to reconstruct the tensors. The input to the fit is a common indexed orientation and
unstrained cell, the two positions, calibrated reflection intensities and the known synthetic geometry.
The truth is used to generate photons and score recovery. Run the example from the checkout::

    .venv/bin/python -m pytest -q tests/unit/refine/test_block.py

For a calibrated block, build the geometry (including any spatial correction) in a
:func:`anri.maths.utils.float64` context. Supply the actual frame-centre motor readings in file
order for the renderer to integrate each exposure. For measurements with moving dty, supply the
readings for every frame. In this example the whole incident photon count above zero is available::

    from anri.io.imaged11 import stream_sparse
    from anri.refine import block, moments

    cells = stream_sparse(sparse_path, dty_edges, omega_motor, dty_motor, 8192,
                          groups=groups, spatial=spatial, dtype=np.float64)
    measured = moments.scan_statistics(cells, geometry, centres, window_covariances, len(omega))
    result = block.refine(
        measured, centres, window_covariances, reference_ubi, entries, population,
        hkls, structure_factors_squared, sources, omega, dty, geometry, detector_shape,
        render_window, tolerance=1e-10,
    )

Here ``entries`` contains the starting reciprocal bases, positions and relative weights of explicit
sub-volumes. Each can have its own deformation. ``population`` identifies the volume and moments
to fit. The source catalogue lists the entry, reflection and Ewald branch for every contributor.
Include sources of other phases wherever their light reaches these windows. Window covariances are
in squared inverse angstroms. A trial tolerance of :math:`10^{-10}` controls the numerical fixed point.
Angular precision and strain precision depend on the data. The map stage below builds its own sparse
catalogue and fixed measurement windows from an indexer's populations.

The simulated scan contains no threshold loss. An experimental sparse scan requires the acquisition's
monitor, threshold, grouping, gaps, saturation and background to be accounted for. The scan reader
returns the observed moments. The block solver expects statistics comparable to the supplied source model.
Use the same detector support for the model. Forming the full statistics on incomplete sparse light can bias
a direction that looks precise from its photon count. Absolute strain also requires an independently
calibrated geometry, wavelength and reference lattice.

Reading an answer
-----------------

Inspect ``status``, ``changes``, ``rank``, ``singular_values``, ``determined`` and the residuals.
The polar rotation composes on the left of the indexed orientation. Effective strain is the inverse
square root of the mean reciprocal metric minus the identity, as in :eq:`rf-effective-stretch`.
It recovers a common direct stretch even with varying orientation. A changing stretch makes the
measured quantity an effective strain. A missing tensor is returned as NaN. The projected integrated
moments and their right singular vectors show which combinations remain estimable.

:func:`anri.refine.rays.contrast` takes a linear contrast, measurement covariance and systematic bias
bounds in the original measurement units. The returned estimate and error use the frozen response.
An iterated estimate also depends on the fitted response. Closely spaced windows can share photons.
Repeat the solve at doubled window widths and evaluate calibration and recording uncertainty when
quoting a resolution from a real scan.

CPU validation
--------------

The independent event generator in ``tests/unit/refine/test_joint.py`` sums two populations with
unequal densities and anisotropic sub-volume rotations before drawing Poisson counts. Six reflection
directions and three translation rows give 90 features for 32 unknowns. Each event diffracts at its
own Bragg angle and is allocated to a finite pixel and frame. The simulated peaks overlap along the ray.
At about 1.13 million detected photons per scan, the signed difference of the two voxels' mean
orientations gave the following results over seeds 0 through 31.

.. list-table::
   :header-rows: 1

   * - Planted difference (degrees)
     - Mean fitted difference (degrees)
     - Central 95% of fits (degrees)
   * - 0
     - −0.000023
     - −0.000375 to +0.000328
   * - +0.002
     - +0.001947
     - +0.001584 to +0.002399
   * - −0.020
     - −0.019897
     - −0.020353 to −0.019456

For the +0.002° case, the 95th percentile of the largest error among both voxels' six strain
components was 22.6 microstrain. The spatial illumination distinguishes these two voxels. Giving
two populations identical responses removes the difference between them from the operator. The
null-space test in the same file verifies this loss. The angular sweep measures conditional precision
of indexed spatial means. Establishing two subpopulations within one voxel requires different evidence.

In the quartz file, the true rotation contrast was 0.0233581°. One scan with 27.68 million photons
gave 0.0230292° and a largest strain-component error of 52.6 microstrain. The unweighted fit on
the same counts gave 69.1 microstrain. With weights set by the known reflection intensities, seven
realisations at this exposure and seven at nine times the exposure gave tensor-entry RMS errors
of 20.6 and 6.68 microstrain, respectively. A noiseless control using the same renderer for truth
and model isolated numerical and model bias. Gaussian compression of each rendered source left
29.2 microstrain of error at the stated width. Directly summing the cells removed that bias to
the iteration tolerance. These checks cover separate sources of error. Experimental angular resolution
still requires measured counts and a calibration with uncertainties.

Refining an indexed map
-----------------------

Keep the populations HDF5 beside its companion entries NPZ. Supply the original sparse pixel file.
The stage follows the index file IDs back to the fit and histogram, including the calibration,
unstrained lattice, per-frame motor trajectories and monitor. The current renderer needs positive,
finite monitor readings on the fitted frames. Each run fits one indexed phase.
Overlapping light from an omitted phase contributes a systematic error. Choose the relative
width from measured arcs and their indexed offsets. For example, for a measured width of 0.025::

    python -m anri.refine refine sample_populations.h5 sample_sparse.h5 --rel-width 0.025 --check
    python -m anri.refine refine sample_populations.h5 sample_sparse.h5 --rel-width 0.025 --out sample_refine.h5
    python -m anri.refine show sample_refine.h5 --log

``run`` is an alias for this single stage. ``--params file.toml`` reads its ``[refine]`` table.
Explicit command-line options take precedence. ``--n-cpu`` sets the number of JAX CPU devices
(default 2). From Python call :func:`anri.refine.stages.refine` with the same options using underscores.
The returned path defaults to the source name with the refine suffix.

The dry run renders the indexed sources to count lit rows and constructs the same merged windows
and neighbour lists as the fit. It prints population, source, lit-entry, window and live-pair counts,
the padded pair coefficient bytes, a render batch estimate and the catalogue and dense-report sizes.
It returns before streaming photons or writing a file. Allow additional memory for XLA, temporary
device buffers, the sparse reader, per-window weights and grouped preconditioners.

.. list-table:: Choosing stage options
   :header-rows: 1
   :widths: 28 72

   * - Option and default
     - What determines it
   * - ``--rel-width`` (required), ``--reach 6``, ``--merge 0.25``
     - Window SD as a fraction of indexed vector length, cutoff in SDs, and merge-grid fraction
       of the narrowest SD per row and branch. Compare fits at doubled width and inspect whitened
       residuals by row and branch. Check catalogue counts when changing the merge fraction.
   * - ``--window 3 7 7``, ``--min-mass 1e-7``, ``--etacut 0.2``
     - Odd render support in frames, slow pixels and fast pixels. Check captured light including
       broad arcs. The row mass must exceed the specified fraction of that source's brightest row.
       The absolute sine of eta must reach the cut. Examine row tails and near-axis broadening.
   * - ``--cut 0``, ``--pixels-in-spot 1``, ``--intensity-scale 1``
     - Use the actual raw photon threshold and connected group size from segmentation (up to three
       pixels). Inspect the predicted missing fraction. For monitor-normalised data the raw counts
       set the Poisson variance and threshold, and the frame multiplier normalises the readings.
       Calibrate the multiplier on the histogram's squared structure factors for absolute volumes.
   * - ``--response rendered``, ``--epsilon 0.1``, ``--tolerance none``
     - The rendered tangent follows the forward response. ``unit`` selects the unit-slope comparison.
       The rendered fit stops when the undamped step's predicted gain in chi2 is below epsilon squared
       (:eq:`rf-outer-stop`) and its inner solve runs to epsilon/2.
       Use ``--response linear --max-iter 30000`` to keep the indexed catalogue and kernel corrections
       fixed while updating the beam and window weights and their derivatives (:eq:`rf-linear-beam`).
       Leave ``--rebuild-after`` at zero and use ``--bound-cut`` for censored counts.
       Both ``linear`` and ``unit`` test changes in local SDs and run PCG to epsilon.
       Tolerance adds an absolute cap on the change of a mean-deformation component.
       Inspect the objective, full-step changes and line-search history.
   * - ``--max-outer 50``, ``--delay 10``, ``--max-iter 2000``
     - Outer limit, inner decrement look-ahead and inner PCG limit. Inspect the stopping reason and
       PCG convergence before interpreting an iteration-limited result.
   * - ``--batch 32``, ``--chunk 256``, ``--block-size 4096``, ``--sparse-chunk 32768``, ``--cache-bytes 268435456``
     - Sources per render batch, windows per operator chunk and measured cells per reading block.
       Sparse chunk limits the pixel records per HDF5 read. Use the catalogue dry run and measured
       memory to size them. The cache budget covers pair
       coefficients and grouped factors. Zero selects the streaming operator.
   * - ``--dense-bytes 268435456``, ``--probes 32``
     - Budget for host dense covariance workspace. Above it the stage checks one independent
       moment-space contrast by PCG, then estimates every marginal variance with reproducible sign
       probes. At 32 probes the one-standard-error bound on a positive variance is 25%.
       Increase the probes when a resolution decision is near the target.

Reading the map and its resolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each root row represents one indexed population. ``voxel`` and ``population`` are its flat index and
slot, ``pos`` is in micrometres, and ``phase_id`` identifies the named phase (zero when the
index supplies only its name). ``grain_id`` is present when supplied by the index. ``x`` holds the 16 fitted
integrated moments and ``volume`` their first component. ``polar_rotation`` is the sample-frame
rotation applied on the left of the indexed orientation. ``effective_strain`` holds
:math:`C^{-1/2}-I` from the measured mean reciprocal metric in the indexed sample axes, in
xx, yy, zz, yz, xz, xy order. Tension is positive and the shears are tensor components.
``ubi`` combines this rotation and effective direct stretch with the indexed UBI.

``rotation_sd`` gives the three principal rotation-vector component SDs in radians. ``strain_sd``
gives six dimensionless SDs in strain order. ``unresolved`` marks a flagged population, an undefined
physical readout or an unmeasurable component. Infinite SD denotes unavailable precision.
Read ``volume`` with its coupled ``volume_sd``. An ``empty`` slot has a finite SD
and its volume is at most 1.645 SD above zero (a one-sided 5% test).
An infinite volume SD leaves the test undecided. All slots retain their fitted values.
A fitted zero has undefined strain and orientation. Its volume SD describes how much
light could be added with the last fitted template.
Regional SDs include the change in mean if that template regains volume.
A block containing only zero-volume slots has undefined mean and infinite SD.
``not_converged`` marks a fit that missed a stopping condition. Finite point values in flagged
directions describe the fitted projection. Inspect ``history`` (objective, full-step changes,
trials, inner PCG and timings), ``windows`` (row, branch, whitened residual and deficit fraction)
and ``provenance/results`` (status and counts).

Use ``--rebuild-after N`` to check the catalogue after N outer steps and at convergence.
Changed lit sources, merged memberships, neighbours or centres moving more than
``epsilon`` window SD trigger a fresh sparse reading. The outer budget covers all
passes. Inspect objectives within each ``history/passes`` group. The final estimate,
uncertainty and window residuals belong to the last fitted measurement. Its
``windows/centre`` vectors are in inverse angstroms in the sample frame.

The coupled noise calculation uses the accepted undamped linearisation. The reported SDs are the
sandwich under the recorded counts' variance (:eq:`rf-sandwich-floor`), not the inverse normal of the
working weights, whose one-count floor is not noise. Photons read by several overlapping windows enter
through ``--probes`` cell-level noise samples (:eq:`rf-cell-probes`), in the dense report too, so each SD
has a relative standard error of about sqrt(2/probes); raise ``--probes`` for a closer estimate.
``uncertainty`` records which covariance it used.
Both use the independent-window approximation. Dense reports store the moment covariance, its rank and null
directions. Matrix-free reports store the operator, whitener and preconditioner needed for subsequent
contrasts. Their precision estimates are conditional on numerical invertibility. A failed
inverse-solve check is recorded and yields infinite SDs. Shared photons across windows, calibration
error, missing sources and recording bias can all affect experimental precision.

:func:`anri.refine.diagnostics.maps` returns the rotation angle (radians), strain, SDs, presence and
flags on the index grid with a separate population-slot axis. In a large, similarly oriented grain
many voxel contrasts can be weak while the grain mean is precise. Use
:func:`anri.refine.diagnostics.resolution_map` with a strain SD target (default :math:`10^{-4}`)::

    from anri.refine import diagnostics
    maps = diagnostics.maps("sample_refine.h5")
    width = diagnostics.resolution_map("sample_refine.h5", block=4, labels=grain_ids)

Supply one region label per population if the index has no grain IDs. This example tests
squares of side 1, 2 and 4 voxels within each grain. It returns the smallest tested width at
which all six SDs meet the target, with NaN where none qualifies. Each volume-weighted
block mean includes cross-population covariance. The unfiltered point estimates remain available.
