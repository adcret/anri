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
Angular precision and strain precision depend on the data. A large block needs a different, sparse
solver. The source catalogue and windows for a whole experimental indexed map are currently external
inputs.

The simulated scan contains no threshold loss. An experimental sparse scan requires the acquisition's
monitor, threshold, grouping, gaps, saturation and background to be accounted for. The scan reader
returns the observed moments. The block solver expects statistics comparable to the supplied source model.
Use the same detector support for the model. Forming the full statistics on incomplete sparse light can bias
a direction that looks precise from its photon count. Absolute strain also requires an independently
calibrated geometry, wavelength and reference lattice.

Reading an answer
-----------------

Inspect ``status``, ``changes``, ``rank``, ``singular_values``, ``determined`` and the residuals.
The polar rotation composes on the left of the indexed orientation. Effective strain is the right
stretch of the mean reciprocal metric minus the identity in the sense of :eq:`rf-effective-stretch`.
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
