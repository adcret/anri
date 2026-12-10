"""Joint-refinement validation from continuous Bragg events, independent of the moment operator.

Two known voxel positions scatter simultaneously. Both have an anisotropic distribution of small rotations,
different densities and different elastic strains. Six short rocking scans cover isolated reflections. Only
their detector cells, motor positions, reference reflections, and calibrated illumination go into the inversion.
"""

import numpy as np
import pytest
from scipy.linalg import polar
from scipy.spatial.transform import Rotation

from anri.refine import moments, rays


def _bragg(g, wavelength):
    """Solve 2 k_in . g_lab + |g|^2 = 0 for one branch of a z rotation, then intersect the outgoing ray."""
    x, y, z = g.T
    phase = np.arctan2(y, x)
    omega = np.arccos(-wavelength * np.sum(g**2, axis=1) / (2 * np.hypot(x, y))) - phase
    co, si = np.cos(omega), np.sin(omega)
    out = wavelength * np.column_stack((co * x - si * y, si * x + co * y, z))
    out[:, 0] += 1
    return omega, out


def detector_experiment(seed=17, contrast_deg=0.020, exposure=3000.0, *, axis=2, parallax=True, poisson=True,
                        correct_position=False):  # fmt: skip
    """Draw a scan about sample axis x/y/z (0/1/2). Matched parallax controls use expected counts."""
    rng = np.random.default_rng(seed)
    h = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    reference = 0.28 * Rotation.from_rotvec([0.38, -0.22, 0.3]).apply(h)
    xy = np.array([[0.37, 0.65], [-0.37, -0.65]])  # micrometres
    density = np.array([0.65, 1.25])
    dtys = np.array([-0.8, 0.0, 0.8])
    beam_sd = 0.65
    true_rotation = np.array([-0.5, 0.5]) * contrast_deg
    strain = 1e-6 * np.array([[[300, 75, 0], [75, -120, 0], [0, 0, 60]], [[-85, -25, 0], [-25, 240, 0], [0, 0, 25]]])
    wavelength, distance, pitch = 0.25, 2e6, 50.0
    origin, omega_step = 8192, 0.025
    geom = {"k_in_lab": [1.,0.,0.], "wavelength": wavelength, "pol_factor": 0.8,
            "frame": {"R_A": np.eye(3), "R_L": np.eye(3)}, "det_trans": [[0,0,1],[0,pitch,0],[pitch,0,0]],
            "beam_cen_shift": [-origin,-origin,0], "x_distance_shift": [distance,0,0]}  # fmt: skip

    # A three-cell mixture with intrinsic spread primarily about an oblique axis. The paired rotations
    # have a symmetric mean. A noncommuting stretch can still affect the mean deformation's polar factor.
    tilt = rng.choice([-0.11, 0.0, 0.11], 2048) + rng.normal(0.0, 0.055, 2048)
    rv = np.outer(tilt, [0.8, 0.48, 0.36]) + rng.normal(0.0, 0.012, (len(tilt), 3))
    turns = Rotation.from_rotvec(np.r_[rv, -rv], degrees=True).as_matrix()
    n = len(turns)
    mean_turn = Rotation.from_rotvec(true_rotation[:, None] * np.eye(3)[axis], degrees=True).as_matrix()
    stretch_inv = np.linalg.inv(np.eye(3) + strain)
    polar_truth = np.stack([polar(F)[0] for F in mean_turn @ turns.mean(axis=0) @ stretch_inv])
    total_counts = 0
    sums, coefficients = [], []
    for ref in reference:
        om_ref = _bragg(ref[None], wavelength)[0][0]
        y_ref = xy @ [np.sin(om_ref), np.cos(om_ref)]
        x_ref = xy @ [np.cos(om_ref), -np.sin(om_ref)]
        # A finite Gaussian pencil beam scans infinitesimal test volumes. The inverse uses the beam at the
        # indexed orientation. The generating beam is evaluated at every sub-volume's actual Bragg angle.
        nominal = np.exp(-0.5 * ((dtys[:, None] + y_ref) / beam_sd) ** 2)
        contributions = [[] for _ in dtys]
        for k in range(2):
            g = (turns @ np.linalg.solve((np.eye(3) + strain[k]).T, ref)) @ mean_turn[k].T
            om, out = _bragg(g, wavelength)
            co, si = np.cos(om), np.sin(om)
            x = co * xy[k, 0] - si * xy[k, 1]
            y = si * xy[k, 0] + co * xy[k, 1]
            # PSF draws and frame bins integrate the continuous events into observed detector cells.
            flight_x = distance - x if parallax else distance
            slow = np.rint(origin + flight_x * out[:, 2] / out[:, 0] / pitch + rng.normal(0.0, 0.8, n))
            frame = np.floor(np.degrees(om) / omega_step).astype(int)
            lp = (0.9 * (1 - out[:, 1] ** 2) + 0.1 * (1 - out[:, 2] ** 2)) / abs(out[:, 1])
            horizontal_blur = rng.normal(0.0, 0.8, n)
            for r, dty in enumerate(dtys):
                transverse = y + dty if parallax else 0.0
                fast = np.rint(origin + (flight_x * out[:, 1] / out[:, 0] + transverse) / pitch + horizontal_blur)
                illumination = np.exp(-0.5 * ((y + dty) / beam_sd) ** 2)
                lam = exposure * density[k] / n * lp * illumination
                contributions[r].append((np.column_stack((frame, slow, fast)).astype(int), lam))
        for r, parts in enumerate(contributions):
            cells, inverse = np.unique(np.concatenate([keys for keys, _ in parts]), axis=0, return_inverse=True)
            lam = np.bincount(inverse, weights=np.concatenate([light for _, light in parts]))
            counts = rng.poisson(lam) if poisson else lam
            total_counts += counts.sum()
            frame, s, f = cells.T
            # The detector gives one count per cell after summing all populations. Use a fixed-size block
            # so all reflections and dty rows share the two compiled kernels.
            chunks = []
            for start in range(0, len(cells), 512):
                stop = min(start + 512, len(cells))
                idx = np.minimum(np.arange(start, start + 512), stop - 1)
                g, value = moments.cell_readings(s[idx], f[idx], (frame[idx] + 0.5) * omega_step, counts[idx], geom)
                chunks.append(np.asarray(moments.window_statistics(g, value, ref, np.arange(512) < stop - start)))
            sums.append(np.sum(chunks, axis=0))
            if correct_position:
                # Only indexed positions, the scan motors and the unstrained reference enter the model.
                origins = np.column_stack((x_ref, y_ref + dtys[r], np.zeros(2)))
                response = rays.position_design(
                    np.broadcast_to(ref, origins.shape), nominal[r], ref, origins, np.full(2, np.degrees(om_ref)), geom
                )
            else:
                response = rays.design(ref, nominal[r], ref)
            coefficients.append(np.asarray(response))
    result = rays.fit(np.array(coefficients), sums)
    fitted_turn = Rotation.from_matrix(np.asarray(result["polar_rotation"]))
    truth = Rotation.from_matrix(polar_truth)
    fitted_strain = np.asarray(result["effective_strain"])
    return {
        "true_rotation": true_rotation,
        "fitted_rotation": fitted_turn.as_rotvec(degrees=True),
        "true_contrast": (truth[1] * truth[0].inv()).as_rotvec(degrees=True),
        "fitted_contrast": (fitted_turn[1] * fitted_turn[0].inv()).as_rotvec(degrees=True),
        "true_strain": strain,
        "fitted_strain": np.array(fitted_strain),
        "rank": int(result["rank"]),
        "counts": total_counts,
    }


def test_joint_from_detector_cells():
    result = detector_experiment()
    assert result["rank"] == 2 * 16
    # Recovery targets for this phantom: both shifts to within one quarter of their separation
    # and elastic strains to within 50 microstrain. Not a tolerance on a mathematical identity.
    np.testing.assert_allclose(result["fitted_rotation"][:, 2], result["true_rotation"], rtol=0, atol=0.005)
    np.testing.assert_allclose(result["fitted_strain"], result["true_strain"], rtol=0, atol=50e-6)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_small_signed_rotation(axis):
    result = detector_experiment(axis=axis, contrast_deg=0.002, correct_position=True)
    assert result["rank"] == 32
    # Resolve the sign and direction in a single scan to within half the planted contrast on each axis.
    np.testing.assert_allclose(result["fitted_contrast"], result["true_contrast"], rtol=0, atol=0.001)
    np.testing.assert_allclose(result["fitted_strain"], result["true_strain"], rtol=0, atol=50e-6)


def test_position_correction_on_mixed_photons():
    origin = detector_experiment(parallax=False, poisson=False)
    position = detector_experiment(poisson=False)
    corrected = detector_experiment(poisson=False, correct_position=True)
    # Matched source events have the same residual detector blur and discretisation in expectation.
    # Recover at least half the position-induced tensor shift on this binned phantom.
    before = np.linalg.norm(position["fitted_strain"] - origin["fitted_strain"])
    after = np.linalg.norm(corrected["fitted_strain"] - origin["fitted_strain"])
    assert before > 5e-6
    assert after < before / 2


def test_unresolved_populations():
    # Identical ray coefficients for two entries leave their difference invisible.
    dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]])
    A = np.asarray(rays.design(dirs[:, None, :], np.ones((6, 2)), dirs[:, None, :]))
    result = rays.fit(A, A[..., 0].sum(axis=1))
    assert int(result["rank"]) == 16
    assert not np.any(result["determined"])
    assert np.isnan(result["polar_rotation"]).all()
    assert np.isnan(result["effective_strain"]).all()
    # With one reflection missing, the mean is known even though the full metric is ambiguous.
    A = A[:-1, :1]
    result = rays.fit(A, A[:, 0, :, 0])
    assert np.isfinite(result["polar_rotation"]).all()
    assert np.isnan(result["effective_strain"]).all()


def test_measured_contrast_of_unresolved_sources():
    # One row measures only the sum of the two populations' volumes. A covariance and signed
    # measurement weights must propagate in the original units even after whitening.
    A = np.zeros((1, 2, 5, 16))
    A[0, :, 0, 0] = 1
    data = np.array([[8.0, 0, 0, 0, 0]])
    fit = rays.fit(A, data, whitener=(np.eye(5) * 0.25)[None])
    q = np.zeros((2, 16))
    q[:, 0] = 1
    cov = np.diag([4.0, 1.0, 1.0, 1.0, 1.0]).reshape(1, 5, 1, 5)
    bound = np.array([[0.5, 0, 0, 0, 0]])
    both = rays.contrast(fit, q, cov, bound)
    assert both["determined"]
    # SVD and multiplication operate on an 32-column matrix with one nonzero singular direction.
    np.testing.assert_allclose(
        [both["estimate"], both["standard_error"], both["bias_bound"]],
        [8, 2, 0.5],
        atol=32 * np.finfo(float).eps * 8,
        rtol=0,
    )
    q[1, 0] = -1
    diff = rays.contrast(fit, q, cov, bound)
    assert not diff["determined"] and np.isnan(diff["estimate"])
