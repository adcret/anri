"""Finite-block Fourier contrasts and eight-seed region error bars of the merged-window refiner.

Run ``python -m tests.unit.refine.study_modes`` for the tables and summary. Select one
experiment with ``--part lattice --n 12``, ``--part bed`` or ``--part shear``. The
standalone ``--part summary`` reads the saved results without rerunning the fits.
For the ring tables run ``--part rings --n 8`` (the four nested ring counts) and
``--part rings --n 8 --rings 10 --dty-step .5`` (two counts). On 12×12 use
``--part rings --n 12 --rings 10`` with each dty step. Run ``--part rings-control``
for the discrete-cell check, then ``--part rings-summary`` for tables and plotting bins.
Each Fourier coefficient is a unit-norm contrast on the finite square. Averaging the covariance
at equal toroidal lags gives exactly the diagonal blocks of F C F*, even for a nonstationary C.
The fit itself uses open boundaries. This rectangular aperture mixes neighbouring frequencies.
The DC coefficient is sqrt(number of voxels) times the mean. Fourier variances are E|delta y|².
"""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from unittest.mock import patch

import jax
import numpy as np
from Dans_Diffraction import Crystal
from scipy import linalg, sparse
from scipy.spatial.transform import Rotation

from anri import utils
from anri.crystal import structure
from anri.fwd.render import _phase_jax, make_row
from anri.io.imaged11 import motor_grid
from anri.io.params import HC
from anri.maths.rotation import rot_z
from anri.maths.utils import float64
from anri.refine import catalogue, reading, report, solve
from tests.unit.refine import study_bed
from tests.unit.refine.bed import _map_inputs, _render_window, expected_cells

OUTPUT = Path("/private/tmp/anri-refine-modes.json")
RINGS_OUTPUT = Path("/private/tmp/anri-refine-rings.json")
PHYSICAL = ["w_k", "w_xi", "w_z", "e_kk", "e_xixi", "e_zz", "e_xiz", "e_kz", "e_kxi"]
COMBINATIONS = ["e_kk", "e_zz", "e_kz", "w_xi", "e_kxi-w_z", "e_xiz+w_k", "e_xixi", "e_kxi+w_z", "e_xiz-w_k"]
COMPONENTS = ["wx", "wy", "wz", "xx", "yy", "zz", "yz", "xz", "xy"]
PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))
START = perf_counter()


def log(message):
    print(f"{perf_counter() - START:7.1f}s {message}", flush=True)


def save(key, value, path=OUTPUT):
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    tmp.replace(path)


def clean_lattice(n, scan, *, rings=5, dty_step=None):
    # Use the first indexed bed orientation. This fixes the orientation before inspecting any variances.
    step = (0.5 if scan == "half_step" else 1.0) if dty_step is None else dty_step
    if not np.isfinite(step) or step <= 0:
        raise ValueError("dty_step must be finite and positive")
    bed = _map_inputs(0, 7, 400, (-180, 180), 0.05, rings=rings)
    side = np.arange(n) - (n - 1) / 2
    xx, yy = np.meshgrid(side, side, indexing="ij")
    pos = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(n * n)))
    refs = np.repeat(bed["reference_ubi"][:1], n * n, axis=0)
    entries = {
        "ubi": refs,
        "pos": pos,
        "density": np.ones(n * n),
        "sig_rot": np.full(n * n, bed["entries"]["sig_rot"][0]),
    }
    # Full projected diagonal plus the bed's two beam-width margin on each side.
    edge = int(np.ceil((n - 1) / np.sqrt(2))) + 2
    if scan == "four_rings":
        keep = np.sum(bed["hkls"] ** 2, axis=1) < 12
        bed.update(hkls=bed["hkls"][keep], f2=bed["f2"][keep])
    if scan == "48keV":
        # Synthetic scan: retain the relative bandwidth, PSF and all aperture dimensions.
        wavelength = HC / 48.0
        geom = bed["geom"]
        geom["sig_wavelength"] *= wavelength / geom["wavelength"]
        geom["wavelength"] = wavelength
        crystal = Crystal(str(Path(__file__).resolve().parents[2] / "data/cif/Fe_fcc.cif"))
        f2 = structure.structure_factors(crystal, bed["hkls"], wavelength)
        bed["f2"] = 400 * f2 / f2.max()
    bed["f2"] *= step
    angle = 90 if scan == "half_turn" else 180
    omega, dty = motor_grid((-angle, angle), 0.05, (-edge, edge), step)
    bed.update(
        entries=entries,
        reference_ubi=refs,
        pos=pos,
        grain=np.zeros(n * n, int),
        cell=np.zeros(n * n, int),
        omega=omega,
        dty=dty,
    )
    if dty_step is not None:
        bed["ybinedges"] = np.r_[dty[:, 0] - step / 2, dty[-1, 0] + step / 2]
    bed["window"] = _render_window(bed, 0.05)
    return bed


def contrasts(kx, ky):
    # Columns map the nine global readouts into local sample axes (k, xi, z).
    angle = np.arctan2(ky, kx) if kx or ky else 0.0
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    tensors = np.zeros((6, 3, 3))
    tensors[:, PACK[0], PACK[1]] = tensors[:, PACK[1], PACK[0]] = np.eye(6)
    rotated = basis @ tensors @ basis.T
    rotate = np.zeros((9, 9))
    rotate[:3, :3] = basis
    rotate[3:, 3:] = rotated[:, PACK[0], PACK[1]].T
    wk, wxi, wz, kk, xixi, zz, xiz, kz, kxi = np.eye(9)
    named = np.stack((kk, zz, kz, wxi, kxi - wz, xiz + wk, xixi, kxi + wz, xiz - wk))
    return rotate, named


def fourier_blocks(cov, n, jac, aperture=None):
    # All voxels have the same unit-volume identity readout Jacobian.
    p = n * n
    physical = np.einsum("ia,pasb,jb->pisj", jac, cov.reshape(p, 16, p, 16), jac, optimize=True)
    x, y = np.indices((n, n)).reshape(2, p)
    lag = (x[:, None] - x) % n * n + (y[:, None] - y) % n
    average = np.zeros((p, 9, 9))
    pairs = physical.transpose(0, 2, 1, 3)
    norm2 = p
    if aperture is not None:
        pairs = pairs * (aperture[:, None] * aperture)[..., None, None]
        norm2 = aperture @ aperture
    np.add.at(average, lag.ravel(), pairs.reshape(-1, 9, 9) / norm2)
    return np.fft.fftn(average.reshape(n, n, 9, 9), axes=(0, 1))


def spectrum(result, n, fwhm, pitch):
    x = np.eye(1, 16)
    jac = np.asarray(report.readout_jacobian(x))[0]
    blocks = fourier_blocks(result["matrix"], n, jac)
    null = result["null"].reshape(n, n, 16, -1)
    null_fourier = np.fft.fftn(null, axes=(0, 1), norm="ortho")
    frequencies = np.fft.fftfreq(n, d=pitch / fwhm)
    modes = []
    print(
        "kx ky cycles/FWHM | inverse T² | six seen and three weak variances (rad², strain²) | weak/seen | top eigenmode"
    )
    for i, kx in enumerate(frequencies):
        for j, ky in enumerate(frequencies):
            rot, named = contrasts(kx, ky)
            physical = rot @ blocks[i, j] @ rot.T
            physical = (physical + physical.conj().T) / 2
            variances = np.diag(named @ physical @ named.T).real
            normalized = variances / np.sum(named**2, axis=1)
            eig, vectors = np.linalg.eigh(physical)
            vectors = vectors[:, ::-1][:, :3].T.copy()
            main = np.argmax(abs(vectors), axis=1)
            vectors *= np.exp(-1j * np.angle(vectors[np.arange(3), main]))[:, None]
            weak_basis = named[6:] / np.linalg.norm(named[6:], axis=1)[:, None]
            overlap = np.sum(abs(vectors @ weak_basis.T) ** 2, axis=1)
            target = named @ rot @ jac
            known = np.linalg.norm(target @ null_fourier[i, j], axis=1) <= (
                16 * n * n * np.finfo(float).eps * np.linalg.norm(target, axis=1)
            )
            f = np.hypot(kx, ky)
            inv_t2 = np.exp(np.pi**2 * f**2 / (2 * np.log(2)))
            ratio = variances[6:].mean() / variances[:6].mean()
            mode = {
                "k": [kx, ky],
                "radius": f,
                "degrees": np.rad2deg(np.arctan2(ky, kx)),
                "inv_T2": inv_t2,
                "physical_variance": physical.diagonal().real.tolist(),
                "variance": variances.tolist(),
                "estimable": known.tolist(),
                "weak_seen": ratio,
                "unit_weak_seen": normalized[6:].mean() / normalized[:6].mean(),
                "eigenvalues": eig[::-1].tolist(),
                "top3_real": vectors.real.tolist(),
                "top3_imag": vectors.imag.tolist(),
                "top3_weak_fraction": overlap.tolist(),
            }
            modes.append(mode)
            terms = np.argsort(abs(vectors[0]))[-2:][::-1]
            mixture = " ".join(f"{vectors[0, t]:+.2f}{PHYSICAL[t]}" for t in terms)
            print(f"{kx:6.3f} {ky:6.3f} {inv_t2:6.2f}", *(f"{v:.2e}" for v in variances), f"{ratio:7.2f} {mixture}")
    return modes


def lattice(n, scan):
    bed = clean_lattice(n, scan)
    log(f"{n}×{n} lattice, {scan}, {len(bed['omega'])} translations, support {bed['window']}, assemble at truth")
    entries = bed["entries"]
    system = catalogue.assemble(
        entries["ubi"],
        entries,
        bed["hkls"],
        bed["f2"],
        bed["omega"],
        bed["dty"],
        bed["geom"],
        bed["det_shape"],
        bed["window"],
        1e-7,
        32,
        0.025,
        6,
        etacut=0,
    )
    log(f"{len(system['src'])} lit entries, {len(system['nbr'])} merged windows; render and read expected counts")

    photons = 0.0

    def chunks():
        # Per-cell Poisson variances and readings are both linear in lambda: incoherent
        # reflection groups can be streamed separately without changing either statistic.
        nonlocal photons
        for ids in np.array_split(np.arange(len(bed["hkls"])), int(np.ceil(len(bed["hkls"]) / 12))):
            for chunk in expected_cells({**bed, "hkls": bed["hkls"][ids], "f2": bed["f2"][ids]}):
                photons += chunk[-1].sum()
                yield chunk

    stats, var = reading.map_statistics(chunks(), bed["geom"], system, len(bed["omega"]), 6, 4096)
    w = np.asarray(solve.whiteners(var, stats, system["centre"], system["wcov"]))
    log(f"form coupled normal and inverse for {16 * n * n} integrated moments")
    result = report.covariance(system, np.zeros((n * n, 15)), w.swapaxes(1, 2) @ w)
    used, ix = np.unique(system["refl"][system["src"]], return_index=True)
    sin2 = (float(bed["geom"]["wavelength"]) * np.linalg.norm(system["g0"][system["src"][ix]], axis=1) / 2) ** 2
    rings = []
    index2 = np.sum(bed["hkls"][used] ** 2, axis=1)
    for shell in np.unique(index2):
        mask = index2 == shell
        rings.append(
            {"h2": int(shell), "hkls": int(mask.sum()), "theta_deg": np.rad2deg(np.arcsin(np.sqrt(sin2[mask].mean())))}
        )
    fwhm = float(bed["geom"]["sig_beam"]) * np.sqrt(8 * np.log(2))
    answer = {
        "n": n,
        "scan": scan,
        "photons": photons,
        "energy_keV": HC / bed["geom"]["wavelength"],
        "dty_step_um": float(bed["dty"][1, 0] - bed["dty"][0, 0]),
        "fluence": float(bed["f2"].max()),
        "omega_range_deg": [bed["omega"][0, 0] - 0.025, bed["omega"][0, -1] + 0.025],
        "rank": result["rank"],
        "normal_rank": result["normal_rank"],
        "design_tolerance": result["design_tolerance"],
        "dimension": 16 * n * n,
        "scaled_rank_tolerance": result["scaled_tolerance"],
        "window": list(bed["window"]),
        "windows": len(stats),
        "lit": len(system["src"]),
        "orientation_ubi": entries["ubi"][0].tolist(),
        "rings": rings,
        "fwhm_um": fwhm,
        "pitch_um": 1.0,
        "inverse_mean_sin2": 1 / sin2.mean(),
        "inverse_f2_weighted_sin2": 1 / np.average(sin2, weights=bed["f2"][used]),
        "components": PHYSICAL,
        "contrasts": COMBINATIONS,
        "convention": "Unitary DFT, open fitted square, all toroidal lags averaged. At DC k axis = x. "
        "Nyquist axes use the negative fftfreq representative. variance gives the literal named contrasts, "
        "unit_weak_seen compares unit-length contrasts. Variances are projected wherever estimable is false. "
        "The three leading eigenvectors use the local physical axes in components.",
        "modes": spectrum(result, n, fwhm, 1.0),
    }
    log(
        f"rank {result['rank']}/{n * n * 16}; inverse mean sin² theta = {answer['inverse_mean_sin2']:.2f}; peak {study_bed.peak_gib():.2f} GiB"
    )
    save(f"lattice_{n}" if scan == "baseline" else f"lattice_{n}_{scan}", answer)


def fit_seed(bed, chunks):
    """Run the public fit and retain its actual final operator, before refine_map discards it."""
    frozen = []
    fit_catalogue = solve._fit_catalogue

    def observe(*args, **kwargs):
        fit, linearisation = fit_catalogue(*args, **kwargs)
        frozen.append(linearisation)
        return fit, linearisation

    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    with patch.object(solve, "_fit_catalogue", observe):
        fit = solve.refine_map(
            None,
            None,
            start,
            bed,
            bed["geom"],
            rel_width=0.025,
            reach=6,
            merge=0.25,
            etacut=0,
            epsilon=0.1,
            chunks=chunks,
            log=log,
        )
    if not fit["converged"] or np.any(fit["flagged"]):
        raise RuntimeError(f"unusable fit: {fit['status']}, {np.count_nonzero(fit['flagged'])} flagged")
    return fit, report.covariance(*frozen[0])


def bed_shear():
    bed = _map_inputs(0, 11, 400, (-180, 180), 0.05)
    bed["window"] = _render_window(bed, 0.05)
    log("81 populations, full turn, Poisson seed 0, xy shear against truth")
    fit, cov = fit_seed(bed, study_bed.poisson(expected_cells(bed), 0))
    truth = 1e6 * bed["true_strain"][:, 0, 1]
    voxel = report.region_means(fit, np.arange(len(truth)), cov)
    grain = report.region_means(fit, bed["grain"], cov)
    planted = np.array([truth[bed["grain"] == g].mean() for g in grain["labels"]])
    result: dict = {}
    for level, y, r in (("voxel", truth, voxel), ("grain", planted, grain)):
        error = 1e6 * r["mean"][:, -1] - y
        sd = 1e6 * r["mean_sd"][:, -1]
        result[level] = {
            "truth_rms": float(np.linalg.norm(y) / np.sqrt(y.size)),
            "error_rms": float(np.linalg.norm(error) / np.sqrt(y.size)),
            "sd_rms": float(np.linalg.norm(sd) / np.sqrt(y.size)),
            "rms_z": float(np.linalg.norm(error / sd) / np.sqrt(y.size)),
            "truth": y.tolist(),
            "error": error.tolist(),
            "sd": sd.tolist(),
        }
        print(
            level,
            "xy truth, fitted error, predicted SD (microstrain), standardised RMS",
            *(f"{result[level][k]:.4g}" for k in ("truth_rms", "error_rms", "sd_rms", "rms_z")),
        )
    result.update(seed=0, rank=cov["rank"], grain_labels=bed["grain"].tolist())
    save("bed_81_xy", result)


def bed_runs():
    bed = _map_inputs(0, 7, 400, (-90, 90), 0.05)
    bed["window"] = _render_window(bed, 0.05)
    grain = bed["grain"]
    labels, membership = np.unique(grain, return_inverse=True)
    truth = np.column_stack(
        (Rotation.from_matrix(bed["true_rotation"]).as_rotvec(), bed["true_strain"][:, PACK[0], PACK[1]])
    )
    volume = bed["entries"]["density"]
    truth_mean = np.stack([np.average(truth[grain == g], weights=volume[grain == g], axis=0) for g in labels])
    target = {"grain": truth_mean, "deviation": truth - truth_mean[membership], "voxel": truth}
    units = np.array([180 / np.pi] * 3 + [1e6] * 6)
    seeds: list[dict] = []
    log("Render n=7 truth once, storing the original sweep and cell order for all eight Poisson seeds")
    with ExitStack() as stack:
        files = []
        for chunk in expected_cells(bed):
            sweep = stack.enter_context(TemporaryFile())
            np.savez(sweep, *chunk)
            files.append(sweep)
        for seed in range(8):
            log(f"Poisson seed {seed}")
            counts = study_bed.poisson(study_bed.stored_chunks(files), seed)
            fit, cov = fit_seed(bed, counts)
            r = report.region_means(fit, grain, cov)
            individual = report.region_means(fit, np.arange(len(grain)), cov)
            run = {
                "seed": seed,
                "rank": cov["rank"],
                "dimension": fit["x"].size,
                "grain_cov": (r["mean_cov"] * units[:, None] * units).tolist(),
                "volume": np.asarray(fit["x"])[:, 0].tolist(),
            }
            for name, value, sd in (
                ("grain", r["mean"], r["mean_sd"]),
                ("deviation", r["deviation"], r["deviation_sd"]),
                ("voxel", individual["mean"], individual["mean_sd"]),
            ):
                error = (value - target[name]) * units
                run[name] = {"error": error.tolist(), "sd": (sd * units).tolist()}
            seeds.append(run)
    calibration = {}
    precision = {}
    print("population group | component | standardised mean RMS | physical RMS error / predicted SD [deg, microstrain]")
    for name in target:
        err, sd = (np.array([r[name][key] for r in seeds]) for key in ("error", "sd"))
        z = np.divide(err, sd, out=np.full_like(err, np.nan), where=(sd > 0) & np.isfinite(sd))
        mean = np.nanmean(z, axis=(0, 1))
        rms = np.sqrt(np.nanmean(z**2, axis=(0, 1)))
        err_rms, sd_rms = (np.sqrt(np.mean(a**2, axis=(0, 1))) for a in (err, sd))
        calibration[name] = {
            "mean_z": mean.tolist(),
            "rms_z": rms.tolist(),
            "n_z": np.isfinite(z).sum((0, 1)).tolist(),
            "error_rms": err_rms.tolist(),
            "sd_rms": sd_rms.tolist(),
        }
        for comp, vals in zip(COMPONENTS, zip(mean, rms, err_rms, sd_rms)):
            print(f"{name:10} {comp:2}", *(f"{v:9.4g}" for v in vals))
        precision[name] = {}
        objects = labels if name == "grain" else grain
        for g in [*labels, "all"]:
            mask = objects == g if g != "all" else np.ones(len(objects), bool)
            # Rotation-vector magnitude RMS and strain component RMS, as in the original bed study.
            precision[name][str(g)] = {key: list(study_bed.rms(a[:, mask])) for key, a in (("error", err), ("sd", sd))}
    print("grain | fitted grain mean / single voxel | predicted rotational RMS deg / strain-component RMS microstrain")
    for g in precision["grain"]:
        print(g, *[f"{v:.5g}" for name in ("grain", "voxel") for v in precision[name][g]["sd"]])
    save(
        "bed",
        {
            "components": COMPONENTS,
            "units": ["degree"] * 3 + ["microstrain"] * 6,
            "seeds": seeds,
            "grain": grain.tolist(),
            "region_labels": labels.tolist(),
            "true_mean": (truth_mean * units).tolist(),
            "position_um": bed["pos"].tolist(),
            "calibration": calibration,
            "precision": precision,
            "configuration": {
                "n": 7,
                "phantom_seed": 0,
                "fluence": 400,
                "omega": [-90, 90],
                "step": 0.05,
                "reach": 6,
                "merge": 0.25,
                "rel_width": 0.025,
                "epsilon": 0.1,
                "etacut": 0,
            },
        },
    )
    log(f"Eight fits completed, peak {study_bed.peak_gib():.2f} GiB")


def summary():
    data = json.loads(OUTPUT.read_text())
    base = data["lattice_8"]
    modes = base["modes"]
    nonzero = modes[1:]
    ratio = [m["weak_seen"] for m in nonzero]
    dc = modes[0]["physical_variance"]
    by_k = {tuple(m["k"]): m for m in modes}
    low, high = by_k[0.125, 0], by_k[-0.5, 0]
    seen_rise = np.mean(high["variance"][:6]) / np.mean(low["variance"][:6])
    transfer_rise = high["inv_T2"] / low["inv_T2"]
    oblique = by_k[-0.25, 0.375]
    gains = {}
    print("scan change | median gain in SD across nonzero k (before/after), min and max | expected photons after")
    changes = {
        "four_rings": "four rings to five",
        "half_turn": "half turn to full",
        "half_step": "1 to 0.5 FWHM dty",
        "48keV": "54 to 48 keV",
    }
    for scan, change in changes.items():
        other = data["lattice_8_" + scan]
        before, after = (other, base) if scan in ("four_rings", "half_turn") else (base, other)
        # Compare the RMS SD of the three named weak combinations at the same k.
        pair = list(zip(before["modes"][1:], after["modes"][1:]))
        if any(a["k"] != b["k"] or not all(a["estimable"] + b["estimable"]) for a, b in pair):
            raise ValueError("scan comparison requires matching and estimable Fourier contrasts")
        gain = [np.sqrt(np.mean(a["variance"][6:]) / np.mean(b["variance"][6:])) for a, b in pair]
        gains[scan] = {"change": change, "median": float(np.median(gain)), "min": min(gain), "max": max(gain)}
        print(f"{change:20} {np.median(gain):8.3f} {min(gain):8.3f} {max(gain):8.3f} {after['photons']:12.0f}")
    g = {k: v["median"] for k, v in gains.items()}
    large = data["lattice_12"]
    bed = data["bed"]
    cal = bed["calibration"]
    region, voxel = (bed["precision"][k]["all"] for k in ("grain", "voxel"))
    shear = data["bed_81_xy"]["voxel"]
    lines = [
        f"8×8 at truth, five rings and {sum(r['hkls'] for r in base['rings'])} observed hkls. Coupled rank {base['rank']}/{base['dimension']}.",
        f"All nine DC readouts are estimable. Their largest/smallest component SD ratio is {np.sqrt(max(dc) / min(dc)):.2f} in radians and unit strain.",
        f"The ring prediction is {base['inverse_mean_sin2']:.1f} (equal hkls) or {base['inverse_f2_weighted_sin2']:.1f} (structure-factor weights).",
        f"Nonzero weak/seen variance ratio spans {min(ratio):.2f}–{max(ratio):.0f}, median {np.median(ratio):.2f}. At 0.125 cycles/FWHM it is {low['weak_seen']:.0f} along x and {by_k[0, 0.125]['weak_seen']:.0f} along y.",
        (
            f"The highest-variance eigenvector has >90% squared projection on the weak subspace at "
            f"{sum(m['top3_weak_fraction'][0] > 0.9 for m in nonzero)}/{len(nonzero)} frequencies. "
            f"At (−0.25, 0.375) its leading terms are {oblique['top3_real'][0][3]:+.2f} e_kk "
            f"{oblique['top3_real'][0][8]:+.2f} e_kxi and its weak fraction is {oblique['top3_weak_fraction'][0]:.1%}."
        ),
        f"Along x from 0.125 to 0.5 cycles/FWHM the six seen variances grow on average by {seen_rise:.0f}× (ratio of means). Beam transfer alone gives {transfer_rise:.2f}×, or {4 * transfer_rise:.1f}× with the frequency factor in lim-mu.",
        f"12×12 gives normal rank {large['normal_rank']}/{large['dimension']} and whitened-design rank {large['rank']}/{large['dimension']}. Its median nonzero weak/seen ratio is {np.median([m['weak_seen'] for m in large['modes'][1:]]):.2f}.",
        f"Eight n=7 seeds give grain/voxel predicted rotation SD {region['sd'][0]:.6f}°/{voxel['sd'][0]:.6f}° and strain SD {region['sd'][1]:.2f}/{voxel['sd'][1]:.2f} microstrain.",
        f"Grain/voxel observed rotation RMS is {region['error'][0]:.6f}°/{voxel['error'][0]:.6f}°, and strain RMS {region['error'][1]:.2f}/{voxel['error'][1]:.2f} microstrain.",
        f"Standardised RMS across components ranges from {min(cal['grain']['rms_z']):.2f} to {max(cal['grain']['rms_z']):.2f} for grain means, {min(cal['deviation']['rms_z']):.2f} to {max(cal['deviation']['rms_z']):.2f} for deviations. Singleton deviations are exactly zero.",
        f"The 81-voxel seed-0 xy shear has planted RMS {shear['truth_rms']:.1f}, fitted error {shear['error_rms']:.1f}, predicted SD {shear['sd_rms']:.1f} microstrain and standardised RMS {shear['rms_z']:.2f}.",
        f"Median weak SD gains on 8×8 are {g['four_rings']:.2f}× adding 222, {g['48keV']:.2f}× at 48 vs 54 keV, {g['half_step']:.2f}× at half the dty step and {g['half_turn']:.2f}× for a full vs half turn.",
    ]
    paragraph = (
        f"On this bed, use one-voxel differences with their coupled errors. Grain means give "
        f"{voxel['sd'][0] / region['sd'][0]:.1f}× smaller rotation SD and {voxel['sd'][1] / region['sd'][1]:.1f}× "
        "smaller strain SD. On the clean lattice, halving dty from 1 to 0.5 beam FWHM at half the "
        f"fluence per row improved the weak SD by {gains['half_step']['min']:.1f}–{gains['half_step']['max']:.1f}× "
        "across directions and frequencies. Adding 222 gives more views. The full turn doubles exposure "
        "and repeats the Friedel rays. The energy comparison holds the synthetic optics, detector, relative "
        "bandwidth and strongest pre-LP reflection fixed. The sin²θ prediction compares individual information "
        "columns. The map also fits the reciprocal metric independently of the first moment, and its ξξ term "
        "enters the radial statistic with amplitude proportional to sin²θ. Finite angular coverage, voxel "
        "sampling and the open aperture enter the coupled variances."
    )
    print("\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1)), paragraph, sep="\n\n")
    save("summary", {"lines": lines, "interpretation": paragraph, "weak_sd_gain": gains})


def ring_cells(sub):
    # Photon and within-window Poisson sums are linear in the incident light.
    for ids in np.array_split(np.arange(len(sub["hkls"])), int(np.ceil(len(sub["hkls"]) / 12))):
        yield from expected_cells({**sub, "hkls": sub["hkls"][ids], "f2": sub["f2"][ids]})


def ring_scan(n, rings, step):
    """Build the same merged catalogue, using the original five-ring support for its photons.

    Each five-ring band has its own render support. The global reader includes every
    window. Check both measured light and model neighbours for cross-band terms before
    taking nested subsets. Each subset calibrates its own one-count floor.
    """
    bed = clean_lattice(n, "baseline", rings=rings, dty_step=step)
    ent, geom = bed["entries"], bed["geom"]
    h2 = np.sum(bed["hkls"] ** 2, axis=1)
    shells, shell = np.unique(h2, return_inverse=True)
    band = shell // 5
    source = catalogue.sources(ent["ubi"], bed["hkls"])
    parts, subscans = [], []
    for group in np.unique(band):
        ids = np.flatnonzero(band == group)
        sub = {**bed, "hkls": bed["hkls"][ids], "f2": bed["f2"][ids]}
        sub["window"] = _render_window(sub, 0.05)
        log(f"{n}×{n}, dty {step:g}, rings {5 * group + 1}–{5 * group + 5}, render support {sub['window']}")
        local = catalogue.sources(ent["ubi"], sub["hkls"])
        lit = catalogue.lit_entries(
            ent,
            local,
            sub["hkls"],
            sub["f2"],
            bed["omega"],
            bed["dty"],
            geom,
            bed["det_shape"],
            sub["window"],
            1e-7,
            32,
            etacut=0,
        )
        s = lit["src"]
        lit["src"] = (local["pop"][s] * len(h2) + ids[local["refl"][s]]) * 2 + local["branch"][s]
        parts.append(lit)
        subscans.append(sub)
    lit = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    order = np.lexsort((lit["src"], lit["row"]))
    lit = {k: v[order] for k, v in lit.items()}
    win = catalogue.windows(lit, source, 0.025)
    nbr = catalogue.neighbours(lit, source, win, 7)
    system = {**source, **lit, **win, "nbr": nbr}
    lit_band = band[source["refl"][lit["src"]]]
    wband = np.empty(len(nbr), int)
    wband[win["win"]] = lit_band
    for start in range(0, len(nbr), 128):
        nb = nbr[start : start + 128]
        if np.any((nb >= 0) & (lit_band[nb] != wband[start : start + len(nb), None])):
            raise ValueError("nested ring subsets have cross-band model contributions")
    log(f"{len(lit_band)} lit entries, {len(nbr)} merged windows; read the expected Poisson counts")
    jax.clear_caches()
    gc.collect()
    stats = np.zeros((len(nbr), 5))
    var = np.zeros((len(nbr), 5, 5))
    photons = np.zeros(len(subscans))

    def cells(group, sub):
        for chunk in ring_cells(sub):
            photons[group] += chunk[-1].sum()
            yield chunk

    for group, sub in enumerate(subscans):
        measured, noise = reading.map_statistics(cells(group, sub), geom, system, len(bed["omega"]), 6, 1024)
        if np.any(measured[wband != group, 0] != 0):
            raise ValueError("nested ring subsets have cross-band measured light")
        stats += measured
        var += noise
        log(f"rings {5 * group + 1}–{5 * group + 5}: {photons[group]:.1f} photons")
        jax.clear_caches()
        gc.collect()
    return bed, shells, system, wband, stats, var, photons.tolist(), [s["window"] for s in subscans]


def ring_modes(result, n):
    """Unit-norm finite-square contrasts, with a second aperture on the same inverse."""
    if result["rank"] != 16 * n * n:
        raise ValueError("nonestimable moments: evaluate each contrast against the design null space")
    jac = np.asarray(report.readout_jacobian(np.eye(1, 16)))[0]
    whole = fourier_blocks(result["matrix"], n, jac)
    xy = np.indices((n, n))
    interior = ((xy > 0) & (xy < n - 1)).all(axis=0).ravel().astype(float)
    inside = fourier_blocks(result["matrix"], n, jac, interior)
    # Diagnostic for the single-orientation truth: strain from -sym(D), with the
    # identical unconstrained fitted covariance. The reported refiner strain uses E.
    first = jac.copy()
    first[3:] = 0
    for i, (a, b) in enumerate(zip(*PACK)):
        first[3 + i, 1 + 3 * a + b] -= 0.5
        first[3 + i, 1 + 3 * b + a] -= 0.5
    first_only = fourier_blocks(result["matrix"], n, first)

    def variance(block, transform):
        return np.diag(transform @ block @ transform.T).real

    freqs = np.fft.fftfreq(n)
    modes = []
    for i, kx in enumerate(freqs):
        for j, ky in enumerate(freqs):
            rotate, named = contrasts(kx, ky)
            transform = named @ rotate
            v, vi, vf = (variance(c[i, j], transform) for c in (whole, inside, first_only))
            modes.append(
                {
                    "k": [kx, ky],
                    "radius": np.hypot(kx, ky),
                    "variance": v.tolist(),
                    "interior_variance": vi.tolist(),
                    "first_moment_variance": vf.tolist(),
                    "weak_seen": v[6:].mean() / v[:6].mean(),
                }
            )
    blocks = {}
    ix, iy = xy.reshape(2, -1)
    for width in (1, 2, 4):
        if n % width:
            continue
        labels = (ix // width) * (n // width) + iy // width
        fit = {"x": np.broadcast_to(np.eye(1, 16), (n * n, 16))}
        sd = report.region_means(fit, labels, result)["mean_sd"]
        blocks[str(width)] = {
            "count": len(sd),
            "strain_component_rms_microstrain": 1e6 * np.sqrt(np.mean(sd[:, 3:] ** 2)),
            "by_component": (np.sqrt(np.mean(sd**2, axis=0)) * ([180 / np.pi] * 3 + [1e6] * 6)).tolist(),
        }
    return modes, blocks


def direct_response(bed, sys, anchor, reach):
    """Discrete rf-direct-anchor on each of the catalogue's original pairs."""
    win, slot = np.nonzero(sys["nbr"] >= 0)
    src = sys["src"][sys["nbr"][win, slot]]
    pop = sys["pop"][src]
    blocks = np.empty((len(src), 5, 16))
    ent, h, f = _phase_jax(bed["entries"], bed["hkls"], bed["f2"])
    for r, (omega, dty) in enumerate(zip(bed["omega"], bed["dty"])):
        row = make_row(omega, dty)
        for live, ids in catalogue._batches(np.flatnonzero(sys["wrow"][win] == r), 32):
            s, w = src[ids], win[ids]
            blocks[live] = np.asarray(
                study_bed.direct_pairs(
                    ent,
                    h,
                    f,
                    bed["geom"],
                    row,
                    omega,
                    bed["window"],
                    bed["det_shape"],
                    pop[ids],
                    sys["refl"][s],
                    sys["branch"][s],
                    sys["g0"][s],
                    sys["centre"][w],
                    sys["wcov"][w],
                    anchor[pop[ids]],
                    reach,
                )
            )[: len(live)]
    offsets = np.r_[0, np.cumsum(np.bincount(win, minlength=len(sys["nbr"])))]
    return sparse.bsr_matrix((blocks, pop, offsets), shape=(5 * len(sys["nbr"]), 16 * len(anchor))).tocsr()


def isolated_modes(a, w, n):
    """For a real Fourier basis U, invert (WAU).T (WAU) holding the other modes known.

    All 16 amplitudes and both quadratures are free. The complex Fourier variance
    is the mean of the two quadrature variances. Nyquist has just one real amplitude.
    """
    jac = np.asarray(report.readout_jacobian(np.eye(1, 16)))[0]
    out = []
    for axis, pos in enumerate(np.indices((n, n)).reshape(2, -1)):
        vs = []
        for freq in (1 / n, 0.5):
            phase = 2 * np.pi * freq * pos
            u = np.cos(phase)[:, None] if freq == 0.5 else np.column_stack((np.cos(phase), np.sin(phase)))
            u /= np.linalg.norm(u, axis=0)
            au = (a @ sparse.kron(u, np.eye(16), format="csr")).toarray()
            whitened = (w @ au.reshape(len(w), 5, -1)).reshape(5 * len(w), -1)
            _, sv, vt = linalg.svd(whitened, full_matrices=False)
            if sv[-1] <= max(whitened.shape) * np.finfo(float).eps * sv[0]:
                raise ValueError("the isolated mode is rank deficient")
            rot, named = contrasts(*((freq, 0) if axis == 0 else (0, freq)))
            read = np.kron(np.eye(u.shape[1]), named @ rot @ jac) @ vt.T / sv
            vs.append(np.sum(read**2, axis=1).reshape(-1, 9).mean(0))
        out.append(
            {
                "axis": "xy"[axis],
                "variance_low": vs[0].tolist(),
                "variance_high": vs[1].tolist(),
                "seen_growth": vs[1][:6].mean() / vs[0][:6].mean(),
            }
        )
    return out


def ring_control():
    """Isolate the Gaussian closure, the reciprocal-space weighting and other fitted Fourier modes."""
    n = 8
    anchor = np.zeros((n * n, 15))
    bed, _, system, _, stats, var, _, _ = ring_scan(n, 5, 1.0)
    for name, width in (("direct_cell_control", 1.0), ("flat_window_control", 1000.0)):
        # Hold the support fixed. At 1000 times the width each retained cell has
        # weight >= exp(-18/10^6). Keep the same physical one-count floor widths.
        reach = 6.0 / width
        sys = {**system, "wcov": system["wcov"] * width**2}
        if width != 1.0:
            stats, var = reading.map_statistics(ring_cells(bed), bed["geom"], sys, len(bed["dty"]), reach, 1024)
        log(f"{name}: directly sum the rendered cells")
        a = direct_response(bed, sys, anchor, reach)

        def responses(*_, design=a):
            for lo in range(0, design.shape[0] // 5, 128):
                yield lo, design[5 * lo : 5 * (lo + 128)]

        w = np.asarray(solve.whiteners(var, stats, sys["centre"], system["wcov"]))
        with patch.object(report, "_responses", responses):
            result = report.covariance(sys, anchor, w.swapaxes(1, 2) @ w)
        modes, block_sd = ring_modes(result, n)
        measured = {
            "n": n,
            "modes": modes,
            "blocks": block_sd,
            "width_multiplier": width,
            "known_other_modes": isolated_modes(a, w, n),
        }
        measured["axial"] = [axial_comparison(measured, axis) for axis in (0, 1)]
        save(name, measured, RINGS_OUTPUT)


def ring_cases(n, rings, step, levels):
    bed, shells, system, wband, stats, var, photons, windows = ring_scan(n, rings, step)
    for count in levels:
        select = wband < count // 5
        local = {**system, **{k: system[k][select] for k in ("centre", "wcov", "nbr")}}
        w = np.asarray(solve.whiteners(var[select], stats[select], local["centre"], local["wcov"]))
        log(f"{n}×{n}, {count} rings at {step:g} µm: invert {16 * n * n} coupled moments")
        result = report.covariance(local, np.zeros((n * n, 15)), w.swapaxes(1, 2) @ w)
        modes, blocks = ring_modes(result, n)
        h = bed["hkls"]
        allowed = h[np.sum(h**2, axis=1) <= shells[count - 1]]
        refl = np.unique(system["refl"][system["src"]])
        used = h[refl[refl < len(allowed)]]
        pairs = {min(tuple(v), tuple(-v)) for v in used}
        m, mp = len(used), len(pairs)
        info = {
            "n": n,
            "rings": count,
            "dty_step_um": step,
            "rows": len(bed["omega"]),
            "voxel_um": 1,
            "fwhm_um": 1,
            "energy_keV": 54,
            "pixel_um": 75,
            "distance_mm": 150,
            "det_shape": list(bed["det_shape"]),
            "strongest_pre_LP_per_row": float(bed["f2"].max()),
            "etacut": 0,
            "reach": 6,
            "rel_width": 0.025,
            "orientation_ubi": bed["reference_ubi"][0].tolist(),
            "render_support": windows[: count // 5],
            "h2": shells[:count].tolist(),
            "allowed_hkls": len(allowed),
            "observed_hkls": m,
            "friedel_pairs": mp,
            "D_first": 4 * mp / (3 * np.pi),
            "D_metric": 2 * mp / (3 * np.pi),
            "sampled_D_first": 4 * mp / (3 * np.pi * step),
            "sampled_D_metric": 2 * mp / (3 * np.pi * step),
            "views_L2": 2 * m / (np.pi * n),
            "views_L8": 8 * m / (np.pi * n),
            "rank": result["rank"],
            "normal_rank": result["normal_rank"],
            "dimension": 16 * n * n,
            "windows": int(select.sum()),
            "photons": sum(photons[: count // 5]),
            "photons_by_five_rings": photons[: count // 5],
            "modes": modes,
            "blocks": blocks,
        }
        save(f"{n}x{n}_{count}rings_{step:g}um", info, RINGS_OUTPUT)
        log(f"saved {n}×{n}, {count} rings, {step:g} µm, peak {study_bed.peak_gib():.2f} GiB")


def directional_modes(case):
    """First nonzero Fourier harmonic of the same direction is each column's denominator."""
    n = case["n"]
    modes = {tuple(np.rint(n * np.array(m["k"])).astype(int)): m for m in case["modes"]}
    for name, direction in (("x", (1, 0)), ("y", (0, 1)), ("xy", (1, 1)), ("x-y", (1, -1))):
        base = np.array(modes[direction]["variance"])[:6]
        for harmonic in range(1, n // 2 + 1):
            # The diagonal Nyquist corner has only one Fourier coefficient.
            if name == "x-y" and harmonic == n // 2:
                continue
            index = tuple((harmonic * a + n // 2) % n - n // 2 for a in direction)
            mode = modes[index]
            v = np.array(mode["variance"])
            yield name, harmonic, mode, (v[:6] / base).tolist()


def ring_tables(data, key, reference):
    case = data[key]
    scale = case["photons"] / reference
    case["equal_photon_variance_factor"] = scale
    modes = case["modes"]
    bins = {}
    for mode in modes:
        k = np.rint(case["n"] * np.array(mode["k"])).astype(int)
        bins.setdefault(int(k @ k), []).append(mode["variance"])
    radial = []
    baseline = np.median(bins[1], axis=0)[:6]
    for k2, values in sorted(bins.items()):
        v = np.asarray(values)
        median = np.median(v, axis=0)
        row = {
            "radius": np.sqrt(k2) / case["n"],
            "n_directions": len(v),
            "median_variance": median.tolist(),
            "equal_photon_median_variance": (scale * median).tolist(),
            "seen_growth": (median[:6] / baseline).tolist(),
            "weak_seen": np.mean(v[:, 6:]) / np.mean(v[:, :6]),
        }
        for dose, factor in (("raw", 1.0), ("equal_photons", scale)):
            sd = np.sqrt(factor * v)
            row[dose] = {
                name: {"microstrain": 1e6 * value, "degrees": np.rad2deg(value)}
                for name, value in (("median_seen_sd", np.median(sd[:, :6])), ("median_weak_sd", np.median(sd[:, 6:])))
            }
        radial.append(row)
    case["radial_bins"] = radial
    case["directions"] = []
    print(f"\n{key}   photons {case['photons']:.1f}, variance multiplier {scale:.6g}")
    print(
        "direction harmonic |k| | raw variances (six seen, three weak) | equal-photon variances | weak/seen | six variance growth factors"
    )
    for direction, harmonic, m, growth in directional_modes(case):
        v = np.array(m["variance"])
        equal = scale * v
        case["directions"].append(
            {
                "direction": direction,
                "harmonic": harmonic,
                "k": m["k"],
                "radius": m["radius"],
                "variance": m["variance"],
                "equal_photon_variance": equal.tolist(),
                "weak_seen": m["weak_seen"],
                "seen_growth": growth,
            }
        )
        print(
            f"{direction:3} {harmonic:2} {m['radius']:.4f}",
            " ".join(f"{z:.3e}" for z in v),
            " ".join(f"{z:.3e}" for z in equal),
            f"{m['weak_seen']:.2f}",
            " ".join(f"{z:.2f}" for z in growth),
            sep=" | ",
        )
    for b in case["blocks"].values():
        b["equal_photon_component_rms_microstrain"] = np.sqrt(scale) * b["strain_component_rms_microstrain"]
        b["equal_photon_by_component"] = (np.sqrt(scale) * np.array(b["by_component"])).tolist()


def axial_comparison(case, axis):
    """Mean of the six literal seen variances at Nyquist divided by the fundamental."""
    n = case["n"]
    modes = {tuple(m["k"]): m for m in case["modes"]}
    low = modes[(1 / n, 0) if axis == 0 else (0, 1 / n)]
    high = modes[(-0.5, 0) if axis == 0 else (0, -0.5)]

    def avg(mode, key):
        return np.mean(mode[key][:6])

    return {
        "growth": avg(high, "variance") / avg(low, "variance"),
        "interior_growth": avg(high, "interior_variance") / avg(low, "interior_variance"),
        "interior_low_over_whole": avg(low, "interior_variance") / avg(low, "variance"),
        "interior_high_over_whole": avg(high, "interior_variance") / avg(high, "variance"),
        "first_moment_growth": avg(high, "first_moment_variance") / avg(low, "first_moment_variance"),
    }


def view_coverage(data, cases):
    """Evaluate the angular sums of lim-mu and the three metric columns of lim-views."""
    bed = _map_inputs(0, 7, 400, (-180, 180), 0.05, rings=max(data[k]["rings"] for k in cases))
    h, geom = bed["hkls"], bed["geom"]
    ubi = bed["reference_ubi"][:1]
    s = catalogue.sources(ubi, h)
    omega, _, eta, _ = catalogue._predict(
        s["pop"], s["refl"], s["branch"], {"ubi": ubi, "pos": np.zeros((1, 3))}, h, geom
    )
    eta = np.asarray(eta)
    # One hkl per Friedel pair, retaining both Ewald solutions. The mate repeats its partner's rays.
    rep = np.array([tuple(v) < tuple(-v) for v in h])[s["refl"]]
    frame = geom["frame"]
    rotations = frame["R_L"] @ jax.vmap(rot_z)(omega) @ frame["R_A"]
    ray = np.asarray(rotations).swapaxes(1, 2) @ np.asarray(geom["k_in_lab"])
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    g = s["g0"] / np.linalg.norm(s["g0"], axis=1, keepdims=True)
    for key in cases:
        c = data[key]
        keep = (s["refl"] < c["allowed_hkls"]) & (eta >= 0)
        if len(np.unique(s["refl"][keep])) != c["observed_hkls"]:
            raise ValueError("the active detector missed an Ewald-accessible hkl")
        c["abs_sin_eta_range"] = [eta[keep].min(), eta[keep].max()]
        keep &= rep
        rows = []
        for axis in (0, 1):
            a, z = g[keep, axis], g[keep, 2]
            mat = np.column_stack((a * a, 2 * a * z, z * z))
            for f in (1 / c["n"], 0.5):
                intensity = np.sinc(f * c["n"] * ray[keep, axis]) ** 2
                gram = mat.T @ (intensity[:, None] * mat)
                eig = np.linalg.eigvalsh(gram)
                coherent = intensity >= 0.5
                rows.append(
                    {
                        "axis": "xy"[axis],
                        "frequency": f,
                        "sum_sinc2": intensity.sum(),
                        "metric_gram_max_over_min": eig[-1] / eig[0],
                        "half_power_views": int(coherent.sum()),
                        "half_power_metric_rank": int(np.linalg.matrix_rank(mat[coherent])) if coherent.any() else 0,
                    }
                )
        c["angular_coverage"] = rows


def ring_verdict(data):
    coarse = [data[f"8x8_{r}rings_1um"] for r in (5, 10, 15, 20)]
    fine = [data[f"8x8_{r}rings_0.5um"] for r in (5, 10)]
    base, outer = coarse[0], coarse[-1]

    def axes(c, field):
        return "/".join(f"{r[field]:.1f}" for r in c["axial"])

    def block_sd(c):
        return "/".join(f"{b['strain_component_rms_microstrain']:.0f}" for b in c["blocks"].values())

    def angular(c):
        return "/".join(f"{r['metric_gram_max_over_min']:.1f}" for r in c["angular_coverage"] if r["frequency"] == 0.5)

    half_power = [r for r in base["angular_coverage"] if r["frequency"] == 0.5]
    beam = np.exp(np.pi**2 * (0.5**2 - 0.125**2) / (2 * np.log(2)))
    voxel = (np.sinc(0.125) / np.sinc(0.5)) ** 2
    lines = [
        (
            f"The 8×8 lattice sees {base['observed_hkls']}/{base['allowed_hkls']} allowed hkls on five rings. "
            f"The observed Friedel-pair counts on 5/10/15/20 rings are {'/'.join(str(c['friedel_pairs']) for c in coarse)}. "
            "All six 8×8 designs have full rank."
        ),
        (
            f"At 1 µm dty the metric counting limit grows from {base['D_metric']:.1f} to {outer['D_metric']:.1f} voxels. "
            f"The mean coherent-view count at period 2 grows from {base['views_L2']:.1f} to {outer['views_L2']:.1f}. "
            f"The five-ring half-power views number {half_power[0]['half_power_views']}/{half_power[1]['half_power_views']} "
            f"along x/y with metric ranks {half_power[0]['half_power_metric_rank']}/{half_power[1]['half_power_metric_rank']}. "
            f"The sinc²-weighted metric Gram condition changes from {angular(base)} to {angular(outer)}."
        ),
        (
            f"The first five rings average {base['photons_by_five_rings'][0] / 64:,.1f} photons per voxel at 1 µm and "
            f"{fine[0]['photons_by_five_rings'][0] / 64:,.1f} at 0.5 µm. Twenty rings yield {outer['photons']:,.0f} photons total. "
            f"Equal-dose variances use N/{base['photons']:,.1f}."
        ),
        "From ⅛ to ½ cycle/FWHM the ratio of mean seen variances (x/y) at 1 µm is "
        + ", ".join(axes(c, "growth") for c in coarse)
        + " on 5/10/15/20 rings. The large drop is between five and ten.",
        (
            f"At 0.5 µm dty the same ratios are {axes(fine[0], 'growth')} and {axes(fine[1], 'growth')} on five and ten rings. "
            "These gains come with the same ray directions and half the fluence per row."
        ),
        (
            f"Beam transfer predicts {beam:.2f}× and lim-mu {4 * beam:.1f}×. Integrating a Fourier wave over a unit square "
            f"also contributes an axial sinc aperture, a {voxel:.2f}× variance factor ({4 * beam * voxel:.1f}× together) before sampling aliases. "
            "The large five-ring penalty is sensitive to angular coverage and dty sampling. The twenty-ring residual exceeds beam transfer."
        ),
        (
            f"Using -sym(D) for the diagnostic strain at the same truth gives x/y growth {axes(base, 'first_moment_growth')} "
            f"on five rings and {axes(outer, 'first_moment_growth')} on twenty. The independent metric readout accounts for much "
            "of the five-ring amplification. Every case used etacut=0."
        ),
        (
            f"On five rings the interior/whole variance ratios (x/y) are {axes(base, 'interior_low_over_whole')} at ⅛ "
            f"and {axes(base, 'interior_high_over_whole')} at ½. Cropping changes the low-frequency aperture strongly. "
            "The central voxels retain the Nyquist penalty."
        ),
        (
            f"Raw RMS strain SD at one voxel, 2×2 and 4×4 is {block_sd(base)} µstrain on five rings, "
            f"{block_sd(outer)} on twenty and {block_sd(fine[1])} on ten at half step."
        ),
    ]
    large = sorted(
        (c for c in data.values() if isinstance(c, dict) and c.get("n") == 12), key=lambda c: -c["dty_step_um"]
    )
    lines.append(
        "12×12 raw voxel/2×2/4×4 strain SD (µstrain): "
        + ", ".join(f"{block_sd(c)} at {c['rings']} rings and {c['dty_step_um']:g} µm" for c in large)
        + "."
        if large
        else "All reported uncertainties use the coupled covariance of this synthetic lattice."
    )
    if "flat_window_control" in data:
        direct, flat = (data[key] for key in ("direct_cell_control", "flat_window_control"))
        conditional = "/".join(f"{r['seen_growth']:.1f}" for r in direct["known_other_modes"])
        lines[6] += (
            f" Direct cell sums give {axes(direct, 'growth')}×, near-uniform window weights {axes(flat, 'growth')}×. "
            f"With the other spatial modes known, direct cell sums give {conditional}×. The excess comes from "
            "estimating competing spatial modes together."
        )
    return lines


def rings_summary():
    data = json.loads(RINGS_OUTPUT.read_text())
    base = data["8x8_5rings_1um"]
    reference = base["photons"]
    cases = sorted(
        (k for k in data if "rings_" in k), key=lambda k: (data[k]["n"], -data[k]["dty_step_um"], data[k]["rings"])
    )
    view_coverage(data, cases)
    data["conventions"] = {
        "reference_photons": reference,
        "named_contrasts": COMBINATIONS,
        "block_components": COMPONENTS,
        "contrast_units": "Literal dimensionless strains and rotation in radians, in the order named. "
        "Microstrain and degree columns for a mixed contrast express the same dimensionless SD in alternate units.",
        "variance": "Marginal covariance of all 16 independent moments per voxel at the identity, from expected "
        "Poisson counts, independent merged windows and the solver's one-count floor. No spatial prior or truncation.",
        "normalization": "One total for all lattice sizes. Multiply raw variances by photons/reference_photons, "
        "SD by its square root. This is a dose rescaling of the reported covariance with its working floor.",
        "bins": "All unit-norm DFT contrasts of the open square, including conjugates, binned by exact integer "
        "kx²+ky². Median SD pools components and directions within each class. weak_seen is a ratio of means. "
        "At DC k points along x and both groups are seen. Nyquist uses the negative FFT frequency.",
        "directions": "Growth divides each named variance by its own first nonzero harmonic on that direction. "
        "Radial growth divides component medians by those in the first nonzero radial bin.",
        "blocks": "Nonoverlapping aligned means of equally weighted voxels, including every cross-voxel covariance. "
        "RMS pools all six physical strain components and all blocks. by_component is RMS over blocks (deg, µstrain).",
        "interior": "Remove the outer voxel layer from the Fourier contrast, normalize to unit norm and retain the "
        "same full fitted covariance. The hard crop mixes frequencies. Identical spatial frequencies in both apertures.",
        "first_moment": "Diagnostic at the single-orientation truth: orientation from skew(D) and strain from -sym(D), "
        "propagated through the same full covariance. The standard strain readout comes from -E/2 at this truth.",
        "counting": "M is the number of observed signed hkls. M' counts observed Friedel pairs once. D_first, "
        "D_metric assume one row per FWHM and a disc. sampled_D multiplies this equation count by 1/dty_step. "
        "ML/(πD) is a mean angular count and is independent of dty step.",
        "angular_coverage": "Actual Ewald angles, both branches, one representative per Friedel pair. Weight each "
        "unit-g row (a²,2ac,c²) by sinc²(f D xi_axis) in its Gram matrix, with equal incident weight per view. "
        "half_power_metric_rank retains views above half the on-axis information. This geometry diagnostic omits "
        "detector statistics and the other fitted spatial modes.",
        "controls": "8×8 five rings, 1 µm step. direct_cell_control replaces each Gaussian window expectation "
        "by its direct rendered-cell sum. flat_window_control additionally flattens the reciprocal-space weight "
        "while retaining the same support, recalculating the Poisson covariance and using the original floor widths. "
        "known_other_modes is conditional on every other spatial frequency, with all 16 amplitudes free at the chosen "
        "frequency. All other reported uncertainties free the full map.",
        "transfer": "T^-2 = exp(π² |k|²/(2 log 2)); lim-mu also multiplies the variance ratio by |k_high|/|k_low|. "
        "It drops dty aliases and assumes many coherent views with diverse a:c and comparable weights.",
    }
    print("Contrast order:", ", ".join(COMBINATIONS))
    print("Equal dose = raw variance × N/Nref; Nref =", reference)
    for key in cases:
        ring_tables(data, key, reference)
        data[key]["axial"] = [axial_comparison(data[key], axis) for axis in (0, 1)]
    print("\ncase |k| modes | raw median seen/weak SD (µstrain then degrees) | equal-dose median SD in the same order")
    for k in cases:
        for b in data[k]["radial_bins"]:
            print(
                k,
                f"{b['radius']:.4f}",
                b["n_directions"],
                *(
                    f"{b[d][c][u]:.5g}"
                    for d in ("raw", "equal_photons")
                    for u in ("microstrain", "degrees")
                    for c in ("median_seen_sd", "median_weak_sd")
                ),
            )
    print(
        "\ncase | allowed observed M' | Dfirst Dmetric | row-adjusted Dfirst Dmetric | views L=2 L=8 | "
        "total photons / per voxel / first five per voxel | rank"
    )
    for k in cases:
        c = data[k]
        print(
            k,
            c["allowed_hkls"],
            c["observed_hkls"],
            c["friedel_pairs"],
            *(
                f"{c[s]:.2f}"
                for s in ("D_first", "D_metric", "sampled_D_first", "sampled_D_metric", "views_L2", "views_L8")
            ),
            f"{c['photons']:.0f}",
            f"{c['photons'] / c['n'] ** 2:.1f}",
            f"{c['photons_by_five_rings'][0] / c['n'] ** 2:.1f}",
            f"{c['rank']}/{c['dimension']}",
        )
    print("\ncase | 1, 2×2, 4×4 strain-component RMS SD (µstrain) | same at equal total photons")
    for k in cases:
        c = data[k]
        print(
            k,
            *(
                f"{c['blocks'][str(b)][s]:.2f}"
                for s in ("strain_component_rms_microstrain", "equal_photon_component_rms_microstrain")
                for b in (1, 2, 4)
            ),
        )
    print("\ncase axis | high/low full, interior, first moment | interior/whole at low, high")
    for k in cases:
        for a, cmp in zip("xy", data[k]["axial"]):
            print(
                k,
                a,
                *(
                    f"{cmp[s]:.3g}"
                    for s in (
                        "growth",
                        "interior_growth",
                        "first_moment_growth",
                        "interior_low_over_whole",
                        "interior_high_over_whole",
                    )
                ),
            )
    if "flat_window_control" in data:
        print("\nFive-ring control | axis | coupled seen growth | same growth when other spatial modes are known")
        for key in ("direct_cell_control", "flat_window_control"):
            for cmp, known in zip(data[key]["axial"], data[key]["known_other_modes"]):
                print(key, known["axis"], f"{cmp['growth']:.3f}", f"{known['seen_growth']:.3f}")
    lines = ring_verdict(data)
    print("\n" + "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1)))
    data["summary"] = lines
    tmp = RINGS_OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    tmp.replace(RINGS_OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument(
        "--scan", choices=["baseline", "four_rings", "half_step", "48keV", "half_turn"], default="baseline"
    )
    parser.add_argument(
        "--part",
        choices=["all", "lattice", "bed", "shear", "summary", "rings", "rings-summary", "rings-control"],
        default="all",
    )
    parser.add_argument("--rings", type=int, choices=[5, 10, 15, 20], default=20)
    parser.add_argument("--dty-step", type=float, choices=[0.5, 1.0], default=1.0)
    args = parser.parse_args()
    utils.setup(4 if args.part.startswith("rings") else 2)
    with float64():
        if args.part == "rings":
            levels = list(range(5, args.rings + 1, 5)) if args.n == 8 else [args.rings]
            if args.n < 4 or args.n % 4:
                parser.error("ring contrasts require a lattice side divisible by four")
            ring_cases(args.n, args.rings, args.dty_step, levels)
        elif args.part == "rings-summary":
            rings_summary()
        elif args.part == "rings-control":
            ring_control()
        elif args.part == "lattice":
            lattice(args.n, args.scan)
        elif args.part == "bed":
            bed_runs()
        elif args.part == "shear":
            bed_shear()
        elif args.part == "summary":
            summary()
        else:
            for n, scan in [(8, s) for s in ("baseline", "four_rings", "half_step", "48keV", "half_turn")] + [
                (12, "baseline")
            ]:
                lattice(n, scan)
                jax.clear_caches()
                gc.collect()
            bed_runs()
            jax.clear_caches()
            gc.collect()
            bed_shear()
            summary()
