"""Finite-block Fourier contrasts and eight-seed region error bars of the merged-window refiner.

Run ``python -m tests.unit.refine.study_modes`` for the tables and summary. Select one
experiment with ``--part lattice --n 12``, ``--part bed`` or ``--part shear``. The
standalone ``--part summary`` reads the saved results without rerunning the fits.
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
from scipy.spatial.transform import Rotation

from anri import utils
from anri.crystal import structure
from anri.io.imaged11 import motor_grid
from anri.io.params import HC
from anri.maths.utils import float64
from anri.refine import catalogue, reading, report, solve
from tests.unit.refine import study_bed
from tests.unit.refine.bed import _map_inputs, _render_window, expected_cells

OUTPUT = Path("/private/tmp/anri-refine-modes.json")
PHYSICAL = ["w_k", "w_xi", "w_z", "e_kk", "e_xixi", "e_zz", "e_xiz", "e_kz", "e_kxi"]
COMBINATIONS = ["e_kk", "e_zz", "e_kz", "w_xi", "e_kxi-w_z", "e_xiz+w_k", "e_xixi", "e_kxi+w_z", "e_xiz-w_k"]
COMPONENTS = ["wx", "wy", "wz", "xx", "yy", "zz", "yz", "xz", "xy"]
PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))
START = perf_counter()


def log(message):
    print(f"{perf_counter() - START:7.1f}s {message}", flush=True)


def save(key, value):
    data = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    data[key] = value
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    tmp.replace(OUTPUT)


def clean_lattice(n, scan):
    # Use the first indexed bed orientation. This fixes the orientation before inspecting any variances.
    bed = _map_inputs(0, 7, 400, (-180, 180), 0.05)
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
    step = 0.5 if scan == "half_step" else 1.0
    bed["f2"] *= step  # same fluence per unit translation distance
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


def fourier_blocks(cov, n, jac):
    # All voxels have the same unit-volume identity readout Jacobian.
    p = n * n
    physical = np.einsum("ia,pasb,jb->pisj", jac, cov.reshape(p, 16, p, 16), jac, optimize=True)
    x, y = np.indices((n, n)).reshape(2, p)
    lag = (x[:, None] - x) % n * n + (y[:, None] - y) % n
    average = np.zeros((p, 9, 9))
    np.add.at(average, lag.ravel(), physical.transpose(0, 2, 1, 3).reshape(-1, 9, 9) / p)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument(
        "--scan", choices=["baseline", "four_rings", "half_step", "48keV", "half_turn"], default="baseline"
    )
    parser.add_argument("--part", choices=["all", "lattice", "bed", "shear", "summary"], default="all")
    args = parser.parse_args()
    utils.setup(2)
    with float64():
        if args.part == "lattice":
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
