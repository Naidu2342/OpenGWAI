#!/usr/bin/env python3
"""OpenGWAI V2 — Controlled Distance-Sensitivity Pilot Validation.

Evaluates blind recovery across a fixed luminosity-distance ladder
(default: 200, 300, 450, 600, 800, 1000 Mpc) while holding all intrinsic and
extrinsic parameters fixed within each injection family:
    - Detector-frame component masses (inj_A: 35+25, inj_B: 40+30, inj_C: 30+20 M_sun)
    - Zero aligned spins (spin1z = spin2z = 0.0)
    - Sky location (RA, Dec), inclination, polarization, coalescence phase
    - Geocentric injection GPS time
    - Waveform approximant (SEOBNRv4_opt)
    - H1/L1 antenna patterns (F+, Fx) and Earth-center arrival-time delays

Each (family, distance) trial starts from a fresh copy of the exact same clean
real GWOSC noise arrays — no previous injections ever accumulate, and original
strain arrays are never mutated. Each trial runs independent blind recovery via
``run_software_injections_gw150914.run_blind_recovery()`` with zero access to
injection truth parameters.

Scientific scope & limitations:
    - This controlled distance ladder is a PILOT EXPERIMENT using three fixed
      injection geometries on a single short noise segment — it is NOT a
      population-averaged astrophysical sensitivity measurement.
    - No sensitive volume (V_T), horizon distance, or detection range is
      calculated or reported here.
    - Software injections are NOT astrophysical detections and do NOT establish
      statistical significance or false-alarm rates (FAR).
    - Quadrature SNR ``sqrt(H1_SNR^2 + L1_SNR^2)`` is a non-coherent diagnostic
      summary, NOT a coherent network matched-filter statistic.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recover_gw150914 as rg  # noqa: E402
import run_mass_grid_gw150914 as mg  # noqa: E402
import run_software_injections_gw150914 as si  # noqa: E402


# =============================================================================
# Defaults & Constants
# =============================================================================

DEFAULT_DISTANCE_LADDER_MPC: tuple[float, ...] = (200.0, 300.0, 450.0, 600.0, 800.0, 1000.0)
DEFAULT_OUTPUT_DIR = Path("reports/distance_sensitivity")

PILOT_LIMITATIONS_TEXT = (
    "This controlled distance ladder is a PILOT EXPERIMENT on three fixed "
    "injection geometries inside a single clean GWOSC noise segment. It is NOT "
    "a population-averaged astrophysical sensitivity measurement. No sensitive "
    "volume (V_T), horizon distance, or detection range is reported. Software "
    "injections are NOT astrophysical detections and do NOT establish "
    "statistical significance or false-alarm rates (FAR). Coincident quadrature "
    "SNR sqrt(H1^2 + L1^2) is a non-coherent diagnostic summary, NOT a coherent "
    "network matched-filter statistic."
)

CSV_FIELDS: tuple[str, ...] = (
    "trial_id",
    "family_id",
    "distance_mpc",
    "status",
    "error_type",
    "error_message",
    "inj_mass1_solar",
    "inj_mass2_solar",
    "inj_chirp_mass_solar",
    "inj_tc_geocenter_gps",
    "inj_tc_h1_gps",
    "inj_tc_l1_gps",
    "inj_dt_h1_minus_l1_ms",
    "inj_ra_rad",
    "inj_dec_rad",
    "inj_inclination_rad",
    "inj_polarization_rad",
    "inj_coa_phase_rad",
    "inj_fp_h1",
    "inj_fc_h1",
    "inj_fp_l1",
    "inj_fc_l1",
    "expected_opt_snr_h1",
    "expected_opt_snr_l1",
    "expected_opt_quad_snr",
    "rec_template_id",
    "rec_mass1_solar",
    "rec_mass2_solar",
    "rec_chirp_mass_solar",
    "rec_h1_gps",
    "rec_l1_gps",
    "rec_dt_h1_minus_l1_ms",
    "rec_h1_snr",
    "rec_l1_snr",
    "rec_coincident_quad_snr",
    "gps_error_h1_ms",
    "gps_error_l1_ms",
    "dt_error_h1_minus_l1_ms",
    "snr_recovery_ratio_h1",
    "snr_recovery_ratio_l1",
    "snr_recovery_ratio_quad",
    "mass_mismatch_m1_solar",
    "mass_mismatch_m2_solar",
    "total_mass_mismatch_solar",
    "chirp_mass_mismatch_solar",
    "coincidence_consistent",
)


# =============================================================================
# Validation & Scaling Helpers (Pure Python / NumPy — testable without PyCBC)
# =============================================================================

def validate_distance_ladder(distances_mpc: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    """Validate luminosity-distance ladder values (finite, > 0, non-bool, unique)."""
    if not distances_mpc:
        raise rg.WaveformError("Distance ladder must be non-empty.")

    cleaned: list[float] = []
    seen: set[float] = set()
    for val in distances_mpc:
        d = rg._require_finite_number("distance_mpc", val, rg.WaveformError)
        if d <= 0.0:
            raise rg.WaveformError(f"Luminosity distance must be > 0 Mpc, got {d}.")
        key = round(d, 9)
        if key in seen:
            raise rg.WaveformError(f"Duplicate distance in ladder: {d} Mpc.")
        seen.add(key)
        cleaned.append(d)

    return tuple(sorted(cleaned))


def scale_waveform_by_distance(
    waveform: np.ndarray,
    reference_distance_mpc: float,
    target_distance_mpc: float,
) -> np.ndarray:
    """Scale a fixed detector-frame waveform by ``reference_distance / target_distance``.

    Returns a new array without mutating ``waveform``. In the long-wavelength
    detector-frame convention with fixed redshifted masses, strain amplitude
    scales strictly inversely with luminosity distance (``h ∝ 1 / D_L``).
    """
    ref_d = rg._require_finite_number("reference_distance_mpc", reference_distance_mpc, rg.WaveformError)
    tgt_d = rg._require_finite_number("target_distance_mpc", target_distance_mpc, rg.WaveformError)
    if ref_d <= 0.0 or tgt_d <= 0.0:
        raise rg.WaveformError(
            f"Distances must be > 0 Mpc (got ref={ref_d}, target={tgt_d})."
        )
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise rg.WaveformError("waveform must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise rg.WaveformError("waveform contains NaN or Inf values.")

    scale = ref_d / tgt_d
    out = arr * scale
    if not np.all(np.isfinite(out)):
        raise rg.WaveformError("Scaled waveform contains NaN or Inf values.")
    return out


def build_single_trial_injection(
    base_noise_arrays: dict[str, np.ndarray],
    records: dict[str, rg.DetectorRecord],
    family_cache: dict[str, Any],
    distance_mpc: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Inject a single distance-scaled signal into FRESH copies of clean H1/L1 noise.

    Never mutates ``base_noise_arrays`` or ``family_cache`` so every trial
    begins from the exact identical noise realization with zero accumulation.
    """
    d_mpc = rg._require_finite_number("distance_mpc", distance_mpc, rg.WaveformError)
    if d_mpc <= 0.0:
        raise rg.WaveformError(f"distance_mpc must be > 0, got {d_mpc}.")

    ref_d = float(family_cache["reference_distance_mpc"])
    fam = family_cache["family"]
    trial_id = f"{fam.injection_id}_d{d_mpc:g}Mpc"

    # Fresh copies for BOTH detectors before any mutation.
    candidate_arrays = {ifo: np.asarray(base_noise_arrays[ifo], dtype=np.float64).copy() for ifo in ("H1", "L1")}
    scale = ref_d / d_mpc

    meta = asdict(fam)
    meta.update(
        {
            "trial_id": trial_id,
            "family_id": fam.injection_id,
            "distance_mpc": d_mpc,
            "status": "failed",
            "error_type": "",
            "error_message": "",
        }
    )

    try:
        for ifo in ("H1", "L1"):
            det_data = family_cache["detectors"][ifo]
            scaled_proj = scale_waveform_by_distance(det_data["proj_ref"], ref_d, d_mpc)
            rec = records[ifo]
            candidate_arrays[ifo] = si.place_waveform_sub_sample(
                strain_arr=candidate_arrays[ifo],
                epoch_gps=rec.slice_gps_start,
                delta_t=rec.delta_t_s,
                waveform=scaled_proj,
                merger_gps=det_data["tc_det_gps"],
                waveform_start_time_s=family_cache["waveform_start_time_s"],
            )
            meta[f"fp_{ifo.lower()}"] = float(det_data["fp"])
            meta[f"fc_{ifo.lower()}"] = float(det_data["fc"])
            meta[f"tc_{ifo.lower()}_gps"] = float(det_data["tc_det_gps"])
            meta[f"time_delay_{ifo.lower()}_s"] = float(det_data["time_delay_s"])
            # Optimal SNR scales linearly with waveform amplitude (1 / D_L).
            meta[f"expected_opt_snr_{ifo.lower()}"] = float(det_data["opt_snr_ref"] * scale)

        meta["dt_h1_minus_l1_ms"] = float(
            (meta["time_delay_h1_s"] - meta["time_delay_l1_s"]) * 1000.0
        )
        meta["expected_opt_quad_snr"] = float(
            math.hypot(meta["expected_opt_snr_h1"], meta["expected_opt_snr_l1"])
        )
        meta["status"] = "injected"
    except Exception as exc:
        # Discard temporary copies on failure.
        candidate_arrays = {ifo: np.asarray(base_noise_arrays[ifo], dtype=np.float64).copy() for ifo in ("H1", "L1")}
        meta["status"] = "failed"
        meta["error_type"] = type(exc).__name__
        meta["error_message"] = str(exc)

    return candidate_arrays, meta


def summarize_distance_sensitivity(
    rows: list[dict[str, Any]],
    distances_mpc: tuple[float, ...],
) -> dict[str, Any]:
    """Summarize recovery fraction, SNR scaling, and timing errors vs distance."""
    per_distance: list[dict[str, Any]] = []
    for d in distances_mpc:
        d_rows = [r for r in rows if math.isclose(float(r["distance_mpc"]), d, rel_tol=1e-9, abs_tol=1e-9)]
        rec = [r for r in d_rows if r["status"] == "recovered"]
        missed = [r for r in d_rows if r["status"] == "missed"]
        failed = [r for r in d_rows if r["status"] == "failed"]

        opt_q = [float(r["expected_opt_quad_snr"]) for r in d_rows if isinstance(r.get("expected_opt_quad_snr"), (int, float))]
        rec_q = [float(r["rec_coincident_quad_snr"]) for r in rec if isinstance(r.get("rec_coincident_quad_snr"), (int, float))]
        err_h1 = [abs(float(r["gps_error_h1_ms"])) for r in rec if isinstance(r.get("gps_error_h1_ms"), (int, float))]
        err_l1 = [abs(float(r["gps_error_l1_ms"])) for r in rec if isinstance(r.get("gps_error_l1_ms"), (int, float))]
        coinc_ok = sum(1 for r in rec if r.get("coincidence_consistent"))

        per_distance.append(
            {
                "distance_mpc": float(d),
                "total_trials": len(d_rows),
                "recovered_count": len(rec),
                "missed_count": len(missed),
                "failed_count": len(failed),
                "recovery_fraction": float(len(rec) / len(d_rows)) if d_rows else 0.0,
                "mean_expected_opt_quad_snr": float(np.mean(opt_q)) if opt_q else None,
                "mean_recovered_quad_snr": float(np.mean(rec_q)) if rec_q else None,
                "mean_abs_gps_error_h1_ms": float(np.mean(err_h1)) if err_h1 else None,
                "mean_abs_gps_error_l1_ms": float(np.mean(err_l1)) if err_l1 else None,
                "coincidence_consistent_count": int(coinc_ok),
            }
        )

    total = len(rows)
    total_rec = sum(1 for r in rows if r["status"] == "recovered")
    total_missed = sum(1 for r in rows if r["status"] == "missed")
    total_failed = sum(1 for r in rows if r["status"] == "failed")

    return {
        "total_trials": total,
        "recovered_count": total_rec,
        "missed_count": total_missed,
        "failed_count": total_failed,
        "overall_recovery_fraction": float(total_rec / total) if total > 0 else 0.0,
        "per_distance": per_distance,
        "sensitive_volume_reported": False,
        "horizon_range_reported": False,
        "expected_opt_quad_snr_label": (
            "Non-coherent diagnostic sqrt(opt_H1^2 + opt_L1^2); NOT a coherent network statistic."
        ),
        "scientific_limitations": PILOT_LIMITATIONS_TEXT,
    }


# =============================================================================
# Outputs & Visualization
# =============================================================================

def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def render_report_md(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    cfg = payload["configuration"]
    rows = payload["results"]

    lines = [
        "# OpenGWAI V2 — Controlled Distance-Sensitivity Pilot Report",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Git Commit:** `{payload.get('git_commit') or 'unavailable'}`",
        f"- **Distance Ladder (Mpc):** `{cfg['distance_ladder_mpc']}`",
        f"- **Injection Families:** `{len(cfg['families'])}` (fixed masses, zero spins, fixed sky/orientation/phase/GPS per family)",
        f"- **Noise Segment GPS:** `[{cfg['gps_start']:.1f}, {cfg['gps_end']:.1f}]` (`{cfg['duration_s']:.1f} s` @ `{cfg['sample_rate']} Hz`, away from GW150914)",
        f"- **Approximant:** `{cfg['approximant']}` | **Seed:** `{cfg['seed']}`",
        f"- **Blind Trigger Threshold:** `quad SNR >= {cfg['snr_threshold']:.1f}` | **Single-Det Min:** `{cfg['single_det_snr_min']:.1f}`",
        "",
        "> **Pilot Experiment & Scientific Limitations:**",
        f"> {s['scientific_limitations']}",
        "",
        "## 1. Recovery Fraction vs. Distance",
        "",
        "| Distance (Mpc) | Trials | Recovered | Missed | Failed | Recovery Fraction | Mean Opt Quad SNR (diag.) | Mean Rec Quad SNR | Mean \\|Err H1\\| (ms) | Mean \\|Err L1\\| (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _f(v: Any, fmt: str) -> str:
        return format(v, fmt) if isinstance(v, (int, float)) else "n/a"

    for d_row in s["per_distance"]:
        lines.append(
            f"| `{d_row['distance_mpc']:.0f}` | `{d_row['total_trials']}` | `{d_row['recovered_count']}` | "
            f"`{d_row['missed_count']}` | `{d_row['failed_count']}` | `{d_row['recovery_fraction']:.2f}` | "
            f"`{_f(d_row['mean_expected_opt_quad_snr'], '.2f')}` | `{_f(d_row['mean_recovered_quad_snr'], '.2f')}` | "
            f"`{_f(d_row['mean_abs_gps_error_h1_ms'], '.2f')}` | `{_f(d_row['mean_abs_gps_error_l1_ms'], '.2f')}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Trial Results",
            "",
            "| Trial | Family | D_L (Mpc) | Status | Opt H1/L1/Quad | Rec H1/L1/Quad | Err H1/L1 (ms) | Rec Masses (M☉) | ΔMc (M☉) | Coinc OK |",
            "| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: | :---: |",
        ]
    )
    for r in rows:
        opt_s = f"{_f(r['expected_opt_snr_h1'], '.1f')}/{_f(r['expected_opt_snr_l1'], '.1f')}/{_f(r['expected_opt_quad_snr'], '.1f')}"
        rec_s = f"{_f(r['rec_h1_snr'], '.1f')}/{_f(r['rec_l1_snr'], '.1f')}/{_f(r['rec_coincident_quad_snr'], '.1f')}"
        err_s = f"{_f(r['gps_error_h1_ms'], '+.2f')}/{_f(r['gps_error_l1_ms'], '+.2f')}"
        rec_m = f"{r['rec_mass1_solar']:.0f}+{r['rec_mass2_solar']:.0f}" if isinstance(r["rec_mass1_solar"], (int, float)) else "n/a"
        lines.append(
            f"| `{r['trial_id']}` | `{r['family_id']}` | `{r['distance_mpc']:.0f}` | `{r['status']}` | "
            f"`{opt_s}` | `{rec_s}` | `{err_s}` | `{rec_m}` | `{_f(r['chirp_mass_mismatch_solar'], '+.2f')}` | "
            f"`{r['coincidence_consistent']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Generated Figures",
            "",
            "- [recovery_fraction_vs_distance.png](recovery_fraction_vs_distance.png)",
            "- [snr_vs_distance.png](snr_vs_distance.png)",
            "- [timing_error_vs_distance.png](timing_error_vs_distance.png)",
            "",
        ]
    )
    return "\n".join(lines)


def generate_distance_plots(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate recovery fraction, SNR comparison, and timing error vs distance plots."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise rg.MissingDependencyError(
            "Matplotlib is required to generate plots. Install scripts/requirements_gw150914.txt."
        ) from exc

    created: list[str] = []
    per_d = summary["per_distance"]
    ds = [item["distance_mpc"] for item in per_d]
    fracs = [item["recovery_fraction"] for item in per_d]

    # 1. Recovery fraction vs distance
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(ds, fracs, marker="o", lw=2.0, color="#1f77b4", label="Pilot recovery fraction")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xticks(ds)
    ax.set_xlabel("Luminosity Distance, D_L (Mpc)")
    ax.set_ylabel("Recovered Fraction")
    ax.set_title("Pilot Distance Ladder — Recovery Fraction vs. Distance (Not Population Sensitivity)")
    ax.grid(True, alpha=0.28, ls="--")
    ax.legend(loc="lower left")
    fig.tight_layout()
    p1 = output_dir / "recovery_fraction_vs_distance.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p1.name)
    logger.info("Saved figure: %s", p1)

    # 2. Expected vs recovered quadrature SNR vs distance
    fam_ids = sorted({r["family_id"] for r in rows})
    colors = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for i, fid in enumerate(fam_ids):
        c = colors[i % len(colors)]
        f_rows = sorted([r for r in rows if r["family_id"] == fid], key=lambda r: r["distance_mpc"])
        fx = [r["distance_mpc"] for r in f_rows]
        f_opt = [r["expected_opt_quad_snr"] for r in f_rows]
        ax.plot(fx, f_opt, ls="--", lw=1.4, color=c, alpha=0.85, label=f"{fid} expected opt quad (diag.)")
        rec_rows = [r for r in f_rows if r["status"] == "recovered"]
        if rec_rows:
            ax.scatter(
                [r["distance_mpc"] for r in rec_rows],
                [r["rec_coincident_quad_snr"] for r in rec_rows],
                color=c,
                s=55,
                zorder=5,
                label=f"{fid} blind recovered quad",
            )
    ax.set_xticks(ds)
    ax.set_xlabel("Luminosity Distance, D_L (Mpc)")
    ax.set_ylabel("Quadrature SNR (non-coherent √(H1² + L1²))")
    ax.set_title("Expected Optimal vs. Blind Recovered Quadrature SNR vs. Distance")
    ax.grid(True, alpha=0.28, ls="--")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p2 = output_dir / "snr_vs_distance.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p2.name)
    logger.info("Saved figure: %s", p2)

    # 3. Timing error vs distance (recovered trials)
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for i, fid in enumerate(fam_ids):
        c = colors[i % len(colors)]
        rec_rows = sorted(
            [r for r in rows if r["family_id"] == fid and r["status"] == "recovered"],
            key=lambda r: r["distance_mpc"],
        )
        if not rec_rows:
            continue
        rx = [r["distance_mpc"] for r in rec_rows]
        ax.scatter(rx, [r["gps_error_h1_ms"] for r in rec_rows], marker="o", color=c, s=55, label=f"{fid} H1 error")
        ax.scatter(rx, [r["gps_error_l1_ms"] for r in rec_rows], marker="^", color=c, s=55, alpha=0.8, label=f"{fid} L1 error")
    ax.axhline(0.0, color="#333333", ls="--", lw=0.9)
    ax.set_xticks(ds)
    ax.set_xlabel("Luminosity Distance, D_L (Mpc)")
    ax.set_ylabel("GPS Timing Error (recovered − injected, ms)")
    ax.set_title("Recovered H1 & L1 GPS Timing Error vs. Distance (Recovered Trials Only)")
    ax.grid(True, alpha=0.28, ls="--")
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p3 = output_dir / "timing_error_vs_distance.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p3.name)
    logger.info("Saved figure: %s", p3)

    return created


# =============================================================================
# CLI & Experiment Runner
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OpenGWAI V2 — Controlled Distance-Sensitivity Pilot Validation"
    )
    p.add_argument(
        "--distances",
        type=float,
        nargs="+",
        default=list(DEFAULT_DISTANCE_LADDER_MPC),
        help="Luminosity distance ladder in Mpc (default: 200 300 450 600 800 1000).",
    )
    p.add_argument("--noise-center-gps", type=float, default=si.DEFAULT_NOISE_CENTER_GPS)
    p.add_argument("--duration", type=float, default=si.DEFAULT_DURATION_S)
    p.add_argument("--sample-rate", type=int, default=rg.DEFAULT_SAMPLE_RATE)
    p.add_argument("--approximant", type=str, default=rg.DEFAULT_APPROXIMANT)
    p.add_argument("--seed", type=int, default=si.DEFAULT_SEED)
    p.add_argument("--snr-threshold", type=float, default=si.DEFAULT_SNR_THRESHOLD)
    p.add_argument("--single-det-snr-min", type=float, default=si.DEFAULT_SINGLE_DET_SNR_MIN)
    p.add_argument("--peak-min-separation", type=float, default=si.DEFAULT_PEAK_MIN_SEPARATION_S)
    p.add_argument("--cluster-window", type=float, default=si.DEFAULT_CLUSTER_WINDOW_S)
    p.add_argument("--match-window", type=float, default=si.DEFAULT_MATCH_WINDOW_S)
    p.add_argument("--gwosc-host", type=str, default=rg.DEFAULT_GWOSC_HOST)
    p.add_argument("--cache-dir", type=str, default=str(rg.DEFAULT_CACHE_DIR))
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--local-h1", type=str, default=None)
    p.add_argument("--local-l1", type=str, default=None)
    p.add_argument("--skip-download", action="store_true")
    return p.parse_args(argv)


def run_experiment(ns: argparse.Namespace) -> dict[str, Any]:
    distances = validate_distance_ladder(ns.distances)
    output_dir = rg.setup_output_dir(Path(ns.output_dir))
    logger = rg.configure_logging(output_dir)

    base_cfg = rg.AnalysisConfig(
        reference_gps=ns.noise_center_gps,
        sample_rate=ns.sample_rate,
        duration_s=ns.duration,
        approximant=ns.approximant,
        mass1_solar=36.0,
        mass2_solar=29.0,
        mass_frame="detector",
        redshift=None,
        gwosc_host=ns.gwosc_host,
        cache_dir=ns.cache_dir,
        output_dir=ns.output_dir,
        local_h1=ns.local_h1,
        local_l1=ns.local_l1,
        skip_download=ns.skip_download,
    )
    rg.validate_config(base_cfg)
    si.validate_noise_window_away_from_gw150914(base_cfg.gps_start, base_cfg.gps_end)

    families = si.generate_injection_configs(
        noise_gps_start=base_cfg.gps_start,
        duration_s=base_cfg.duration_s,
        seed=ns.seed,
        approximant=base_cfg.approximant,
    )
    blind_templates = mg.build_mass_grid(si.BLIND_M1_GRID, si.BLIND_M2_GRID, include_references=False)

    pycbc_api = rg.ensure_pycbc()
    from pycbc.detector import Detector
    from pycbc.types import FrequencySeries

    pycbc_api["Detector"] = Detector
    pycbc_api["FrequencySeries"] = FrequencySeries

    records = {det: rg.acquire_detector_data(det, base_cfg, logger) for det in ("H1", "L1")}
    # Immutable reference copies of real GWOSC noise shared across all trials.
    base_noise_arrays = {det: records[det].raw_strain.copy() for det in ("H1", "L1")}

    TimeSeries = pycbc_api["TimeSeries"]
    highpass_fir = pycbc_api["highpass_fir"]

    clean_cond = {}
    for det in ("H1", "L1"):
        rec = records[det]
        ts = TimeSeries(base_noise_arrays[det].copy(), delta_t=rec.delta_t_s, epoch=rec.slice_gps_start)
        clean_cond[det] = highpass_fir(ts, base_cfg.highpass_hz, base_cfg.highpass_order).crop(
            base_cfg.strain_crop_s, base_cfg.strain_crop_s
        )

    pad_dt = rg.MAX_H1_L1_LIGHT_TRAVEL_S + 0.5
    ex_windows = [
        (
            fam.tc_geocenter_gps - si.DEFAULT_INJECTION_EXCLUSION_PRE_S - pad_dt,
            fam.tc_geocenter_gps + si.DEFAULT_INJECTION_EXCLUSION_POST_S + pad_dt,
        )
        for fam in families
    ]
    clean_psds = {}
    for det in ("H1", "L1"):
        intervals = si.select_clean_psd_intervals(
            float(clean_cond[det].start_time),
            float(clean_cond[det].end_time),
            ex_windows,
            base_cfg.psd_seg_len_s,
        )
        clean_psds[det] = si.estimate_clean_noise_psd(clean_cond[det], intervals, base_cfg, pycbc_api)

    # Precompute each family's fixed projected waveform & geometry once at its reference distance.
    get_td_waveform = pycbc_api["get_td_waveform"]
    dets = {ifo: Detector(ifo) for ifo in ("H1", "L1")}
    family_caches: list[dict[str, Any]] = []
    for fam in families:
        hp, hc = get_td_waveform(
            approximant=fam.approximant,
            mass1=fam.mass1_solar,
            mass2=fam.mass2_solar,
            spin1z=fam.spin1z,
            spin2z=fam.spin2z,
            distance=fam.distance_mpc,
            inclination=fam.inclination_rad,
            coa_phase=fam.coa_phase_rad,
            delta_t=records["H1"].delta_t_s,
            f_lower=base_cfg.f_lower_hz,
        )
        hp_arr = np.asarray(hp, dtype=np.float64)
        hc_arr = np.asarray(hc, dtype=np.float64)
        wf_start_s = float(hp.start_time)

        det_cache: dict[str, dict[str, Any]] = {}
        for ifo in ("H1", "L1"):
            d_obj = dets[ifo]
            fp, fc = d_obj.antenna_pattern(fam.ra_rad, fam.dec_rad, fam.polarization_rad, fam.tc_geocenter_gps)
            dt_delay = float(d_obj.time_delay_from_earth_center(fam.ra_rad, fam.dec_rad, fam.tc_geocenter_gps))
            proj_ref = si.project_polarizations(hp_arr, hc_arr, float(fp), float(fc))
            psd_f = np.asarray(clean_psds[ifo].sample_frequencies, dtype=np.float64)
            psd_v = np.asarray(clean_psds[ifo], dtype=np.float64)
            opt_ref = si.compute_optimal_snr_numpy(
                proj_ref, records[ifo].delta_t_s, psd_f, psd_v, base_cfg.f_lower_hz, base_cfg.f_upper_hz
            )
            det_cache[ifo] = {
                "fp": float(fp),
                "fc": float(fc),
                "time_delay_s": dt_delay,
                "tc_det_gps": fam.tc_geocenter_gps + dt_delay,
                "proj_ref": proj_ref,
                "opt_snr_ref": float(opt_ref),
            }
        family_caches.append(
            {
                "family": fam,
                "reference_distance_mpc": float(fam.distance_mpc),
                "waveform_start_time_s": wf_start_s,
                "detectors": det_cache,
            }
        )

    # Independent single-injection blind recovery trials across (family, distance).
    all_rows: list[dict[str, Any]] = []
    for f_cache in family_caches:
        fam = f_cache["family"]
        for d_mpc in distances:
            trial_arrays, trial_meta = build_single_trial_injection(
                base_noise_arrays, records, f_cache, d_mpc
            )
            if trial_meta["status"] == "injected":
                trial_cond = {}
                for det in ("H1", "L1"):
                    rec = records[det]
                    ts = TimeSeries(trial_arrays[det], delta_t=rec.delta_t_s, epoch=rec.slice_gps_start)
                    trial_cond[det] = highpass_fir(ts, base_cfg.highpass_hz, base_cfg.highpass_order).crop(
                        base_cfg.strain_crop_s, base_cfg.strain_crop_s
                    )
                blind_triggers, _t, _h1_e, _l1_e = si.run_blind_recovery(
                    conditioned_injected=trial_cond,
                    clean_psds=clean_psds,
                    blind_templates=blind_templates,
                    base_cfg=base_cfg,
                    pycbc_api=pycbc_api,
                    snr_threshold=ns.snr_threshold,
                    cluster_window_s=ns.cluster_window,
                    logger=logger,
                    single_det_snr_min=ns.single_det_snr_min,
                    min_peak_separation_s=ns.peak_min_separation,
                )
                matched = si.match_recoveries_to_injections(
                    [trial_meta],
                    blind_triggers,
                    match_window_s=ns.match_window,
                    timing_tolerance_s=base_cfg.timing_tolerance_s,
                )[0]
            else:
                matched = si.match_recoveries_to_injections(
                    [trial_meta],
                    [],
                    match_window_s=ns.match_window,
                    timing_tolerance_s=base_cfg.timing_tolerance_s,
                )[0]

            matched["trial_id"] = trial_meta["trial_id"]
            matched["family_id"] = fam.injection_id
            matched["distance_mpc"] = float(d_mpc)
            all_rows.append(matched)
            logger.info(
                "[TRIAL %s] status=%s | opt quad=%.2f | rec quad=%s | err H1/L1=%s/%s ms",
                matched["trial_id"],
                matched["status"],
                matched["expected_opt_quad_snr"] or 0.0,
                f"{matched['rec_coincident_quad_snr']:.2f}" if isinstance(matched["rec_coincident_quad_snr"], (int, float)) else "n/a",
                f"{matched['gps_error_h1_ms']:+.2f}" if isinstance(matched["gps_error_h1_ms"], (int, float)) else "n/a",
                f"{matched['gps_error_l1_ms']:+.2f}" if isinstance(matched["gps_error_l1_ms"], (int, float)) else "n/a",
            )

    summary = summarize_distance_sensitivity(all_rows, distances)
    figures = generate_distance_plots(all_rows, summary, output_dir, logger)

    cfg_payload = {
        **asdict(base_cfg),
        "gps_start": base_cfg.gps_start,
        "gps_end": base_cfg.gps_end,
        "seed": ns.seed,
        "distance_ladder_mpc": list(distances),
        "snr_threshold": ns.snr_threshold,
        "single_det_snr_min": ns.single_det_snr_min,
        "peak_min_separation_s": ns.peak_min_separation,
        "cluster_window_s": ns.cluster_window,
        "match_window_s": ns.match_window,
        "exclusion_windows_gps": ex_windows,
        "blind_m1_grid": list(si.BLIND_M1_GRID),
        "blind_m2_grid": list(si.BLIND_M2_GRID),
        "families": [asdict(f) for f in families],
    }
    (output_dir / "distance_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    payload = {
        "experiment": "OpenGWAI V2 — Controlled Distance-Sensitivity Pilot Validation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "git_commit": rg.get_git_commit(),
        "package_versions": rg.get_package_versions(),
        "configuration": cfg_payload,
        "data_sources": {
            det: {
                "source_url": records[det].source_url,
                "sha256": records[det].sha256,
                "file_gps_start": records[det].file_gps_start,
                "slice_gps_start": records[det].slice_gps_start,
                "slice_gps_end": records[det].slice_gps_end,
                "dq_summary": records[det].dq_summary,
            }
            for det in ("H1", "L1")
        },
        "summary": summary,
        "figures": figures,
        "results": all_rows,
    }
    write_csv(all_rows, output_dir / "distance_results.csv")
    (output_dir / "distance_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "distance_validation_report.md").write_text(render_report_md(payload), encoding="utf-8")
    logger.info("Distance-sensitivity pilot complete. Outputs saved under %s", output_dir)
    return payload


def main(argv: list[str] | None = None) -> int:
    try:
        ns = parse_args(argv)
        run_experiment(ns)
        return 0
    except rg.PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
