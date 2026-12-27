#!/usr/bin/env python3
"""OpenGWAI V2 — Software Injection & Blind Recovery Validation.

Injects three synthetic BBH signals (SEOBNRv4_opt, 4096 Hz, zero aligned spin,
detector-frame masses) into a clean real GWOSC H1/L1 noise segment located well
away from GW150914, projecting each signal independently into H1 and L1 using
PyCBC antenna patterns (F+, Fx) and Earth-center arrival-time delays.

PSD estimation strictly excludes all injection windows. The recovery stage is
blind to injected component masses, sky location, distance, and injection GPS
times — it runs matched filtering over a fixed independent detector-frame
template grid and clusters coincident H1/L1 triggers across the search window.

Scientific scope & limitations:
    - Software injections test end-to-end pipeline response, timing alignment,
      and bookkeeping on controlled synthetic signals added to real noise.
    - Injections are NOT astrophysical detections and do NOT establish
      astrophysical discovery capability, false-alarm rate (FAR), or full
      population sensitivity (which require large injection campaigns, signal-
      consistency vetoes such as chi-squared, and empirical background slides).
    - Detector response assumes the standard long-wavelength rigid-arm
      antenna-pattern approximation (PyCBC ``Detector.antenna_pattern`` and
      ``time_delay_from_earth_center``) without calibration error modelling or
      frequency-dependent detector response.
    - ``coincident_quadrature_snr = sqrt(H1_SNR^2 + L1_SNR^2)`` is a
      non-coherent summary, NOT a coherent network matched-filter statistic.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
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


# =============================================================================
# Defaults & Constants
# =============================================================================

DEFAULT_NOISE_CENTER_GPS = 1126258200.0  # ~1262 s (~21 min) before GW150914
DEFAULT_DURATION_S = 256.0
DEFAULT_SEED = 20261227
DEFAULT_INJECTION_EXCLUSION_PRE_S = 4.0
DEFAULT_INJECTION_EXCLUSION_POST_S = 4.0
DEFAULT_GW150914_BUFFER_S = 60.0
DEFAULT_MIN_INJECTION_SPACING_S = 20.0

DEFAULT_SNR_THRESHOLD = 6.0
DEFAULT_CLUSTER_WINDOW_S = 0.25
DEFAULT_MATCH_WINDOW_S = 0.10
DEFAULT_OUTPUT_DIR = Path("reports/software_injection_validation")

# Fixed, independent blind recovery grid (detector-frame, m1 >= m2).
# Deliberately does NOT include 35+25 or 30+20 as exact points to exercise
# realistic template mismatch alongside 40+30.
BLIND_M1_GRID: tuple[float, ...] = (28.0, 32.0, 36.0, 40.0, 44.0)
BLIND_M2_GRID: tuple[float, ...] = (18.0, 22.0, 26.0, 30.0, 34.0)

INJECTION_SPECS: tuple[dict[str, Any], ...] = (
    {"injection_id": "inj_A", "mass1_solar": 35.0, "mass2_solar": 25.0, "offset_s": 68.0, "distance_mpc": 450.0},
    {"injection_id": "inj_B", "mass1_solar": 40.0, "mass2_solar": 30.0, "offset_s": 128.0, "distance_mpc": 500.0},
    {"injection_id": "inj_C", "mass1_solar": 30.0, "mass2_solar": 20.0, "offset_s": 188.0, "distance_mpc": 400.0},
)

LIMITATIONS_TEXT = (
    "Software injections added to real GWOSC noise validate pipeline mechanics, "
    "timing alignment, and bookkeeping only. They are NOT astrophysical detections "
    "and do NOT establish false-alarm rates (FAR), statistical significance, or "
    "full astrophysical sensitivity. Detector projection uses PyCBC's standard "
    "long-wavelength antenna-pattern and Earth-center time-delay model without "
    "calibration uncertainty, frequency-dependent response, or detector glitches "
    "vetoes (e.g., chi-squared). Coincident quadrature SNR sqrt(H1^2 + L1^2) is a "
    "non-coherent summary, NOT a coherent network matched-filter statistic."
)

CSV_FIELDS: tuple[str, ...] = (
    "injection_id",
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
    "inj_distance_mpc",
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
# Data Structures & Math Utilities (Pure Python / NumPy — testable without PyCBC)
# =============================================================================

@dataclass(frozen=True)
class InjectionConfig:
    """One synthetic detector-frame BBH injection definition."""

    injection_id: str
    approximant: str
    mass1_solar: float
    mass2_solar: float
    spin1z: float
    spin2z: float
    tc_geocenter_gps: float
    distance_mpc: float
    ra_rad: float
    dec_rad: float
    inclination_rad: float
    polarization_rad: float
    coa_phase_rad: float
    seed: int

    @property
    def total_mass_solar(self) -> float:
        return float(self.mass1_solar + self.mass2_solar)

    @property
    def chirp_mass_solar(self) -> float:
        return compute_chirp_mass(self.mass1_solar, self.mass2_solar)


def compute_chirp_mass(m1: float, m2: float) -> float:
    """Compute chirp mass ``M_c = (m1*m2)^(3/5) / (m1+m2)^(1/5)``."""
    m1_f = rg._require_finite_number("m1", m1, rg.WaveformError)
    m2_f = rg._require_finite_number("m2", m2, rg.WaveformError)
    if m1_f <= 0.0 or m2_f <= 0.0:
        raise rg.WaveformError(f"Masses must be > 0 (got {m1_f}, {m2_f}).")
    return float((m1_f * m2_f) ** 0.6 / (m1_f + m2_f) ** 0.2)


def validate_noise_window_away_from_gw150914(
    gps_start: float,
    gps_end: float,
    gw150914_gps: float = rg.GW150914_GPS_REF,
    buffer_s: float = DEFAULT_GW150914_BUFFER_S,
) -> None:
    """Ensure the chosen background noise segment does not overlap GW150914."""
    if not (math.isfinite(gps_start) and math.isfinite(gps_end)) or gps_end <= gps_start:
        raise rg.DataValidationError(f"Invalid noise window [{gps_start}, {gps_end}].")
    if (gps_start - buffer_s) <= gw150914_gps <= (gps_end + buffer_s):
        raise rg.DataValidationError(
            f"Noise window [{gps_start:.1f}, {gps_end:.1f}] is within {buffer_s:.1f}s "
            f"of GW150914 ({gw150914_gps:.1f}). Choose a clean segment away from GW150914."
        )


def generate_injection_configs(
    noise_gps_start: float,
    duration_s: float,
    seed: int = DEFAULT_SEED,
    approximant: str = rg.DEFAULT_APPROXIMANT,
    spin1z: float = 0.0,
    spin2z: float = 0.0,
    edge_margin_s: float = 16.0,
    min_spacing_s: float = DEFAULT_MIN_INJECTION_SPACING_S,
) -> list[InjectionConfig]:
    """Deterministically generate reproducible BBH injection configurations."""
    seed_i = int(seed)
    rng = np.random.default_rng(seed_i)
    gps_end = noise_gps_start + duration_s

    injections: list[InjectionConfig] = []
    times: list[float] = []
    for spec in INJECTION_SPECS:
        tc = float(noise_gps_start + spec["offset_s"])
        if tc < noise_gps_start + edge_margin_s or tc > gps_end - edge_margin_s:
            raise rg.DataValidationError(
                f"{spec['injection_id']}: injection GPS {tc:.2f} too close to segment edges "
                f"[{noise_gps_start:.2f}, {gps_end:.2f}] (margin={edge_margin_s:.1f}s)."
            )
        ra = float(rng.uniform(0.0, 2.0 * math.pi))
        dec = float(math.asin(rng.uniform(-1.0, 1.0)))
        inc = float(math.acos(rng.uniform(-1.0, 1.0)))
        pol = float(rng.uniform(0.0, math.pi))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))

        rg.validate_waveform_params(
            approximant=approximant,
            mass1=spec["mass1_solar"],
            mass2=spec["mass2_solar"],
            spin1z=spin1z,
            spin2z=spin2z,
            f_lower=rg.DEFAULT_FLOW_HZ,
            f_upper=rg.DEFAULT_FHIGH_HZ,
        )
        injections.append(
            InjectionConfig(
                injection_id=spec["injection_id"],
                approximant=approximant,
                mass1_solar=float(spec["mass1_solar"]),
                mass2_solar=float(spec["mass2_solar"]),
                spin1z=float(spin1z),
                spin2z=float(spin2z),
                tc_geocenter_gps=tc,
                distance_mpc=float(spec["distance_mpc"]),
                ra_rad=ra,
                dec_rad=dec,
                inclination_rad=inc,
                polarization_rad=pol,
                coa_phase_rad=phase,
                seed=seed_i,
            )
        )
        times.append(tc)

    sorted_times = sorted(times)
    for t1, t2 in zip(sorted_times, sorted_times[1:]):
        if (t2 - t1) < min_spacing_s:
            raise rg.DataValidationError(
                f"Injections spaced by {t2 - t1:.2f}s (< minimum {min_spacing_s:.2f}s)."
            )
    return injections


def project_polarizations(
    hp: np.ndarray,
    hc: np.ndarray,
    fp: float,
    fc: float,
) -> np.ndarray:
    """Combine plus/cross polarizations using detector antenna patterns ``F+`` and ``Fx``."""
    hp_a = np.asarray(hp, dtype=np.float64)
    hc_a = np.asarray(hc, dtype=np.float64)
    if hp_a.ndim != 1 or hc_a.ndim != 1 or hp_a.size != hc_a.size or hp_a.size == 0:
        raise rg.WaveformError("hp and hc must be non-empty 1D arrays of equal length.")
    if not (math.isfinite(fp) and math.isfinite(fc)):
        raise rg.WaveformError(f"Antenna patterns must be finite (got F+={fp}, Fx={fc}).")
    out = fp * hp_a + fc * hc_a
    if not np.all(np.isfinite(out)):
        raise rg.WaveformError("Projected detector waveform contains NaN or Inf values.")
    return out


def place_waveform_sub_sample(
    strain_arr: np.ndarray,
    epoch_gps: float,
    delta_t: float,
    waveform: np.ndarray,
    merger_gps: float,
    waveform_start_time_s: float,
) -> np.ndarray:
    """Add ``waveform`` into a copy of ``strain_arr`` with sub-sample FFT time accuracy.

    Places the waveform's ``t = 0`` (coalescence) at ``merger_gps`` on the
    discrete grid defined by ``epoch_gps + k * delta_t``. Leaves ``strain_arr``
    unmodified.
    """
    base = np.asarray(strain_arr, dtype=np.float64).copy()
    wf = np.asarray(waveform, dtype=np.float64)
    if base.ndim != 1 or wf.ndim != 1 or base.size == 0 or wf.size == 0:
        raise rg.WaveformError("strain_arr and waveform must be non-empty 1D arrays.")
    if not math.isfinite(delta_t) or delta_t <= 0.0:
        raise rg.WaveformError(f"delta_t must be finite and > 0, got {delta_t}.")

    desired_start_gps = merger_gps + waveform_start_time_s
    exact_start_idx = (desired_start_gps - epoch_gps) / delta_t
    int_start_idx = int(round(exact_start_idx))
    frac_shift_s = (exact_start_idx - int_start_idx) * delta_t

    # Zero-pad slightly on both sides before sub-sample phase shift to avoid wrap-around.
    pad = 64
    if int_start_idx - pad < 0 or int_start_idx + wf.size + pad > base.size:
        raise rg.WaveformError(
            f"Injection at GPS {merger_gps:.4f} (start idx {int_start_idx}, len {wf.size}) "
            f"falls too close to strain boundaries (N={base.size})."
        )

    buf = np.zeros(wf.size + 2 * pad, dtype=np.float64)
    buf[pad : pad + wf.size] = wf
    freqs = np.fft.rfftfreq(buf.size, d=delta_t)
    shifted = np.fft.irfft(np.fft.rfft(buf) * np.exp(-2j * np.pi * freqs * frac_shift_s), n=buf.size)

    base[int_start_idx - pad : int_start_idx + wf.size + pad] += shifted
    return base


def select_clean_psd_intervals(
    gps_start: float,
    gps_end: float,
    excluded_windows: list[tuple[float, float]],
    min_duration_s: float,
) -> list[tuple[float, float]]:
    """Return contiguous clean ``(start, end)`` sub-intervals excluding injection windows."""
    if gps_end <= gps_start:
        raise rg.ConditioningError("Invalid segment range for clean PSD selection.")
    # Merge overlapping exclusion intervals.
    sorted_ex = sorted(
        (max(gps_start, s), min(gps_end, e))
        for s, e in excluded_windows
        if e > gps_start and s < gps_end
    )
    merged: list[tuple[float, float]] = []
    for s, e in sorted_ex:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    clean: list[tuple[float, float]] = []
    cursor = gps_start
    for s, e in merged:
        if s - cursor >= min_duration_s:
            clean.append((cursor, s))
        cursor = max(cursor, e)
    if gps_end - cursor >= min_duration_s:
        clean.append((cursor, gps_end))

    if not clean:
        raise rg.ConditioningError(
            "No clean intervals remain for PSD estimation after excluding injection windows."
        )
    return clean


def compute_optimal_snr_numpy(
    waveform: np.ndarray,
    delta_t: float,
    psd_freqs: np.ndarray,
    psd_vals: np.ndarray,
    f_lower_hz: float,
    f_upper_hz: float,
) -> float:
    """Compute theoretical optimal matched-filter SNR ``sqrt(4 ∫ |h̃|² / S_n df)``."""
    wf = np.asarray(waveform, dtype=np.float64)
    n = wf.size
    if n < 2 or not math.isfinite(delta_t) or delta_t <= 0.0:
        raise rg.ConditioningError("Invalid waveform or delta_t for optimal SNR calculation.")
    wf_f = np.fft.rfft(wf) * delta_t
    wf_freqs = np.fft.rfftfreq(n, d=delta_t)
    df = 1.0 / (n * delta_t)

    # Interpolate PSD onto waveform's frequency grid.
    psd_interp = np.interp(wf_freqs, psd_freqs, psd_vals)
    band = (wf_freqs >= f_lower_hz) & (wf_freqs <= f_upper_hz) & (psd_interp > 0.0)
    if not np.any(band):
        raise rg.ConditioningError("No valid frequency bins for optimal SNR calculation.")
    snr_sq = float(4.0 * np.sum((np.abs(wf_f[band]) ** 2) / psd_interp[band]) * df)
    return math.sqrt(max(0.0, snr_sq))


def cluster_triggers(
    times: np.ndarray,
    quad_snr: np.ndarray,
    h1_snr: np.ndarray,
    l1_snr: np.ndarray,
    h1_gps: np.ndarray,
    l1_gps: np.ndarray,
    template_ids: list[str],
    m1_arr: np.ndarray,
    m2_arr: np.ndarray,
    threshold: float = DEFAULT_SNR_THRESHOLD,
    cluster_window_s: float = DEFAULT_CLUSTER_WINDOW_S,
) -> list[dict[str, Any]]:
    """Greedy peak clustering of blind coincident triggers across the search window."""
    if times.size == 0:
        return []
    above = np.flatnonzero(quad_snr >= threshold)
    if above.size == 0:
        return []

    order = above[np.argsort(quad_snr[above])[::-1]]
    selected: list[dict[str, Any]] = []
    used_times: list[float] = []

    for idx in order:
        t_mid = float(times[idx])
        if any(abs(t_mid - prev) <= cluster_window_s for prev in used_times):
            continue
        used_times.append(t_mid)
        selected.append(
            {
                "trigger_mid_gps": t_mid,
                "h1_gps": float(h1_gps[idx]),
                "l1_gps": float(l1_gps[idx]),
                "dt_h1_minus_l1_ms": float((h1_gps[idx] - l1_gps[idx]) * 1000.0),
                "h1_snr": float(h1_snr[idx]),
                "l1_snr": float(l1_snr[idx]),
                "coincident_quad_snr": float(quad_snr[idx]),
                "template_id": str(template_ids[idx]),
                "mass1_solar": float(m1_arr[idx]),
                "mass2_solar": float(m2_arr[idx]),
            }
        )

    selected.sort(key=lambda tr: tr["trigger_mid_gps"])
    return selected


def match_recoveries_to_injections(
    injection_records: list[dict[str, Any]],
    blind_triggers: list[dict[str, Any]],
    match_window_s: float = DEFAULT_MATCH_WINDOW_S,
    timing_tolerance_s: float = rg.TIMING_TOLERANCE_S,
) -> list[dict[str, Any]]:
    """Post-hoc comparison between blind triggers and known injection metadata."""
    rows: list[dict[str, Any]] = []
    used_trigger_indices: set[int] = set()

    for inj in injection_records:
        base_row: dict[str, Any] = {
            "injection_id": inj["injection_id"],
            "status": inj.get("status", "missed"),
            "error_type": inj.get("error_type", ""),
            "error_message": inj.get("error_message", ""),
            "inj_mass1_solar": inj["mass1_solar"],
            "inj_mass2_solar": inj["mass2_solar"],
            "inj_chirp_mass_solar": compute_chirp_mass(inj["mass1_solar"], inj["mass2_solar"]),
            "inj_tc_geocenter_gps": inj["tc_geocenter_gps"],
            "inj_tc_h1_gps": inj.get("tc_h1_gps"),
            "inj_tc_l1_gps": inj.get("tc_l1_gps"),
            "inj_dt_h1_minus_l1_ms": inj.get("dt_h1_minus_l1_ms"),
            "inj_distance_mpc": inj["distance_mpc"],
            "inj_ra_rad": inj["ra_rad"],
            "inj_dec_rad": inj["dec_rad"],
            "inj_inclination_rad": inj["inclination_rad"],
            "inj_polarization_rad": inj["polarization_rad"],
            "inj_coa_phase_rad": inj["coa_phase_rad"],
            "inj_fp_h1": inj.get("fp_h1"),
            "inj_fc_h1": inj.get("fc_h1"),
            "inj_fp_l1": inj.get("fp_l1"),
            "inj_fc_l1": inj.get("fc_l1"),
            "expected_opt_snr_h1": inj.get("expected_opt_snr_h1"),
            "expected_opt_snr_l1": inj.get("expected_opt_snr_l1"),
            "expected_opt_quad_snr": inj.get("expected_opt_quad_snr"),
            "rec_template_id": "",
            "rec_mass1_solar": None,
            "rec_mass2_solar": None,
            "rec_chirp_mass_solar": None,
            "rec_h1_gps": None,
            "rec_l1_gps": None,
            "rec_dt_h1_minus_l1_ms": None,
            "rec_h1_snr": None,
            "rec_l1_snr": None,
            "rec_coincident_quad_snr": None,
            "gps_error_h1_ms": None,
            "gps_error_l1_ms": None,
            "dt_error_h1_minus_l1_ms": None,
            "snr_recovery_ratio_h1": None,
            "snr_recovery_ratio_l1": None,
            "snr_recovery_ratio_quad": None,
            "mass_mismatch_m1_solar": None,
            "mass_mismatch_m2_solar": None,
            "total_mass_mismatch_solar": None,
            "chirp_mass_mismatch_solar": None,
            "coincidence_consistent": None,
        }
        if inj.get("status") == "failed":
            rows.append(base_row)
            continue

        target_gps = 0.5 * (inj["tc_h1_gps"] + inj["tc_l1_gps"])
        candidates = [
            (idx, tr)
            for idx, tr in enumerate(blind_triggers)
            if idx not in used_trigger_indices and abs(tr["trigger_mid_gps"] - target_gps) <= match_window_s
        ]
        if not candidates:
            base_row["status"] = "missed"
            rows.append(base_row)
            continue

        best_idx, best_tr = max(candidates, key=lambda pair: pair[1]["coincident_quad_snr"])
        used_trigger_indices.add(best_idx)

        rec_mc = compute_chirp_mass(best_tr["mass1_solar"], best_tr["mass2_solar"])
        inj_mc = base_row["inj_chirp_mass_solar"]
        timing_eval = rg.evaluate_detector_timing(
            best_tr["h1_gps"], best_tr["l1_gps"], target_gps, tolerance_s=timing_tolerance_s
        )

        opt_h1 = inj.get("expected_opt_snr_h1")
        opt_l1 = inj.get("expected_opt_snr_l1")
        opt_q = inj.get("expected_opt_quad_snr")

        base_row.update(
            {
                "status": "recovered",
                "rec_template_id": best_tr["template_id"],
                "rec_mass1_solar": best_tr["mass1_solar"],
                "rec_mass2_solar": best_tr["mass2_solar"],
                "rec_chirp_mass_solar": rec_mc,
                "rec_h1_gps": best_tr["h1_gps"],
                "rec_l1_gps": best_tr["l1_gps"],
                "rec_dt_h1_minus_l1_ms": best_tr["dt_h1_minus_l1_ms"],
                "rec_h1_snr": best_tr["h1_snr"],
                "rec_l1_snr": best_tr["l1_snr"],
                "rec_coincident_quad_snr": best_tr["coincident_quad_snr"],
                "gps_error_h1_ms": float((best_tr["h1_gps"] - inj["tc_h1_gps"]) * 1000.0),
                "gps_error_l1_ms": float((best_tr["l1_gps"] - inj["tc_l1_gps"]) * 1000.0),
                "dt_error_h1_minus_l1_ms": float(
                    best_tr["dt_h1_minus_l1_ms"] - inj["dt_h1_minus_l1_ms"]
                ),
                "snr_recovery_ratio_h1": float(best_tr["h1_snr"] / opt_h1) if opt_h1 and opt_h1 > 0 else None,
                "snr_recovery_ratio_l1": float(best_tr["l1_snr"] / opt_l1) if opt_l1 and opt_l1 > 0 else None,
                "snr_recovery_ratio_quad": float(best_tr["coincident_quad_snr"] / opt_q) if opt_q and opt_q > 0 else None,
                "mass_mismatch_m1_solar": float(best_tr["mass1_solar"] - inj["mass1_solar"]),
                "mass_mismatch_m2_solar": float(best_tr["mass2_solar"] - inj["mass2_solar"]),
                "total_mass_mismatch_solar": float(
                    (best_tr["mass1_solar"] + best_tr["mass2_solar"])
                    - (inj["mass1_solar"] + inj["mass2_solar"])
                ),
                "chirp_mass_mismatch_solar": float(rec_mc - inj_mc),
                "coincidence_consistent": bool(timing_eval["compatible_with_tolerance"]),
            }
        )
        rows.append(base_row)

    return rows


def summarize_injection_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate recovery rate, timing error, SNR recovery, mismatch, and coincidence."""
    total = len(rows)
    recovered = [r for r in rows if r["status"] == "recovered"]
    missed = [r for r in rows if r["status"] == "missed"]
    failed = [r for r in rows if r["status"] == "failed"]

    summary: dict[str, Any] = {
        "total_injections": total,
        "recovered_count": len(recovered),
        "missed_count": len(missed),
        "failed_count": len(failed),
        "recovery_rate": float(len(recovered) / total) if total > 0 else 0.0,
        "missed_injection_ids": [r["injection_id"] for r in missed],
        "failed_injections": [
            {
                "injection_id": r["injection_id"],
                "error_type": r.get("error_type", ""),
                "error_message": r.get("error_message", ""),
            }
            for r in failed
        ],
        "mean_abs_gps_error_h1_ms": None,
        "mean_abs_gps_error_l1_ms": None,
        "max_abs_gps_error_ms": None,
        "mean_snr_recovery_ratio_quad": None,
        "mean_abs_chirp_mass_mismatch_solar": None,
        "mean_abs_total_mass_mismatch_solar": None,
        "coincidence_consistent_count": 0,
        "coincidence_consistency_rate": None,
        "scientific_limitations": LIMITATIONS_TEXT,
    }

    if recovered:
        e_h1 = np.abs([float(r["gps_error_h1_ms"]) for r in recovered])
        e_l1 = np.abs([float(r["gps_error_l1_ms"]) for r in recovered])
        ratios = [float(r["snr_recovery_ratio_quad"]) for r in recovered if r["snr_recovery_ratio_quad"] is not None]
        mc_err = np.abs([float(r["chirp_mass_mismatch_solar"]) for r in recovered])
        mt_err = np.abs([float(r["total_mass_mismatch_solar"]) for r in recovered])
        coinc_ok = sum(1 for r in recovered if r["coincidence_consistent"])

        summary.update(
            {
                "mean_abs_gps_error_h1_ms": float(np.mean(e_h1)),
                "mean_abs_gps_error_l1_ms": float(np.mean(e_l1)),
                "max_abs_gps_error_ms": float(max(np.max(e_h1), np.max(e_l1))),
                "mean_snr_recovery_ratio_quad": float(np.mean(ratios)) if ratios else None,
                "mean_abs_chirp_mass_mismatch_solar": float(np.mean(mc_err)),
                "mean_abs_total_mass_mismatch_solar": float(np.mean(mt_err)),
                "coincidence_consistent_count": int(coinc_ok),
                "coincidence_consistency_rate": float(coinc_ok / len(recovered)),
            }
        )
    return summary


# =============================================================================
# PyCBC Injection, Clean-PSD Estimation, and Blind Recovery
# =============================================================================

def estimate_clean_noise_psd(
    conditioned_noise: Any,
    clean_intervals: list[tuple[float, float]],
    base_cfg: rg.AnalysisConfig,
    pycbc_api: dict[str, Any],
) -> Any:
    """Estimate Welch PSD strictly from injection-free intervals of real noise."""
    welch = pycbc_api["welch"]
    interpolate = pycbc_api["interpolate"]
    inverse_spectrum_truncation = pycbc_api["inverse_spectrum_truncation"]
    FrequencySeries = pycbc_api["FrequencySeries"]

    sample_rate = float(conditioned_noise.sample_rate)
    seg_len = int(round(base_cfg.psd_seg_len_s * sample_rate))
    seg_stride = int(round(base_cfg.psd_seg_stride_s * sample_rate))
    max_filter_len = int(round(base_cfg.psd_max_filter_s * sample_rate))

    chunk_psds: list[np.ndarray] = []
    weights: list[int] = []
    ref_df = None
    for s_gps, e_gps in clean_intervals:
        chunk = conditioned_noise.time_slice(s_gps, e_gps)
        if len(chunk) < seg_len:
            continue
        p = welch(chunk, seg_len=seg_len, seg_stride=seg_stride, avg_method=base_cfg.psd_avg_method)
        chunk_psds.append(np.asarray(p, dtype=np.float64))
        n_segs = max(1, (len(chunk) - seg_len) // seg_stride + 1)
        weights.append(n_segs)
        ref_df = float(p.delta_f)

    if not chunk_psds or ref_df is None:
        raise rg.ConditioningError("Could not compute Welch PSD from clean noise intervals.")

    # Median across clean chunks avoids any single transient biasing the noise floor.
    combined_arr = np.median(np.vstack(chunk_psds), axis=0)
    psd = FrequencySeries(combined_arr, delta_f=ref_df)
    psd = interpolate(psd, conditioned_noise.delta_f)
    psd = inverse_spectrum_truncation(
        psd,
        max_filter_len=max_filter_len,
        low_frequency_cutoff=base_cfg.f_lower_hz,
        trunc_method="hann",
    )
    rg.validate_psd_array(
        np.asarray(psd, dtype=np.float64),
        np.asarray(psd.sample_frequencies, dtype=np.float64),
        base_cfg.f_lower_hz,
        base_cfg.f_upper_hz,
    )
    return psd


def inject_signals_into_noise(
    records: dict[str, rg.DetectorRecord],
    injections: list[InjectionConfig],
    base_cfg: rg.AnalysisConfig,
    pycbc_api: dict[str, Any],
    clean_psds: dict[str, Any],
    logger: logging.Logger,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[tuple[float, float]]]:
    """Generate, project (F+, Fx, delay), and inject synthetic BBH signals into noise copies."""
    Detector = pycbc_api["Detector"]
    get_td_waveform = pycbc_api["get_td_waveform"]
    dets = {ifo: Detector(ifo) for ifo in ("H1", "L1")}

    injected_arrays = {ifo: records[ifo].raw_strain.copy() for ifo in ("H1", "L1")}
    inj_meta: list[dict[str, Any]] = []
    exclusion_windows: list[tuple[float, float]] = []

    for inj in injections:
        meta = asdict(inj)
        meta["status"] = "pending"
        meta["error_type"] = ""
        meta["error_message"] = ""
        try:
            hp, hc = get_td_waveform(
                approximant=inj.approximant,
                mass1=inj.mass1_solar,
                mass2=inj.mass2_solar,
                spin1z=inj.spin1z,
                spin2z=inj.spin2z,
                distance=inj.distance_mpc,
                inclination=inj.inclination_rad,
                coa_phase=inj.coa_phase_rad,
                delta_t=records["H1"].delta_t_s,
                f_lower=base_cfg.f_lower_hz,
            )
            wf_start_s = float(hp.start_time)
            hp_arr = np.asarray(hp, dtype=np.float64)
            hc_arr = np.asarray(hc, dtype=np.float64)

            opt_snrs: dict[str, float] = {}
            t_dets: dict[str, float] = {}
            for ifo in ("H1", "L1"):
                d_obj = dets[ifo]
                fp, fc = d_obj.antenna_pattern(
                    inj.ra_rad, inj.dec_rad, inj.polarization_rad, inj.tc_geocenter_gps
                )
                dt_delay = float(
                    d_obj.time_delay_from_earth_center(
                        inj.ra_rad, inj.dec_rad, inj.tc_geocenter_gps
                    )
                )
                t_det = inj.tc_geocenter_gps + dt_delay
                proj = project_polarizations(hp_arr, hc_arr, float(fp), float(fc))

                rec = records[ifo]
                injected_arrays[ifo] = place_waveform_sub_sample(
                    strain_arr=injected_arrays[ifo],
                    epoch_gps=rec.slice_gps_start,
                    delta_t=rec.delta_t_s,
                    waveform=proj,
                    merger_gps=t_det,
                    waveform_start_time_s=wf_start_s,
                )
                psd_f = np.asarray(clean_psds[ifo].sample_frequencies, dtype=np.float64)
                psd_v = np.asarray(clean_psds[ifo], dtype=np.float64)
                opt_snr = compute_optimal_snr_numpy(
                    proj, rec.delta_t_s, psd_f, psd_v, base_cfg.f_lower_hz, base_cfg.f_upper_hz
                )
                opt_snrs[ifo] = opt_snr
                t_dets[ifo] = t_det
                meta[f"fp_{ifo.lower()}"] = float(fp)
                meta[f"fc_{ifo.lower()}"] = float(fc)
                meta[f"tc_{ifo.lower()}_gps"] = float(t_det)
                meta[f"expected_opt_snr_{ifo.lower()}"] = float(opt_snr)
                exclusion_windows.append(
                    (
                        t_det - DEFAULT_INJECTION_EXCLUSION_PRE_S,
                        t_det + DEFAULT_INJECTION_EXCLUSION_POST_S,
                    )
                )

            meta["dt_h1_minus_l1_ms"] = float((t_dets["H1"] - t_dets["L1"]) * 1000.0)
            meta["expected_opt_quad_snr"] = float(math.hypot(opt_snrs["H1"], opt_snrs["L1"]))
            logger.info(
                "Injected %s (m1=%.1f, m2=%.1f M_sun) at geocenter GPS %.3f | "
                "Δt(H1-L1)=%+.2f ms | opt SNR H1=%.2f L1=%.2f",
                inj.injection_id,
                inj.mass1_solar,
                inj.mass2_solar,
                inj.tc_geocenter_gps,
                meta["dt_h1_minus_l1_ms"],
                opt_snrs["H1"],
                opt_snrs["L1"],
            )
        except Exception as exc:
            meta["status"] = "failed"
            meta["error_type"] = type(exc).__name__
            meta["error_message"] = str(exc)
            logger.error("Injection failed for %s: %s: %s", inj.injection_id, meta["error_type"], meta["error_message"])
        inj_meta.append(meta)

    return injected_arrays, inj_meta, exclusion_windows


def run_blind_recovery(
    conditioned_injected: dict[str, Any],
    clean_psds: dict[str, Any],
    blind_templates: list[mg.MassTemplateSpec],
    base_cfg: rg.AnalysisConfig,
    pycbc_api: dict[str, Any],
    snr_threshold: float,
    cluster_window_s: float,
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Blindly search the injected H1/L1 data using an independent fixed template grid.

    Does NOT receive injected masses, sky angles, distances, or injection GPS times.
    """
    matched_filter = pycbc_api["matched_filter"]
    ref_cond = conditioned_injected["H1"]
    n_samples = len(ref_cond)
    delta_t = float(ref_cond.delta_t)
    crop_s = base_cfg.snr_crop_s + 1.5

    # Track per-sample max coincident quadrature SNR envelope across the blind grid.
    sample_times_ref: np.ndarray | None = None
    best_quad: np.ndarray | None = None
    best_h1_snr: np.ndarray | None = None
    best_l1_snr: np.ndarray | None = None
    best_h1_gps: np.ndarray | None = None
    best_l1_gps: np.ndarray | None = None
    best_tid: list[str] | None = None
    best_m1: np.ndarray | None = None
    best_m2: np.ndarray | None = None

    max_shift_samples = int(math.ceil((rg.MAX_H1_L1_LIGHT_TRAVEL_S + base_cfg.timing_tolerance_s) / delta_t))

    for spec in blind_templates:
        tmpl_cfg = rg.AnalysisConfig(
            reference_gps=base_cfg.reference_gps,
            sample_rate=base_cfg.sample_rate,
            duration_s=base_cfg.duration_s,
            highpass_hz=base_cfg.highpass_hz,
            highpass_order=base_cfg.highpass_order,
            f_lower_hz=base_cfg.f_lower_hz,
            f_upper_hz=base_cfg.f_upper_hz,
            psd_seg_len_s=base_cfg.psd_seg_len_s,
            psd_seg_stride_s=base_cfg.psd_seg_stride_s,
            psd_max_filter_s=base_cfg.psd_max_filter_s,
            psd_avg_method=base_cfg.psd_avg_method,
            strain_crop_s=base_cfg.strain_crop_s,
            snr_crop_s=base_cfg.snr_crop_s,
            approximant=base_cfg.approximant,
            mass1_solar=spec.mass1_solar,
            mass2_solar=spec.mass2_solar,
            mass_frame="detector",
            redshift=None,
            spin1z=base_cfg.spin1z,
            spin2z=base_cfg.spin2z,
        )
        template, _dur, start_s, _off = rg.generate_template(tmpl_cfg, n_samples, delta_t, pycbc_api)
        eff_crop_s = max(crop_s, abs(start_s) + 0.5)

        h1_snr_ts = matched_filter(
            template, conditioned_injected["H1"], psd=clean_psds["H1"],
            low_frequency_cutoff=base_cfg.f_lower_hz, high_frequency_cutoff=base_cfg.f_upper_hz,
        ).crop(eff_crop_s, eff_crop_s)
        l1_snr_ts = matched_filter(
            template, conditioned_injected["L1"], psd=clean_psds["L1"],
            low_frequency_cutoff=base_cfg.f_lower_hz, high_frequency_cutoff=base_cfg.f_upper_hz,
        ).crop(eff_crop_s, eff_crop_s)

        t_arr = np.asarray(h1_snr_ts.sample_times, dtype=np.float64)
        h1_abs = np.abs(np.asarray(h1_snr_ts, dtype=np.complex128))
        l1_abs = np.abs(np.asarray(l1_snr_ts, dtype=np.complex128))

        # Maximize L1 SNR within causal light-travel window around each H1 sample.
        from scipy.ndimage import maximum_filter1d

        l1_max_win = maximum_filter1d(l1_abs, size=2 * max_shift_samples + 1, mode="nearest")
        quad_arr = np.hypot(h1_abs, l1_max_win)

        if sample_times_ref is None:
            sample_times_ref = t_arr
            best_quad = quad_arr
            best_h1_snr = h1_abs
            best_l1_snr = l1_max_win
            best_h1_gps = t_arr.copy()
            # Approximate L1 peak GPS within the causal window where quad exceeds threshold
            best_l1_gps = t_arr.copy()
            best_tid = [spec.template_id] * t_arr.size
            best_m1 = np.full(t_arr.size, spec.mass1_solar, dtype=np.float64)
            best_m2 = np.full(t_arr.size, spec.mass2_solar, dtype=np.float64)
            init_idx = np.flatnonzero(quad_arr >= snr_threshold)
            for k in init_idx:
                lo = max(0, k - max_shift_samples)
                hi = min(l1_abs.size, k + max_shift_samples + 1)
                best_l1_gps[k] = t_arr[lo + int(np.argmax(l1_abs[lo:hi]))]
        else:
            better = quad_arr > best_quad
            if np.any(better):
                best_quad[better] = quad_arr[better]
                best_h1_snr[better] = h1_abs[better]
                best_l1_snr[better] = l1_max_win[better]
                best_h1_gps[better] = t_arr[better]
                best_m1[better] = spec.mass1_solar
                best_m2[better] = spec.mass2_solar
                upd_idx = np.flatnonzero(better)
                for k in upd_idx:
                    best_tid[k] = spec.template_id
                    if quad_arr[k] >= snr_threshold:
                        lo = max(0, k - max_shift_samples)
                        hi = min(l1_abs.size, k + max_shift_samples + 1)
                        best_l1_gps[k] = t_arr[lo + int(np.argmax(l1_abs[lo:hi]))]

        logger.info("Blind template %s (%.1f+%.1f): max quad SNR=%.2f", spec.template_id, spec.mass1_solar, spec.mass2_solar, float(np.max(quad_arr)))

    triggers = cluster_triggers(
        times=sample_times_ref,
        quad_snr=best_quad,
        h1_snr=best_h1_snr,
        l1_snr=best_l1_snr,
        h1_gps=best_h1_gps,
        l1_gps=best_l1_gps,
        template_ids=best_tid,
        m1_arr=best_m1,
        m2_arr=best_m2,
        threshold=snr_threshold,
        cluster_window_s=cluster_window_s,
    )
    logger.info("Blind search found %d clustered trigger(s) >= SNR %.1f", len(triggers), snr_threshold)
    return triggers, sample_times_ref, best_h1_snr, best_l1_snr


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
    rows = payload["results"]
    cfg = payload["configuration"]

    lines = [
        "# OpenGWAI V2 — Software Injection & Blind Recovery Validation Report",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Git Commit:** `{payload.get('git_commit') or 'unavailable'}`",
        f"- **Noise Segment GPS:** `[{cfg['gps_start']:.1f}, {cfg['gps_end']:.1f}]` (`{cfg['duration_s']:.1f} s` @ `{cfg['sample_rate']} Hz`, well away from GW150914)",
        f"- **Approximant:** `{cfg['approximant']}` | **Random Seed:** `{cfg['seed']}`",
        f"- **Blind Trigger Threshold:** `quad SNR >= {cfg['snr_threshold']:.1f}` | **Match Window:** `±{cfg['match_window_s']:.2f} s`",
        "",
        "> **Scientific Disclaimer:**",
        f"> {s['scientific_limitations']}",
        "",
        "## 1. Summary Metrics",
        "",
        f"- **Total / Recovered / Missed / Failed:** `{s['total_injections']}` / `{s['recovered_count']}` / `{s['missed_count']}` / `{s['failed_count']}`",
        f"- **Recovery Rate:** `{s['recovery_rate'] * 100.0:.1f}%`",
        f"- **Mean |GPS Timing Error| (H1 / L1):** `{s['mean_abs_gps_error_h1_ms']}` ms / `{s['mean_abs_gps_error_l1_ms']}` ms",
        f"- **Max |GPS Timing Error|:** `{s['max_abs_gps_error_ms']}` ms",
        f"- **Mean Quadrature SNR Recovery Ratio (rec/opt):** `{s['mean_snr_recovery_ratio_quad']}`",
        f"- **Mean |Chirp-Mass Mismatch|:** `{s['mean_abs_chirp_mass_mismatch_solar']}` M☉",
        f"- **Mean |Total-Mass Mismatch|:** `{s['mean_abs_total_mass_mismatch_solar']}` M☉",
        f"- **H1/L1 Coincidence Consistency Rate:** `{s['coincidence_consistency_rate']}`",
        "",
        "## 2. Per-Injection Results",
        "",
        "| ID | Status | Inj (m1+m2 M☉) | Rec (m1+m2 M☉) | Opt Quad SNR | Rec Quad SNR | Err H1 (ms) | Err L1 (ms) | ΔMc (M☉) | Coinc OK |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    def _f(v: Any, fmt: str) -> str:
        return format(v, fmt) if isinstance(v, (int, float)) else "n/a"

    for r in rows:
        rec_m = f"{r['rec_mass1_solar']:.1f}+{r['rec_mass2_solar']:.1f}" if isinstance(r["rec_mass1_solar"], (int, float)) else "n/a"
        lines.append(
            f"| `{r['injection_id']}` | `{r['status']}` | `{r['inj_mass1_solar']:.1f}+{r['inj_mass2_solar']:.1f}` | "
            f"`{rec_m}` | `{_f(r['expected_opt_quad_snr'], '.2f')}` | `{_f(r['rec_coincident_quad_snr'], '.2f')}` | "
            f"`{_f(r['gps_error_h1_ms'], '+.2f')}` | `{_f(r['gps_error_l1_ms'], '+.2f')}` | "
            f"`{_f(r['chirp_mass_mismatch_solar'], '+.2f')}` | `{r['coincidence_consistent']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Detector-Response Modelling Limitations",
            "",
            "- Uses PyCBC `Detector.antenna_pattern` and `time_delay_from_earth_center` (long-wavelength, rigid-arm approximation).",
            "- Does not include calibration amplitude/phase uncertainties, frequency-dependent response, or non-stationary glitch vetoes.",
            "- Zero-spin `SEOBNRv4_opt` injections and fixed coarse blind grid exercise mismatch bookkeeping only, not full Bayesian parameter estimation.",
            "",
            "## 4. Figure",
            "",
            "- [injection_recovery_plot.png](injection_recovery_plot.png)",
            "",
        ]
    )
    return "\n".join(lines)


def generate_injection_plot(
    sample_times: np.ndarray,
    h1_snr_env: np.ndarray,
    l1_snr_env: np.ndarray,
    results: list[dict[str, Any]],
    noise_gps_start: float,
    output_path: Path,
    logger: logging.Logger,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise rg.MissingDependencyError(
            "Matplotlib is required for plotting. Install scripts/requirements_gw150914.txt."
        ) from exc

    t_rel = sample_times - noise_gps_start
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [1.3, 1.0]})

    axes[0].plot(t_rel, h1_snr_env, lw=0.7, color="#1f77b4", alpha=0.85, label="H1 blind max |SNR|")
    axes[0].plot(t_rel, l1_snr_env, lw=0.7, color="#d62728", alpha=0.75, label="L1 blind max |SNR| (causal win)")
    for r in results:
        t_inj = r["inj_tc_geocenter_gps"] - noise_gps_start
        color = "#2ca02c" if r["status"] == "recovered" else "#ff7f0e"
        axes[0].axvline(t_inj, color=color, ls="--", lw=1.1, label=f"{r['injection_id']} ({r['status']})")
    axes[0].set_xlabel(f"Time since GPS {noise_gps_start:.1f} (s)")
    axes[0].set_ylabel("Blind Matched-Filter |SNR|")
    axes[0].set_title("Blind Recovery SNR Envelope Across Clean Noise Segment (Software Injections Only)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.25, ls="--")

    ids = [r["injection_id"] for r in results]
    x = np.arange(len(ids))
    opt_q = [r["expected_opt_quad_snr"] or 0.0 for r in results]
    rec_q = [r["rec_coincident_quad_snr"] or 0.0 for r in results]
    w = 0.34
    axes[1].bar(x - w / 2, opt_q, width=w, color="#4c78a8", label="Expected Optimal Quad SNR (diagnostic)")
    axes[1].bar(x + w / 2, rec_q, width=w, color="#54a24b", label="Blind Recovered Quad SNR (non-coherent)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{r['injection_id']}\n({r['inj_mass1_solar']:.0f}+{r['inj_mass2_solar']:.0f} M☉)" for r in results])
    axes[1].set_ylabel("Quadrature SNR (non-coherent)")
    axes[1].set_title("Expected Optimal vs. Blind Recovered Coincident Quadrature SNR")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)


# =============================================================================
# CLI & Main Entrypoint
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OpenGWAI V2 — Software Injection & Blind Recovery Validation"
    )
    p.add_argument("--noise-center-gps", type=float, default=DEFAULT_NOISE_CENTER_GPS)
    p.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    p.add_argument("--sample-rate", type=int, default=rg.DEFAULT_SAMPLE_RATE)
    p.add_argument("--approximant", type=str, default=rg.DEFAULT_APPROXIMANT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--snr-threshold", type=float, default=DEFAULT_SNR_THRESHOLD)
    p.add_argument("--cluster-window", type=float, default=DEFAULT_CLUSTER_WINDOW_S)
    p.add_argument("--match-window", type=float, default=DEFAULT_MATCH_WINDOW_S)
    p.add_argument("--gwosc-host", type=str, default=rg.DEFAULT_GWOSC_HOST)
    p.add_argument("--cache-dir", type=str, default=str(rg.DEFAULT_CACHE_DIR))
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--local-h1", type=str, default=None)
    p.add_argument("--local-l1", type=str, default=None)
    p.add_argument("--skip-download", action="store_true")
    return p.parse_args(argv)


def run_experiment(ns: argparse.Namespace) -> dict[str, Any]:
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
    validate_noise_window_away_from_gw150914(base_cfg.gps_start, base_cfg.gps_end)

    injections = generate_injection_configs(
        noise_gps_start=base_cfg.gps_start,
        duration_s=base_cfg.duration_s,
        seed=ns.seed,
        approximant=base_cfg.approximant,
    )
    blind_templates = mg.build_mass_grid(BLIND_M1_GRID, BLIND_M2_GRID, include_references=False)
    pycbc_api = rg.ensure_pycbc()
    from pycbc.detector import Detector
    from pycbc.types import FrequencySeries

    pycbc_api["Detector"] = Detector
    pycbc_api["FrequencySeries"] = FrequencySeries

    records = {det: rg.acquire_detector_data(det, base_cfg, logger) for det in ("H1", "L1")}
    TimeSeries = pycbc_api["TimeSeries"]
    highpass_fir = pycbc_api["highpass_fir"]

    # Condition clean noise copies for PSD estimation (excluding injection windows).
    clean_cond = {}
    for det in ("H1", "L1"):
        rec = records[det]
        ts = TimeSeries(rec.raw_strain.copy(), delta_t=rec.delta_t_s, epoch=rec.slice_gps_start)
        clean_cond[det] = highpass_fir(ts, base_cfg.highpass_hz, base_cfg.highpass_order).crop(
            base_cfg.strain_crop_s, base_cfg.strain_crop_s
        )

    # First compute coarse exclusion windows around geocenter + max light-travel bound.
    pad_dt = rg.MAX_H1_L1_LIGHT_TRAVEL_S + 0.5
    ex_windows = [
        (
            inj.tc_geocenter_gps - DEFAULT_INJECTION_EXCLUSION_PRE_S - pad_dt,
            inj.tc_geocenter_gps + DEFAULT_INJECTION_EXCLUSION_POST_S + pad_dt,
        )
        for inj in injections
    ]
    clean_psds = {}
    for det in ("H1", "L1"):
        c_start = float(clean_cond[det].start_time)
        c_end = float(clean_cond[det].end_time)
        intervals = select_clean_psd_intervals(c_start, c_end, ex_windows, base_cfg.psd_seg_len_s)
        clean_psds[det] = estimate_clean_noise_psd(clean_cond[det], intervals, base_cfg, pycbc_api)

    injected_arrays, inj_meta, _exact_ex = inject_signals_into_noise(
        records, injections, base_cfg, pycbc_api, clean_psds, logger
    )
    injected_cond = {}
    for det in ("H1", "L1"):
        rec = records[det]
        ts = TimeSeries(injected_arrays[det], delta_t=rec.delta_t_s, epoch=rec.slice_gps_start)
        injected_cond[det] = highpass_fir(ts, base_cfg.highpass_hz, base_cfg.highpass_order).crop(
            base_cfg.strain_crop_s, base_cfg.strain_crop_s
        )

    blind_triggers, sample_times, h1_env, l1_env = run_blind_recovery(
        conditioned_injected=injected_cond,
        clean_psds=clean_psds,
        blind_templates=blind_templates,
        base_cfg=base_cfg,
        pycbc_api=pycbc_api,
        snr_threshold=ns.snr_threshold,
        cluster_window_s=ns.cluster_window,
        logger=logger,
    )

    results = match_recoveries_to_injections(
        inj_meta, blind_triggers, match_window_s=ns.match_window, timing_tolerance_s=base_cfg.timing_tolerance_s
    )
    summary = summarize_injection_results(results)

    cfg_payload = {
        **asdict(base_cfg),
        "gps_start": base_cfg.gps_start,
        "gps_end": base_cfg.gps_end,
        "seed": ns.seed,
        "snr_threshold": ns.snr_threshold,
        "cluster_window_s": ns.cluster_window,
        "match_window_s": ns.match_window,
        "exclusion_windows_gps": ex_windows,
        "blind_m1_grid": list(BLIND_M1_GRID),
        "blind_m2_grid": list(BLIND_M2_GRID),
        "blind_template_count": len(blind_templates),
        "injections": [asdict(i) for i in injections],
    }
    (output_dir / "injection_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    payload = {
        "experiment": "OpenGWAI V2 — Software Injection & Blind Recovery Validation",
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
        "blind_triggers": blind_triggers,
        "results": results,
    }
    write_csv(results, output_dir / "injection_results.csv")
    (output_dir / "injection_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "injection_validation_report.md").write_text(render_report_md(payload), encoding="utf-8")
    generate_injection_plot(
        sample_times, h1_env, l1_env, results, base_cfg.gps_start, output_dir / "injection_recovery_plot.png", logger
    )
    logger.info("Software injection validation complete. Outputs saved under %s", output_dir)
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
