#!/usr/bin/env python3
"""OpenGWAI V2 — GW150914 Detector-Frame Mass-Grid Template Sensitivity Experiment.

Evaluates a reproducible grid of detector-frame BBH component masses around the
known GW150914 event using PyCBC matched filtering on cached official GWOSC H1
and L1 data. Reuses the existing acquisition, validation, PSD conditioning,
template generation, and timing-comparison utilities from
``scripts/recover_gw150914.py`` without modifying previous experiments.

Scientific scope & limitations:
    - Known-event template sensitivity experiment only.
    - Does NOT claim a new gravitational-wave discovery.
    - Does NOT perform source-frame or Bayesian parameter estimation.
    - Does NOT establish statistical significance, false-alarm rate, or
      detector sensitivity.
    - ``coincident_quadrature_snr = sqrt(H1_SNR^2 + L1_SNR^2)`` is a
      non-coherent summary of independent single-detector peaks, NOT a
      coherent network matched-filter statistic.
    - The highest-SNR grid point does NOT necessarily represent the true
      physical masses of GW150914.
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

# Ensure sibling module recover_gw150914 can be imported regardless of cwd.
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recover_gw150914 as rg  # noqa: E402


# =============================================================================
# Default Grid & Reference Definitions
# =============================================================================

DEFAULT_M1_GRID: tuple[float, ...] = (34.0, 36.0, 38.0, 40.0, 42.0)
DEFAULT_M2_GRID: tuple[float, ...] = (26.0, 28.0, 30.0, 32.0, 34.0)

REFERENCE_BASELINE = (36.0, 29.0)
REFERENCE_CONVERTED_DETECTOR = (39.24, 31.61)  # Illustrative: 36 + 29 M_sun at z=0.09

DEFAULT_GRID_OUTPUT_DIR = Path("reports/gw150914_mass_grid")
DEFAULT_STRONG_FRACTION = 0.90

SCIENTIFIC_LIMITATIONS_TEXT = (
    "This is a known-event template sensitivity experiment around GW150914. "
    "It does NOT claim a new gravitational-wave discovery, source-frame parameter "
    "estimation, statistical significance, false-alarm rate (FAR), or detector "
    "sensitivity. A maximum-SNR grid point does not necessarily represent the true "
    "physical masses and is not a substitute for Bayesian parameter estimation. "
    "Quadrature SNR sqrt(H1_SNR^2 + L1_SNR^2) is a non-coherent summary of "
    "independent single-detector peaks, NOT a coherent network matched-filter statistic."
)

CSV_FIELDS: tuple[str, ...] = (
    "template_id",
    "entry_type",
    "mass_frame",
    "mass1_solar",
    "mass2_solar",
    "total_mass_solar",
    "mass_ratio_q",
    "status",
    "error_type",
    "error_message",
    "h1_event_snr",
    "h1_event_gps",
    "h1_minus_ref_ms",
    "h1_global_snr",
    "h1_global_matches_event",
    "l1_event_snr",
    "l1_event_gps",
    "l1_minus_ref_ms",
    "l1_global_snr",
    "l1_global_matches_event",
    "coincident_quadrature_snr",
    "dt_h1_minus_l1_ms",
    "within_physical_light_travel",
    "compatible_with_tolerance",
    "template_duration_s",
    "template_start_time_s",
    "template_peak_offset_ms",
    "snr_crop_applied_s",
    "note",
)


@dataclass(frozen=True)
class MassTemplateSpec:
    """One template entry in the mass-grid validation experiment."""

    template_id: str
    mass1_solar: float
    mass2_solar: float
    entry_type: str  # "grid" | "reference_baseline" | "reference_converted"
    mass_frame: str  # "detector" | "unspecified"
    note: str = ""

    @property
    def total_mass_solar(self) -> float:
        return float(self.mass1_solar + self.mass2_solar)

    @property
    def mass_ratio_q(self) -> float:
        return float(self.mass2_solar / self.mass1_solar)


# =============================================================================
# Mass-Grid Construction & Validation (Pure Python — testable without PyCBC)
# =============================================================================

def _validate_mass_pair(m1: float, m2: float) -> tuple[float, float]:
    m1_f = rg._require_finite_number("mass1_solar", m1, rg.WaveformError)
    m2_f = rg._require_finite_number("mass2_solar", m2, rg.WaveformError)
    if m1_f <= 0.0 or m2_f <= 0.0:
        raise rg.WaveformError(f"Component masses must be > 0 (got m1={m1_f}, m2={m2_f}).")
    if m1_f < m2_f:
        raise rg.WaveformError(
            f"Template masses must satisfy m1 >= m2 (got m1={m1_f}, m2={m2_f})."
        )
    return m1_f, m2_f


def build_mass_grid(
    m1_values: tuple[float, ...] = DEFAULT_M1_GRID,
    m2_values: tuple[float, ...] = DEFAULT_M2_GRID,
    include_references: bool = True,
) -> list[MassTemplateSpec]:
    """Build the validated, deduplicated detector-frame mass grid + reference templates."""
    if not m1_values or not m2_values:
        raise rg.WaveformError("m1_values and m2_values must be non-empty.")

    clean_m1 = [rg._require_finite_number("m1", v, rg.WaveformError) for v in m1_values]
    clean_m2 = [rg._require_finite_number("m2", v, rg.WaveformError) for v in m2_values]
    if any(v <= 0.0 for v in clean_m1) or any(v <= 0.0 for v in clean_m2):
        raise rg.WaveformError("All grid mass values must be strictly positive.")

    templates: list[MassTemplateSpec] = []
    seen_pairs: set[tuple[float, float]] = set()

    for m1 in clean_m1:
        for m2 in clean_m2:
            if m1 < m2:
                continue
            m1_f, m2_f = _validate_mass_pair(m1, m2)
            key = (round(m1_f, 6), round(m2_f, 6))
            if key in seen_pairs:
                raise rg.WaveformError(f"Duplicate mass combination in grid: ({m1_f}, {m2_f}).")
            seen_pairs.add(key)
            templates.append(
                MassTemplateSpec(
                    template_id=f"grid_m1_{m1_f:.2f}_m2_{m2_f:.2f}",
                    mass1_solar=m1_f,
                    mass2_solar=m2_f,
                    entry_type="grid",
                    mass_frame="detector",
                    note="Detector-frame mass-grid combination.",
                )
            )

    if include_references:
        ref_defs = (
            (
                "ref_baseline_36_29",
                REFERENCE_BASELINE[0],
                REFERENCE_BASELINE[1],
                "reference_baseline",
                "unspecified",
                "Original preserved baseline (36 + 29 M_sun; mass-frame convention not retroactively assigned).",
            ),
            (
                "ref_converted_39.24_31.61",
                REFERENCE_CONVERTED_DETECTOR[0],
                REFERENCE_CONVERTED_DETECTOR[1],
                "reference_converted",
                "detector",
                "Previous illustrative converted template: 36 + 29 M_sun source at assumed z=0.09 (NOT an authoritative posterior).",
            ),
        )
        for tid, rm1, rm2, entry_type, frame, note in ref_defs:
            m1_f, m2_f = _validate_mass_pair(rm1, rm2)
            key = (round(m1_f, 6), round(m2_f, 6))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            templates.append(
                MassTemplateSpec(
                    template_id=tid,
                    mass1_solar=m1_f,
                    mass2_solar=m2_f,
                    entry_type=entry_type,
                    mass_frame=frame,
                    note=note,
                )
            )

    if not templates:
        raise rg.WaveformError("No valid m1 >= m2 template combinations generated.")
    return templates


# =============================================================================
# Conditioning & Matched Filtering (Reuses Cached Data & PSDs)
# =============================================================================

def prepare_detector_cache(
    detector: str,
    base_cfg: rg.AnalysisConfig,
    pycbc_api: dict[str, Any],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Acquire GWOSC data, condition strain, and estimate Welch PSD once per detector."""
    record = rg.acquire_detector_data(detector, base_cfg, logger)
    TimeSeries = pycbc_api["TimeSeries"]
    highpass_fir = pycbc_api["highpass_fir"]
    welch = pycbc_api["welch"]
    interpolate = pycbc_api["interpolate"]
    inverse_spectrum_truncation = pycbc_api["inverse_spectrum_truncation"]

    logger.info("[%s] Conditioning strain once (highpass FIR %.1f Hz, order=%d)", detector, base_cfg.highpass_hz, base_cfg.highpass_order)
    raw_ts = TimeSeries(
        record.raw_strain.copy(),
        delta_t=record.delta_t_s,
        epoch=record.slice_gps_start,
    )
    hp_ts = highpass_fir(raw_ts, frequency=base_cfg.highpass_hz, order=base_cfg.highpass_order)
    conditioned = hp_ts.crop(base_cfg.strain_crop_s, base_cfg.strain_crop_s)
    if len(conditioned) == 0:
        raise rg.ConditioningError(f"[{detector}] Conditioned strain is empty after cropping.")

    seg_len = int(round(base_cfg.psd_seg_len_s * record.sample_rate_hz))
    seg_stride = int(round(base_cfg.psd_seg_stride_s * record.sample_rate_hz))
    max_filter_len = int(round(base_cfg.psd_max_filter_s * record.sample_rate_hz))
    if len(conditioned) < 2 * seg_len:
        raise rg.ConditioningError(
            f"[{detector}] Conditioned strain ({len(conditioned)} samples) is too short for Welch PSD."
        )

    logger.info(
        "[%s] Estimating Welch PSD once (seg_len=%.1fs, stride=%.1fs, avg=%s)",
        detector,
        base_cfg.psd_seg_len_s,
        base_cfg.psd_seg_stride_s,
        base_cfg.psd_avg_method,
    )
    psd = welch(
        conditioned,
        seg_len=seg_len,
        seg_stride=seg_stride,
        avg_method=base_cfg.psd_avg_method,
    )
    psd = interpolate(psd, conditioned.delta_f)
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

    return {
        "detector": detector,
        "record": record,
        "conditioned": conditioned,
        "psd": psd,
    }


def _extract_snr_peaks(
    snr_ts: Any,
    reference_gps: float,
    event_search_window_s: float,
    crop_s: float,
    detector: str,
) -> dict[str, Any]:
    snr_cropped = snr_ts.crop(crop_s, crop_s)
    if len(snr_cropped) == 0:
        raise rg.ConditioningError(f"[{detector}] SNR series empty after cropping.")

    snr_times = np.asarray(snr_cropped.sample_times, dtype=np.float64)
    snr_abs = np.abs(np.asarray(snr_cropped, dtype=np.complex128))
    if not np.all(np.isfinite(snr_abs)):
        raise rg.ConditioningError(f"[{detector}] Non-finite values in SNR time series.")

    g_idx = int(np.argmax(snr_abs))
    ev_mask = np.abs(snr_times - reference_gps) <= event_search_window_s
    if not np.any(ev_mask):
        raise rg.ConditioningError(
            f"[{detector}] Event search window ±{event_search_window_s}s outside cropped SNR series."
        )
    ev_indices = np.flatnonzero(ev_mask)
    e_idx = int(ev_indices[np.argmax(snr_abs[ev_indices])])

    return {
        "event_snr": float(snr_abs[e_idx]),
        "event_gps": float(snr_times[e_idx]),
        "event_minus_ref_ms": float((snr_times[e_idx] - reference_gps) * 1000.0),
        "global_snr": float(snr_abs[g_idx]),
        "global_matches_event": bool(g_idx == e_idx),
    }


def evaluate_template_on_cache(
    spec: MassTemplateSpec,
    base_cfg: rg.AnalysisConfig,
    detector_caches: dict[str, dict[str, Any]],
    pycbc_api: dict[str, Any],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run PyCBC matched filtering for one template across cached H1 and L1 data/PSDs."""
    row: dict[str, Any] = {
        "template_id": spec.template_id,
        "entry_type": spec.entry_type,
        "mass_frame": spec.mass_frame,
        "mass1_solar": spec.mass1_solar,
        "mass2_solar": spec.mass2_solar,
        "total_mass_solar": spec.total_mass_solar,
        "mass_ratio_q": spec.mass_ratio_q,
        "status": "completed",
        "error_type": "",
        "error_message": "",
        "h1_event_snr": None,
        "h1_event_gps": None,
        "h1_minus_ref_ms": None,
        "h1_global_snr": None,
        "h1_global_matches_event": None,
        "l1_event_snr": None,
        "l1_event_gps": None,
        "l1_minus_ref_ms": None,
        "l1_global_snr": None,
        "l1_global_matches_event": None,
        "coincident_quadrature_snr": None,
        "dt_h1_minus_l1_ms": None,
        "within_physical_light_travel": None,
        "compatible_with_tolerance": None,
        "template_duration_s": None,
        "template_start_time_s": None,
        "template_peak_offset_ms": None,
        "snr_crop_applied_s": None,
        "note": spec.note,
    }

    try:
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
            mass_frame=spec.mass_frame,
            redshift=None,
            spin1z=base_cfg.spin1z,
            spin2z=base_cfg.spin2z,
            event_search_window_s=base_cfg.event_search_window_s,
            timing_tolerance_s=base_cfg.timing_tolerance_s,
        )
        rg.validate_config(tmpl_cfg)

        ref_cond = detector_caches["H1"]["conditioned"]
        template, tmpl_duration_s, tmpl_start_time_s, tmpl_peak_offset_ms = rg.generate_template(
            cfg=tmpl_cfg,
            target_length=len(ref_cond),
            delta_t=float(ref_cond.delta_t),
            pycbc_api=pycbc_api,
        )
        snr_crop_s = max(base_cfg.snr_crop_s, abs(tmpl_start_time_s) + 0.5)

        matched_filter = pycbc_api["matched_filter"]
        peaks: dict[str, dict[str, Any]] = {}
        for det in ("H1", "L1"):
            cond = detector_caches[det]["conditioned"]
            psd = detector_caches[det]["psd"]
            if len(cond) != len(ref_cond):
                raise rg.ConditioningError(
                    f"Conditioned segment lengths differ between H1 ({len(ref_cond)}) and {det} ({len(cond)})."
                )
            snr_ts = matched_filter(
                template,
                cond,
                psd=psd,
                low_frequency_cutoff=base_cfg.f_lower_hz,
                high_frequency_cutoff=base_cfg.f_upper_hz,
            )
            peaks[det] = _extract_snr_peaks(
                snr_ts=snr_ts,
                reference_gps=base_cfg.reference_gps,
                event_search_window_s=base_cfg.event_search_window_s,
                crop_s=snr_crop_s,
                detector=det,
            )

        timing = rg.evaluate_detector_timing(
            h1_peak_gps=peaks["H1"]["event_gps"],
            l1_peak_gps=peaks["L1"]["event_gps"],
            reference_gps=base_cfg.reference_gps,
            tolerance_s=base_cfg.timing_tolerance_s,
        )
        quad_snr = float(math.hypot(peaks["H1"]["event_snr"], peaks["L1"]["event_snr"]))

        row.update(
            {
                "h1_event_snr": peaks["H1"]["event_snr"],
                "h1_event_gps": peaks["H1"]["event_gps"],
                "h1_minus_ref_ms": peaks["H1"]["event_minus_ref_ms"],
                "h1_global_snr": peaks["H1"]["global_snr"],
                "h1_global_matches_event": peaks["H1"]["global_matches_event"],
                "l1_event_snr": peaks["L1"]["event_snr"],
                "l1_event_gps": peaks["L1"]["event_gps"],
                "l1_minus_ref_ms": peaks["L1"]["event_minus_ref_ms"],
                "l1_global_snr": peaks["L1"]["global_snr"],
                "l1_global_matches_event": peaks["L1"]["global_matches_event"],
                "coincident_quadrature_snr": quad_snr,
                "dt_h1_minus_l1_ms": timing["dt_h1_minus_l1_ms"],
                "within_physical_light_travel": timing["within_physical_light_travel"],
                "compatible_with_tolerance": timing["compatible_with_tolerance"],
                "template_duration_s": tmpl_duration_s,
                "template_start_time_s": tmpl_start_time_s,
                "template_peak_offset_ms": tmpl_peak_offset_ms,
                "snr_crop_applied_s": snr_crop_s,
            }
        )
        logger.info(
            "[%s] m1=%.2f m2=%.2f | H1=%.2f L1=%.2f quad=%.2f | Δt=%.2f ms | dur=%.3fs",
            spec.entry_type,
            spec.mass1_solar,
            spec.mass2_solar,
            peaks["H1"]["event_snr"],
            peaks["L1"]["event_snr"],
            quad_snr,
            timing["dt_h1_minus_l1_ms"],
            tmpl_duration_s,
        )
    except Exception as exc:
        row["status"] = "failed"
        row["error_type"] = type(exc).__name__
        row["error_message"] = str(exc)
        logger.error(
            "[FAILED] %s (m1=%.2f, m2=%.2f): %s: %s",
            spec.template_id,
            spec.mass1_solar,
            spec.mass2_solar,
            row["error_type"],
            row["error_message"],
        )

    return row


# =============================================================================
# Analysis & Serialization (Pure Python — testable without PyCBC)
# =============================================================================

def summarize_grid_results(
    rows: list[dict[str, Any]],
    strong_fraction: float = DEFAULT_STRONG_FRACTION,
) -> dict[str, Any]:
    """Summarize completed/failed grid runs, SNR maxima, strong region, and timing."""
    completed = [r for r in rows if r.get("status") == "completed"]
    failed = [r for r in rows if r.get("status") != "completed"]

    summary: dict[str, Any] = {
        "total_attempted": len(rows),
        "total_completed": len(completed),
        "total_failed": len(failed),
        "failed_templates": [
            {
                "template_id": r["template_id"],
                "mass1_solar": r["mass1_solar"],
                "mass2_solar": r["mass2_solar"],
                "error_type": r.get("error_type", ""),
                "error_message": r.get("error_message", ""),
            }
            for r in failed
        ],
        "best_h1": None,
        "best_l1": None,
        "best_coincident_quadrature": None,
        "strong_dual_detector_region": [],
        "strong_region_threshold_fraction": float(strong_fraction),
        "timing_summary": None,
        "coincident_quadrature_snr_definition": (
            "sqrt(H1_SNR^2 + L1_SNR^2) from independent single-detector event-window "
            "peaks; NOT a coherent network matched-filter statistic."
        ),
        "scientific_limitations": SCIENTIFIC_LIMITATIONS_TEXT,
    }

    if not completed:
        return summary

    def _slim(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "template_id": r["template_id"],
            "entry_type": r["entry_type"],
            "mass_frame": r["mass_frame"],
            "mass1_solar": r["mass1_solar"],
            "mass2_solar": r["mass2_solar"],
            "h1_event_snr": r["h1_event_snr"],
            "l1_event_snr": r["l1_event_snr"],
            "coincident_quadrature_snr": r["coincident_quadrature_snr"],
            "dt_h1_minus_l1_ms": r["dt_h1_minus_l1_ms"],
        }

    best_h1 = max(completed, key=lambda r: float(r["h1_event_snr"]))
    best_l1 = max(completed, key=lambda r: float(r["l1_event_snr"]))
    best_quad = max(completed, key=lambda r: float(r["coincident_quadrature_snr"]))
    h1_thresh = strong_fraction * float(best_h1["h1_event_snr"])
    l1_thresh = strong_fraction * float(best_l1["l1_event_snr"])

    strong = [
        _slim(r)
        for r in completed
        if float(r["h1_event_snr"]) >= h1_thresh and float(r["l1_event_snr"]) >= l1_thresh
    ]
    strong.sort(key=lambda r: float(r["coincident_quadrature_snr"]), reverse=True)

    dts = np.array([float(r["dt_h1_minus_l1_ms"]) for r in completed], dtype=np.float64)
    n_light = sum(1 for r in completed if r.get("within_physical_light_travel"))
    n_tol = sum(1 for r in completed if r.get("compatible_with_tolerance"))

    summary.update(
        {
            "best_h1": _slim(best_h1),
            "best_l1": _slim(best_l1),
            "best_coincident_quadrature": _slim(best_quad),
            "h1_strong_threshold_snr": float(h1_thresh),
            "l1_strong_threshold_snr": float(l1_thresh),
            "strong_dual_detector_region": strong,
            "timing_summary": {
                "dt_h1_minus_l1_min_ms": float(np.min(dts)),
                "dt_h1_minus_l1_max_ms": float(np.max(dts)),
                "dt_h1_minus_l1_median_ms": float(np.median(dts)),
                "dt_h1_minus_l1_mean_ms": float(np.mean(dts)),
                "dt_h1_minus_l1_std_ms": float(np.std(dts)),
                "within_physical_light_travel_count": int(n_light),
                "compatible_with_tolerance_count": int(n_tol),
                "max_light_travel_ms": float(rg.MAX_H1_L1_LIGHT_TRAVEL_S * 1000.0),
            },
        }
    )
    return summary


def write_grid_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write all attempted template rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def write_grid_json(payload: dict[str, Any], path: Path) -> None:
    """Write full grid results and provenance metadata to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def render_grid_summary_md(payload: dict[str, Any]) -> str:
    """Render a scientific Markdown summary of the mass-grid experiment."""
    s = payload["summary"]
    cfg = payload["configuration"]
    rows = payload["results"]

    lines = [
        "# OpenGWAI V2 — GW150914 Detector-Frame Mass-Grid Summary",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Git Commit:** `{payload.get('git_commit') or 'unavailable'}`",
        f"- **Approximant:** `{cfg['approximant']}` | **Spins:** `χ1z={cfg['spin1z']}`, `χ2z={cfg['spin2z']}`",
        f"- **Reference GPS:** `{cfg['reference_gps']:.1f} s` | **Band:** `{cfg['f_lower_hz']:.1f}–{cfg['f_upper_hz']:.1f} Hz`",
        f"- **Attempted / Completed / Failed:** `{s['total_attempted']}` / `{s['total_completed']}` / `{s['total_failed']}`",
        "",
        "> **Scientific Limitations:**",
        f"> {s['scientific_limitations']}",
        "",
        "## 1. Key Grid Maxima (Descriptive Only — Not Parameter Estimation)",
        "",
    ]

    if s["total_completed"] > 0:
        for label, key in (
            ("Highest H1 Event-Window |SNR|", "best_h1"),
            ("Highest L1 Event-Window |SNR|", "best_l1"),
            ("Highest Coincident Quadrature SNR (non-coherent)", "best_coincident_quadrature"),
        ):
            item = s[key]
            lines.append(
                f"- **{label}:** `m1={item['mass1_solar']:.2f} M☉, m2={item['mass2_solar']:.2f} M☉` "
                f"(`{item['entry_type']}`, frame=`{item['mass_frame']}`) — "
                f"H1=`{item['h1_event_snr']:.2f}`, L1=`{item['l1_event_snr']:.2f}`, "
                f"Quad=`{item['coincident_quadrature_snr']:.2f}`, "
                f"Δt(H1−L1)=`{item['dt_h1_minus_l1_ms']:+.2f} ms`"
            )
        tm = s["timing_summary"]
        lines.extend(
            [
                "",
                "## 2. Timing Consistency Across Completed Templates",
                "",
                f"- **Δt(H1 − L1) Range:** `[{tm['dt_h1_minus_l1_min_ms']:+.2f}, {tm['dt_h1_minus_l1_max_ms']:+.2f}] ms`",
                f"- **Median / Mean / Std:** `{tm['dt_h1_minus_l1_median_ms']:+.2f}` / `{tm['dt_h1_minus_l1_mean_ms']:+.2f}` / `{tm['dt_h1_minus_l1_std_ms']:.2f} ms`",
                f"- **Within Physical Light-Travel Bound (±{tm['max_light_travel_ms']:.3f} ms):** `{tm['within_physical_light_travel_count']}/{s['total_completed']}`",
                f"- **Compatible Within Tolerance:** `{tm['compatible_with_tolerance_count']}/{s['total_completed']}`",
                "",
                f"## 3. Strong Dual-Detector Response Region (≥ {s['strong_region_threshold_fraction'] * 100:.0f}% of each detector's max SNR)",
                "",
                f"Thresholds: H1 ≥ `{s['h1_strong_threshold_snr']:.2f}`, L1 ≥ `{s['l1_strong_threshold_snr']:.2f}` ({len(s['strong_dual_detector_region'])} template(s)).",
                "",
                "| Template | m1 (M☉) | m2 (M☉) | H1 SNR | L1 SNR | Quad SNR (non-coherent) | Δt (ms) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in s["strong_dual_detector_region"]:
            lines.append(
                f"| `{item['template_id']}` | `{item['mass1_solar']:.2f}` | `{item['mass2_solar']:.2f}` | "
                f"`{item['h1_event_snr']:.2f}` | `{item['l1_event_snr']:.2f}` | "
                f"`{item['coincident_quadrature_snr']:.2f}` | `{item['dt_h1_minus_l1_ms']:+.2f}` |"
            )
    else:
        lines.append("No completed template evaluations were recorded.")

    if s["failed_templates"]:
        lines.extend(
            [
                "",
                "## 4. Failed Combinations",
                "",
                "| Template | m1 (M☉) | m2 (M☉) | Error Type | Message |",
                "| :--- | ---: | ---: | :--- | :--- |",
            ]
        )
        for f in s["failed_templates"]:
            lines.append(
                f"| `{f['template_id']}` | `{f['mass1_solar']:.2f}` | `{f['mass2_solar']:.2f}` | "
                f"`{f['error_type']}` | {f['error_message']} |"
            )

    lines.extend(
        [
            "",
            "## 5. Full Template Table",
            "",
            "| Template | Type | Frame | m1 (M☉) | m2 (M☉) | Status | H1 SNR | L1 SNR | Quad SNR | Δt (ms) | Dur (s) |",
            "| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        def _fmt(val: Any, fmt: str) -> str:
            return format(val, fmt) if isinstance(val, (int, float)) else "n/a"

        lines.append(
            f"| `{r['template_id']}` | `{r['entry_type']}` | `{r['mass_frame']}` | "
            f"`{r['mass1_solar']:.2f}` | `{r['mass2_solar']:.2f}` | `{r['status']}` | "
            f"`{_fmt(r['h1_event_snr'], '.2f')}` | `{_fmt(r['l1_event_snr'], '.2f')}` | "
            f"`{_fmt(r['coincident_quadrature_snr'], '.2f')}` | `{_fmt(r['dt_h1_minus_l1_ms'], '+.2f')}` | "
            f"`{_fmt(r['template_duration_s'], '.3f')}` |"
        )

    lines.extend(
        [
            "",
            "## 6. Generated Figures",
            "",
            "- [mass_grid_snr_heatmap.png](mass_grid_snr_heatmap.png)",
            "- [mass_grid_h1_snr.png](mass_grid_h1_snr.png)",
            "- [mass_grid_l1_snr.png](mass_grid_l1_snr.png)",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# Heatmap Visualization
# =============================================================================

def generate_grid_figures(
    rows: list[dict[str, Any]],
    m1_values: tuple[float, ...],
    m2_values: tuple[float, ...],
    output_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate quadrature, H1, and L1 SNR heatmaps across the detector-frame mass grid."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise rg.MissingDependencyError(
            "Matplotlib is required to generate mass-grid heatmaps. Install with:\n"
            "  pip install -r scripts/requirements_gw150914.txt"
        ) from exc

    grid_rows = [r for r in rows if r["entry_type"] == "grid" and r["status"] == "completed"]
    ref_rows = [r for r in rows if r["entry_type"] != "grid" and r["status"] == "completed"]
    m1_sorted = sorted(set(m1_values))
    m2_sorted = sorted(set(m2_values))

    def _build_matrix(metric_key: str) -> np.ndarray:
        mat = np.full((len(m2_sorted), len(m1_sorted)), np.nan, dtype=np.float64)
        for r in grid_rows:
            if r["mass1_solar"] in m1_sorted and r["mass2_solar"] in m2_sorted:
                ix = m1_sorted.index(r["mass1_solar"])
                iy = m2_sorted.index(r["mass2_solar"])
                mat[iy, ix] = float(r[metric_key])
        return mat

    specs = (
        (
            "coincident_quadrature_snr",
            "mass_grid_snr_heatmap.png",
            "GW150914 Mass Grid — Coincident Quadrature SNR (non-coherent √(H1²+L1²))",
            "Coincident Quadrature SNR",
            "viridis",
        ),
        (
            "h1_event_snr",
            "mass_grid_h1_snr.png",
            "GW150914 Mass Grid — H1 Event-Window |SNR|",
            "H1 |SNR|",
            "Blues",
        ),
        (
            "l1_event_snr",
            "mass_grid_l1_snr.png",
            "GW150914 Mass Grid — L1 Event-Window |SNR|",
            "L1 |SNR|",
            "Reds",
        ),
    )

    created: list[str] = []
    for metric_key, filename, title, cbar_label, cmap_name in specs:
        mat = _build_matrix(metric_key)
        fig, ax = plt.subplots(figsize=(8.4, 6.2))
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="#eeeeee")
        im = ax.imshow(
            mat,
            origin="lower",
            aspect="auto",
            extent=[m1_sorted[0] - 1.0, m1_sorted[-1] + 1.0, m2_sorted[0] - 1.0, m2_sorted[-1] + 1.0],
            cmap=cmap,
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(cbar_label)

        for iy, m2_v in enumerate(m2_sorted):
            for ix, m1_v in enumerate(m1_sorted):
                val = mat[iy, ix]
                if math.isfinite(val):
                    vmax = np.nanmax(mat)
                    vmin = np.nanmin(mat)
                    norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
                    text_color = "white" if (cmap_name != "viridis" and norm_v > 0.6) or (cmap_name == "viridis" and norm_v < 0.45) else "black"
                    ax.text(m1_v, m2_v, f"{val:.2f}", ha="center", va="center", fontsize=8.5, color=text_color, fontweight="bold")

        markers = {
            "reference_baseline": ("o", "#ff7f0e", "Baseline (36, 29; frame unspec.)"),
            "reference_converted": ("*", "#00d9ff", "Converted (39.24, 31.61; z=0.09)"),
        }
        for rr in ref_rows:
            marker, color, lbl = markers.get(rr["entry_type"], ("s", "#333333", rr["template_id"]))
            val = float(rr[metric_key])
            ax.scatter(
                [rr["mass1_solar"]],
                [rr["mass2_solar"]],
                s=130 if marker == "*" else 90,
                marker=marker,
                color=color,
                edgecolors="black",
                linewidths=0.9,
                zorder=6,
                label=f"{lbl}: {val:.2f}",
            )

        ax.set_xticks(m1_sorted)
        ax.set_yticks(m2_sorted)
        ax.set_xlabel("Detector-Frame Mass 1, m1 (M☉)")
        ax.set_ylabel("Detector-Frame Mass 2, m2 (M☉)")
        ax.set_title(title, fontweight="bold", pad=12)
        if ref_rows:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
        fig.text(
            0.5,
            0.01,
            "Known-event sensitivity grid only — not Bayesian parameter estimation or discovery claim.",
            ha="center",
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=[0.0, 0.03, 1.0, 1.0])
        out_path = output_dir / filename
        fig.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        created.append(filename)
        logger.info("Saved figure: %s", out_path)

    return created


# =============================================================================
# CLI & Main Entrypoint
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OpenGWAI V2 — GW150914 Detector-Frame Mass-Grid Validation"
    )
    parser.add_argument("--reference-gps", type=float, default=rg.GW150914_GPS_REF)
    parser.add_argument("--sample-rate", type=int, default=rg.DEFAULT_SAMPLE_RATE)
    parser.add_argument("--duration", type=float, default=rg.DEFAULT_DURATION_S)
    parser.add_argument("--highpass-hz", type=float, default=rg.DEFAULT_HIGHPASS_HZ)
    parser.add_argument("--highpass-order", type=int, default=rg.DEFAULT_HIGHPASS_ORDER)
    parser.add_argument("--f-lower", type=float, default=rg.DEFAULT_FLOW_HZ)
    parser.add_argument("--f-upper", type=float, default=rg.DEFAULT_FHIGH_HZ)
    parser.add_argument("--psd-seg-len", type=float, default=rg.DEFAULT_PSD_SEG_LEN_S)
    parser.add_argument("--psd-seg-stride", type=float, default=rg.DEFAULT_PSD_SEG_STRIDE_S)
    parser.add_argument("--psd-max-filter", type=float, default=rg.DEFAULT_PSD_MAX_FILTER_S)
    parser.add_argument("--psd-avg-method", choices=("median", "mean", "median-mean"), default="median")
    parser.add_argument("--strain-crop", type=float, default=rg.DEFAULT_STRAIN_CROP_S)
    parser.add_argument("--snr-crop", type=float, default=rg.DEFAULT_SNR_CROP_S)
    parser.add_argument("--approximant", type=str, default=rg.DEFAULT_APPROXIMANT)
    parser.add_argument("--spin1z", type=float, default=rg.DEFAULT_SPIN1Z)
    parser.add_argument("--spin2z", type=float, default=rg.DEFAULT_SPIN2Z)
    parser.add_argument("--event-search-window", type=float, default=0.5)
    parser.add_argument("--timing-tolerance", type=float, default=rg.TIMING_TOLERANCE_S)
    parser.add_argument("--strong-fraction", type=float, default=DEFAULT_STRONG_FRACTION)
    parser.add_argument("--gwosc-host", type=str, default=rg.DEFAULT_GWOSC_HOST)
    parser.add_argument("--cache-dir", type=str, default=str(rg.DEFAULT_CACHE_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_GRID_OUTPUT_DIR))
    parser.add_argument("--local-h1", type=str, default=None)
    parser.add_argument("--local-l1", type=str, default=None)
    parser.add_argument("--skip-download", action="store_true")
    return parser.parse_args(argv)


def run_mass_grid(ns: argparse.Namespace) -> dict[str, Any]:
    output_dir = rg.setup_output_dir(Path(ns.output_dir))
    logger = rg.configure_logging(output_dir)

    base_cfg = rg.AnalysisConfig(
        reference_gps=ns.reference_gps,
        sample_rate=ns.sample_rate,
        duration_s=ns.duration,
        highpass_hz=ns.highpass_hz,
        highpass_order=ns.highpass_order,
        f_lower_hz=ns.f_lower,
        f_upper_hz=ns.f_upper,
        psd_seg_len_s=ns.psd_seg_len,
        psd_seg_stride_s=ns.psd_seg_stride,
        psd_max_filter_s=ns.psd_max_filter,
        psd_avg_method=ns.psd_avg_method,
        strain_crop_s=ns.strain_crop,
        snr_crop_s=ns.snr_crop,
        approximant=ns.approximant,
        mass1_solar=REFERENCE_BASELINE[0],
        mass2_solar=REFERENCE_BASELINE[1],
        mass_frame="unspecified",
        redshift=None,
        spin1z=ns.spin1z,
        spin2z=ns.spin2z,
        event_search_window_s=ns.event_search_window,
        timing_tolerance_s=ns.timing_tolerance,
        gwosc_host=ns.gwosc_host,
        output_dir=ns.output_dir,
        cache_dir=ns.cache_dir,
        local_h1=ns.local_h1,
        local_l1=ns.local_l1,
        skip_download=ns.skip_download,
    )
    rg.validate_config(base_cfg)
    templates = build_mass_grid(DEFAULT_M1_GRID, DEFAULT_M2_GRID, include_references=True)
    logger.info("Prepared %d unique templates (%d grid + references)", len(templates), sum(1 for t in templates if t.entry_type == "grid"))

    pycbc_api = rg.ensure_pycbc()
    detector_caches = {
        det: prepare_detector_cache(det, base_cfg, pycbc_api, logger)
        for det in ("H1", "L1")
    }

    rows = [
        evaluate_template_on_cache(spec, base_cfg, detector_caches, pycbc_api, logger)
        for spec in templates
    ]
    summary = summarize_grid_results(rows, strong_fraction=ns.strong_fraction)
    figure_files = generate_grid_figures(rows, DEFAULT_M1_GRID, DEFAULT_M2_GRID, output_dir, logger)

    data_sources = {}
    for det, cache in detector_caches.items():
        rec = cache["record"]
        data_sources[det] = {
            "source_url": rec.source_url,
            "local_path": rec.local_path,
            "sha256": rec.sha256,
            "file_size_bytes": rec.file_size_bytes,
            "from_cache": rec.from_cache,
            "file_gps_start": rec.file_gps_start,
            "file_duration_s": rec.file_duration_s,
            "slice_gps_start": rec.slice_gps_start,
            "slice_gps_end": rec.slice_gps_end,
            "grid_snap_offset_s": rec.grid_snap_offset_s,
            "dq_summary": rec.dq_summary,
        }

    cfg_dict = asdict(base_cfg)
    cfg_dict["gps_start"] = base_cfg.gps_start
    cfg_dict["gps_end"] = base_cfg.gps_end
    cfg_dict["m1_grid"] = list(DEFAULT_M1_GRID)
    cfg_dict["m2_grid"] = list(DEFAULT_M2_GRID)

    payload = {
        "experiment": "OpenGWAI V2 — GW150914 Detector-Frame Mass-Grid Validation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "git_commit": rg.get_git_commit(),
        "package_versions": rg.get_package_versions(),
        "command_line": sys.argv,
        "configuration": cfg_dict,
        "data_sources": data_sources,
        "summary": summary,
        "figures": figure_files,
        "results": rows,
    }

    write_grid_csv(rows, output_dir / "mass_grid_results.csv")
    write_grid_json(payload, output_dir / "mass_grid_results.json")
    (output_dir / "mass_grid_summary.md").write_text(
        render_grid_summary_md(payload), encoding="utf-8"
    )
    logger.info("Mass-grid experiment complete. Outputs saved under %s", output_dir)
    return payload


def main(argv: list[str] | None = None) -> int:
    try:
        ns = parse_args(argv)
        run_mass_grid(ns)
        return 0
    except rg.PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
