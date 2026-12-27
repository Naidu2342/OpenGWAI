#!/usr/bin/env python3
"""OpenGWAI V2 — Reproducible GW150914 Matched-Filter Recovery Pipeline.

Retrieves official public LIGO Hanford (H1) and Livingston (L1) strain data
around GW150914 from GWOSC, validates data integrity and provenance, performs
frequency-domain PSD estimation and conditioning, runs PyCBC matched filtering
with a documented BBH waveform template, compares H1 and L1 responses including
inter-detector arrival-time consistency, and writes publication-quality figures
and machine-readable reports under ``reports/gw150914_recovery/``.

Scientific scope:
    Recovering the known GW150914 event validates baseline pipeline operation
    only. It does NOT claim a new detection and does NOT establish sensitivity
    or false-alarm rates for unknown events.

Runtime note:
    Designed for Google Colab or compatible Linux environments with PyCBC and
    GWOSC installed. Native Windows execution of PyCBC is not assumed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import h5py
import numpy as np


# =============================================================================
# Constants & Published Reference Values
# =============================================================================

EVENT_NAME = "GW150914"
GW150914_GPS_REF = 1126259462.4  # Official GWOSC/GWTC-1 event GPS reference time (s)
DETECTORS: tuple[str, ...] = ("H1", "L1")

# Physical light-travel time between LIGO-Hanford (H1) and LIGO-Livingston (L1)
# Straight-line chord distance ~3002 km / c = 10.012 ms.
MAX_H1_L1_LIGHT_TRAVEL_S = 0.010012
# Documented timing tolerance beyond light-travel bound for single-template PE error.
TIMING_TOLERANCE_S = 0.005
# Published GW150914 arrival-time offset note: L1 arrived ~6.9 ms before H1
# (t_H1 - t_L1 ≈ +0.0069 s; Abbott et al., PRL 116, 061102, 2016).
PUBLISHED_DT_H1_MINUS_L1_S = 0.0069

# Baseline template defaults preserved from the original V2 configuration.
# Note: the original baseline mass-frame convention was not documented and is
# intentionally not retroactively labeled as source-frame or detector-frame.
DEFAULT_APPROXIMANT = "SEOBNRv4_opt"
DEFAULT_MASS1_SOLAR = 36.0
DEFAULT_MASS2_SOLAR = 29.0
DEFAULT_MASS_FRAME = "unspecified"
VALID_MASS_FRAMES: tuple[str, ...] = ("unspecified", "detector", "source")
MASS_CONVERSION_FORMULA = "m_detector = m_source * (1 + z)"
ILLUSTRATIVE_REDSHIFT = 0.09  # Illustrative assumption only; NOT an authoritative GW150914 posterior
DEFAULT_SPIN1Z = 0.0
DEFAULT_SPIN2Z = 0.0

DEFAULT_SAMPLE_RATE = 4096
DEFAULT_DURATION_S = 128.0
DEFAULT_HIGHPASS_HZ = 15.0
DEFAULT_HIGHPASS_ORDER = 512
DEFAULT_FLOW_HZ = 20.0
DEFAULT_FHIGH_HZ = 1024.0
DEFAULT_PSD_SEG_LEN_S = 4.0
DEFAULT_PSD_SEG_STRIDE_S = 2.0
DEFAULT_PSD_MAX_FILTER_S = 4.0
DEFAULT_STRAIN_CROP_S = 2.0
DEFAULT_SNR_CROP_S = 4.0
DEFAULT_GWOSC_HOST = "https://gwosc.org"
DEFAULT_OUTPUT_DIR = Path("reports/gw150914_recovery")
DEFAULT_DETECTOR_FRAME_OUTPUT_DIR = Path("reports/gw150914_recovery_detector_frame")
DEFAULT_CACHE_DIR = Path("data/gwosc_cache")
MAX_ZERO_FRACTION = 0.01
REQUEST_TIMEOUT_S = 120


# =============================================================================
# Exceptions & Data Structures
# =============================================================================

class PipelineError(Exception):
    """Base exception for pipeline execution errors."""


class DataValidationError(PipelineError):
    """Raised when detector data or metadata fails validation."""


class ConditioningError(PipelineError):
    """Raised when PSD estimation, filtering, or whitening fails."""


class WaveformError(PipelineError):
    """Raised when waveform parameters or generation are invalid."""


class MissingDependencyError(PipelineError):
    """Raised when required scientific packages (e.g., PyCBC, GWOSC) are unavailable."""


@dataclass(frozen=True)
class AnalysisConfig:
    """Complete, serializable configuration for a GW150914 recovery run."""

    event_name: str = EVENT_NAME
    reference_gps: float = GW150914_GPS_REF
    detectors: tuple[str, ...] = DETECTORS
    sample_rate: int = DEFAULT_SAMPLE_RATE
    duration_s: float = DEFAULT_DURATION_S
    highpass_hz: float = DEFAULT_HIGHPASS_HZ
    highpass_order: int = DEFAULT_HIGHPASS_ORDER
    f_lower_hz: float = DEFAULT_FLOW_HZ
    f_upper_hz: float = DEFAULT_FHIGH_HZ
    psd_seg_len_s: float = DEFAULT_PSD_SEG_LEN_S
    psd_seg_stride_s: float = DEFAULT_PSD_SEG_STRIDE_S
    psd_max_filter_s: float = DEFAULT_PSD_MAX_FILTER_S
    psd_avg_method: str = "median"
    strain_crop_s: float = DEFAULT_STRAIN_CROP_S
    snr_crop_s: float = DEFAULT_SNR_CROP_S
    approximant: str = DEFAULT_APPROXIMANT
    mass1_solar: float = DEFAULT_MASS1_SOLAR
    mass2_solar: float = DEFAULT_MASS2_SOLAR
    mass_frame: str = DEFAULT_MASS_FRAME
    redshift: float | None = None
    spin1z: float = DEFAULT_SPIN1Z
    spin2z: float = DEFAULT_SPIN2Z
    event_search_window_s: float = 0.5
    timing_tolerance_s: float = TIMING_TOLERANCE_S
    gwosc_host: str = DEFAULT_GWOSC_HOST
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    local_h1: str | None = None
    local_l1: str | None = None
    skip_download: bool = False

    @property
    def gps_start(self) -> float:
        return self.reference_gps - self.duration_s / 2.0

    @property
    def gps_end(self) -> float:
        return self.reference_gps + self.duration_s / 2.0


@dataclass
class DetectorRecord:
    """Raw detector data and verified provenance metadata."""

    detector: str
    source_url: str
    local_path: str
    sha256: str
    file_size_bytes: int
    acquired_at_utc: str
    from_cache: bool
    file_gps_start: float
    file_duration_s: float
    file_sample_rate_hz: float
    requested_gps_start: float
    requested_gps_end: float
    slice_gps_start: float
    slice_gps_end: float
    grid_snap_offset_s: float
    utc_start: str
    raw_strain: np.ndarray
    sample_rate_hz: float
    delta_t_s: float
    dq_summary: dict[str, Any]
    validation_stats: dict[str, Any]


@dataclass
class DetectorAnalysis:
    """Conditioned strain, PSD, matched-filter SNR, and peak summary for one detector."""

    detector: str
    record: DetectorRecord
    conditioned_strain: Any  # pycbc.types.TimeSeries
    whitened_times: np.ndarray
    whitened_strain: np.ndarray
    psd_freqs: np.ndarray
    psd_values: np.ndarray
    snr_times: np.ndarray
    snr_abs: np.ndarray
    global_complex_snr_peak: complex
    event_window_complex_snr_peak: complex
    peak_gps: float
    peak_snr: float
    peak_rel_to_ref_s: float
    event_window_peak_gps: float
    event_window_peak_snr: float
    event_window_rel_to_ref_s: float
    global_peak_matches_event_window: bool
    template_duration_s: float
    template_start_time_s: float
    template_peak_offset_ms: float
    snr_crop_applied_s: float


# =============================================================================
# Logging & Environment Utilities
# =============================================================================

def setup_output_dir(output_dir: Path) -> Path:
    """Create and verify writability of the output directory."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise PipelineError(f"Output directory is not writable: {output_dir} ({exc})") from exc
    return output_dir


def configure_logging(output_dir: Path) -> logging.Logger:
    """Configure console and file logging under ``output_dir/execution.log``."""
    logger = logging.getLogger("opengwai.gw150914")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    formatter.converter = lambda *args: datetime.now(timezone.utc).timetuple()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_path = output_dir / "execution.log"
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def get_package_versions() -> dict[str, str]:
    """Collect installed versions of key scientific packages."""
    packages = ("numpy", "scipy", "h5py", "matplotlib", "gwosc", "pycbc", "lalsuite")
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def get_git_commit() -> str | None:
    """Return the current Git commit SHA if available, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or None
    except Exception:
        return None


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_pycbc() -> dict[str, Any]:
    """Import required PyCBC modules lazily with an actionable error message."""
    try:
        from pycbc.filter import highpass_fir, matched_filter
        from pycbc.psd import interpolate, inverse_spectrum_truncation, welch
        from pycbc.types import TimeSeries
        from pycbc.waveform import get_td_waveform
    except ImportError as exc:
        raise MissingDependencyError(
            "PyCBC is required to run matched filtering and is not installed in this "
            "environment. Run this script in Google Colab or Linux after installing:\n"
            "  pip install -r scripts/requirements_gw150914.txt"
        ) from exc

    return {
        "highpass_fir": highpass_fir,
        "matched_filter": matched_filter,
        "interpolate": interpolate,
        "inverse_spectrum_truncation": inverse_spectrum_truncation,
        "welch": welch,
        "TimeSeries": TimeSeries,
        "get_td_waveform": get_td_waveform,
    }


# =============================================================================
# Validation Functions (Pure NumPy — testable without PyCBC)
# =============================================================================

def _require_finite_number(name: str, value: Any, exc_cls: type[PipelineError]) -> float:
    """Validate that ``value`` is a real, finite, non-boolean number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise exc_cls(f"{name} must be a finite number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise exc_cls(f"{name} must be finite (got {value!r}).")
    return fval


def _require_positive_int(name: str, value: Any, exc_cls: type[PipelineError]) -> int:
    """Validate that ``value`` is a positive non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise exc_cls(f"{name} must be a positive integer, got {value!r}.")
    if value <= 0:
        raise exc_cls(f"{name} must be > 0, got {value}.")
    return value


def validate_config(cfg: AnalysisConfig) -> None:
    """Validate analysis configuration, frequency cutoffs, and template parameters."""
    reference_gps = _require_finite_number("reference_gps", cfg.reference_gps, DataValidationError)
    if reference_gps <= 0:
        raise DataValidationError(f"reference_gps must be > 0, got {reference_gps}.")

    if not cfg.detectors or any(d not in ("H1", "L1", "V1") for d in cfg.detectors):
        raise DataValidationError(f"Invalid detector list: {cfg.detectors}")
    if "H1" not in cfg.detectors or "L1" not in cfg.detectors:
        raise DataValidationError(
            f"GW150914 dual-detector recovery requires both 'H1' and 'L1', got {cfg.detectors}."
        )

    sample_rate = _require_positive_int("sample_rate", cfg.sample_rate, DataValidationError)
    duration_s = _require_finite_number("duration_s", cfg.duration_s, DataValidationError)
    if duration_s <= 0:
        raise DataValidationError(f"duration_s must be > 0, got {duration_s}.")

    highpass_hz = _require_finite_number("highpass_hz", cfg.highpass_hz, ConditioningError)
    highpass_order = _require_positive_int("highpass_order", cfg.highpass_order, ConditioningError)
    f_lower_hz = _require_finite_number("f_lower_hz", cfg.f_lower_hz, ConditioningError)
    f_upper_hz = _require_finite_number("f_upper_hz", cfg.f_upper_hz, ConditioningError)
    strain_crop_s = _require_finite_number("strain_crop_s", cfg.strain_crop_s, ConditioningError)
    snr_crop_s = _require_finite_number("snr_crop_s", cfg.snr_crop_s, ConditioningError)
    psd_seg_len_s = _require_finite_number("psd_seg_len_s", cfg.psd_seg_len_s, ConditioningError)
    psd_seg_stride_s = _require_finite_number("psd_seg_stride_s", cfg.psd_seg_stride_s, ConditioningError)
    psd_max_filter_s = _require_finite_number("psd_max_filter_s", cfg.psd_max_filter_s, ConditioningError)
    event_search_window_s = _require_finite_number(
        "event_search_window_s", cfg.event_search_window_s, DataValidationError
    )
    timing_tolerance_s = _require_finite_number(
        "timing_tolerance_s", cfg.timing_tolerance_s, DataValidationError
    )

    nyquist = sample_rate / 2.0
    if highpass_hz <= 0 or highpass_hz >= nyquist:
        raise ConditioningError(
            f"highpass_hz ({highpass_hz}) must lie strictly in (0, Nyquist={nyquist})."
        )
    if highpass_order % 2 != 0:
        raise ConditioningError(
            f"highpass_order ({highpass_order}) must be a positive even integer."
        )
    if f_lower_hz <= 0 or f_lower_hz >= nyquist:
        raise ConditioningError(
            f"f_lower_hz ({f_lower_hz}) must lie strictly in (0, Nyquist={nyquist})."
        )
    if highpass_hz >= f_lower_hz:
        raise ConditioningError(
            f"highpass_hz ({highpass_hz}) must be strictly below f_lower_hz "
            f"({f_lower_hz}) to avoid distorting the matched-filter band."
        )
    if f_upper_hz <= f_lower_hz or f_upper_hz >= nyquist:
        raise ConditioningError(
            f"f_upper_hz ({f_upper_hz}) must satisfy f_lower_hz ({f_lower_hz}) "
            f"< f_upper_hz < Nyquist ({nyquist})."
        )

    # Filtering boundary checks
    if strain_crop_s <= 0:
        raise ConditioningError(f"strain_crop_s must be > 0, got {strain_crop_s}.")
    if strain_crop_s < (highpass_order / sample_rate):
        raise ConditioningError(
            f"strain_crop_s ({strain_crop_s:.4f}s) must be >= highpass_order / sample_rate "
            f"({highpass_order / sample_rate:.4f}s) to remove FIR edge transients."
        )
    if 2.0 * strain_crop_s >= duration_s:
        raise ConditioningError(
            f"strain_crop_s ({strain_crop_s}s each end) leaves no usable data "
            f"for duration_s ({duration_s}s)."
        )
    usable_duration_s = duration_s - 2.0 * strain_crop_s
    if highpass_order >= int(usable_duration_s * sample_rate) // 2:
        raise ConditioningError(
            "highpass_order is too large relative to the analysis segment length."
        )
    if snr_crop_s <= 0:
        raise ConditioningError(f"snr_crop_s must be > 0, got {snr_crop_s}.")
    if 2.0 * snr_crop_s >= usable_duration_s:
        raise ConditioningError(
            f"snr_crop_s ({snr_crop_s}s each end) leaves no valid SNR samples "
            f"after strain cropping (usable={usable_duration_s:.2f}s)."
        )
    if event_search_window_s <= 0:
        raise DataValidationError(
            f"event_search_window_s must be > 0, got {event_search_window_s}."
        )
    if timing_tolerance_s < 0:
        raise DataValidationError(
            f"timing_tolerance_s must be >= 0, got {timing_tolerance_s}."
        )

    # PSD estimation checks
    if psd_seg_len_s <= 0 or psd_seg_stride_s <= 0:
        raise ConditioningError("PSD segment length and stride must be > 0.")
    if psd_seg_stride_s > psd_seg_len_s:
        raise ConditioningError("psd_seg_stride_s must not exceed psd_seg_len_s.")
    if psd_max_filter_s <= 0 or psd_max_filter_s > psd_seg_len_s:
        raise ConditioningError(
            "psd_max_filter_s must be > 0 and <= psd_seg_len_s."
        )
    if usable_duration_s < 2.0 * psd_seg_len_s:
        raise ConditioningError(
            f"Usable duration ({usable_duration_s:.2f}s) is too short for Welch PSD "
            f"estimation with psd_seg_len_s={psd_seg_len_s:.2f}s (need >= 2 segments)."
        )
    if cfg.psd_avg_method not in ("median", "mean", "median-mean"):
        raise ConditioningError(f"Unsupported PSD avg_method: {cfg.psd_avg_method}")

    # Mass-frame resolution and waveform parameter validation
    mass_info = resolve_template_masses(cfg)
    validate_waveform_params(
        approximant=cfg.approximant,
        mass1=mass_info["template_mass1_solar"],
        mass2=mass_info["template_mass2_solar"],
        spin1z=cfg.spin1z,
        spin2z=cfg.spin2z,
        f_lower=f_lower_hz,
        f_upper=f_upper_hz,
    )


def convert_source_to_detector_masses(
    mass1_source: float,
    mass2_source: float,
    redshift: float,
) -> tuple[float, float]:
    """Convert source-frame component masses to detector-frame masses.

    Uses ``m_detector = m_source * (1 + z)``.
    """
    m1_src = _require_finite_number("mass1_source", mass1_source, WaveformError)
    m2_src = _require_finite_number("mass2_source", mass2_source, WaveformError)
    z = _require_finite_number("redshift", redshift, WaveformError)
    if m1_src <= 0.0 or m2_src <= 0.0:
        raise WaveformError(f"Source masses must be > 0 (got m1={m1_src}, m2={m2_src}).")
    if m1_src < m2_src:
        raise WaveformError(
            f"Convention requires mass1_source >= mass2_source (got m1={m1_src}, m2={m2_src})."
        )
    if z < 0.0:
        raise WaveformError(f"Redshift must be >= 0 (got z={z}).")

    m1_det = float(m1_src * (1.0 + z))
    m2_det = float(m2_src * (1.0 + z))
    if not (math.isfinite(m1_det) and math.isfinite(m2_det)):
        raise WaveformError("Converted detector-frame masses are not finite.")
    return m1_det, m2_det


def resolve_template_masses(cfg: AnalysisConfig) -> dict[str, Any]:
    """Resolve mass-frame metadata and effective masses passed to PyCBC."""
    if cfg.mass_frame not in VALID_MASS_FRAMES:
        raise WaveformError(
            f"Invalid mass_frame {cfg.mass_frame!r}. Must be one of {VALID_MASS_FRAMES}."
        )
    m1_in = _require_finite_number("mass1_solar", cfg.mass1_solar, WaveformError)
    m2_in = _require_finite_number("mass2_solar", cfg.mass2_solar, WaveformError)
    if m1_in <= 0.0 or m2_in <= 0.0:
        raise WaveformError(f"Component masses must be > 0 (got m1={m1_in}, m2={m2_in}).")
    if m1_in < m2_in:
        raise WaveformError(
            f"Convention requires mass1 >= mass2 (got mass1={m1_in}, mass2={m2_in})."
        )

    if cfg.mass_frame == "source":
        if cfg.redshift is None:
            raise WaveformError("redshift must be provided when mass_frame='source'.")
        z = _require_finite_number("redshift", cfg.redshift, WaveformError)
        m1_det, m2_det = convert_source_to_detector_masses(m1_in, m2_in, z)
        return {
            "mass_frame": "source",
            "input_mass1_solar": m1_in,
            "input_mass2_solar": m2_in,
            "source_mass1_solar": m1_in,
            "source_mass2_solar": m2_in,
            "assumed_redshift": z,
            "conversion_formula": MASS_CONVERSION_FORMULA,
            "detector_mass1_solar": m1_det,
            "detector_mass2_solar": m2_det,
            "template_mass1_solar": m1_det,
            "template_mass2_solar": m2_det,
            "note": (
                "Input source-frame masses were converted to detector-frame masses using "
                "m_detector = m_source * (1 + z). The supplied source masses and redshift "
                "are illustrative assumptions, NOT authoritative posterior estimates for GW150914."
            ),
        }

    if cfg.redshift is not None:
        raise WaveformError(
            f"redshift must only be specified when mass_frame='source' "
            f"(got mass_frame={cfg.mass_frame!r})."
        )

    if cfg.mass_frame == "detector":
        return {
            "mass_frame": "detector",
            "input_mass1_solar": m1_in,
            "input_mass2_solar": m2_in,
            "source_mass1_solar": None,
            "source_mass2_solar": None,
            "assumed_redshift": None,
            "conversion_formula": None,
            "detector_mass1_solar": m1_in,
            "detector_mass2_solar": m2_in,
            "template_mass1_solar": m1_in,
            "template_mass2_solar": m2_in,
            "note": (
                "Input masses were explicitly marked as detector-frame masses and passed "
                "directly to PyCBC without redshift scaling."
            ),
        }

    return {
        "mass_frame": "unspecified",
        "input_mass1_solar": m1_in,
        "input_mass2_solar": m2_in,
        "source_mass1_solar": None,
        "source_mass2_solar": None,
        "assumed_redshift": None,
        "conversion_formula": None,
        "detector_mass1_solar": None,
        "detector_mass2_solar": None,
        "template_mass1_solar": m1_in,
        "template_mass2_solar": m2_in,
        "note": (
            "Original preserved baseline (36 + 29 M_sun default). Its original mass-frame "
            "convention was not documented and is intentionally not retroactively labeled "
            "as source-frame or detector-frame."
        ),
    }


def validate_waveform_params(
    approximant: str,
    mass1: float,
    mass2: float,
    spin1z: float,
    spin2z: float,
    f_lower: float,
    f_upper: float,
) -> None:
    """Validate compact-binary waveform template parameters."""
    if not approximant or not approximant.strip():
        raise WaveformError("Waveform approximant must be a non-empty string.")
    m1 = _require_finite_number("mass1", mass1, WaveformError)
    m2 = _require_finite_number("mass2", mass2, WaveformError)
    if m1 <= 0 or m2 <= 0:
        raise WaveformError(f"Component masses must be > 0 (got m1={m1}, m2={m2}).")
    if m1 < m2:
        raise WaveformError(
            f"Convention requires mass1 >= mass2 (got mass1={m1}, mass2={m2})."
        )
    s1 = _require_finite_number("spin1z", spin1z, WaveformError)
    s2 = _require_finite_number("spin2z", spin2z, WaveformError)
    if abs(s1) >= 1.0 or abs(s2) >= 1.0:
        raise WaveformError(
            f"Aligned dimensionless spins must satisfy |spin| < 1 (got {s1}, {s2})."
        )
    flo = _require_finite_number("f_lower", f_lower, WaveformError)
    fhi = _require_finite_number("f_upper", f_upper, WaveformError)
    if flo <= 0 or fhi <= flo:
        raise WaveformError(
            f"Invalid waveform frequency range: f_lower={flo}, f_upper={fhi}."
        )


def validate_strain_array(
    strain: np.ndarray,
    detector: str,
    sample_rate_hz: float,
    expected_sample_rate_hz: int | None = None,
    min_samples: int = 16,
) -> dict[str, Any]:
    """Validate a raw 1D detector strain array and return integrity statistics."""
    arr = np.asarray(strain)
    if arr.ndim != 1:
        raise DataValidationError(f"{detector}: expected 1D strain array, got ndim={arr.ndim}.")
    if arr.size == 0 or arr.size < min_samples:
        raise DataValidationError(
            f"{detector}: strain array is empty or too short ({arr.size} samples)."
        )
    if not np.issubdtype(arr.dtype, np.number):
        raise DataValidationError(f"{detector}: strain array dtype is non-numeric ({arr.dtype}).")

    arr_f64 = arr.astype(np.float64, copy=False)
    nan_count = int(np.isnan(arr_f64).sum())
    inf_count = int(np.isinf(arr_f64).sum())
    if nan_count > 0 or inf_count > 0:
        raise DataValidationError(
            f"{detector}: invalid values detected in strain (NaN={nan_count}, Inf={inf_count})."
        )

    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise DataValidationError(
            f"{detector}: invalid sample rate ({sample_rate_hz} Hz)."
        )
    if expected_sample_rate_hz is not None and not math.isclose(
        sample_rate_hz, float(expected_sample_rate_hz), rel_tol=1e-6, abs_tol=1e-6
    ):
        raise DataValidationError(
            f"{detector}: sample rate mismatch (got {sample_rate_hz} Hz, "
            f"expected {expected_sample_rate_hz} Hz)."
        )

    std_val = float(np.std(arr_f64))
    if std_val == 0.0:
        raise DataValidationError(
            f"{detector}: strain array is constant (zero variance)."
        )

    zero_count = int(np.count_nonzero(arr_f64 == 0.0))
    zero_fraction = zero_count / arr_f64.size
    if zero_fraction > MAX_ZERO_FRACTION:
        raise DataValidationError(
            f"{detector}: excessive exact-zero samples ({zero_fraction:.2%}), "
            "indicating possible data dropouts or corruption."
        )

    return {
        "num_samples": int(arr_f64.size),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_count": zero_count,
        "zero_fraction": float(zero_fraction),
        "mean": float(np.mean(arr_f64)),
        "std": std_val,
        "min": float(np.min(arr_f64)),
        "max": float(np.max(arr_f64)),
        "duration_s": float(arr_f64.size / sample_rate_hz),
    }


def validate_psd_array(psd_values: np.ndarray, freqs: np.ndarray, f_lower: float, f_upper: float) -> None:
    """Validate an estimated PSD within the active analysis frequency band."""
    vals = np.asarray(psd_values, dtype=np.float64)
    f_arr = np.asarray(freqs, dtype=np.float64)
    if vals.ndim != 1 or f_arr.ndim != 1 or vals.size == 0 or vals.size != f_arr.size:
        raise ConditioningError("PSD and frequency arrays must be non-empty 1D arrays of equal length.")
    if not np.all(np.isfinite(f_arr)):
        raise ConditioningError("PSD frequency array contains NaN or Inf values.")
    if np.any(f_arr < 0.0):
        raise ConditioningError("PSD frequency array contains negative frequency values.")
    if f_arr.size > 1 and np.any(np.diff(f_arr) <= 0.0):
        raise ConditioningError("PSD frequency array must be strictly increasing.")
    if not np.all(np.isfinite(vals)):
        raise ConditioningError("Estimated PSD contains NaN or Inf values.")

    band = (f_arr >= f_lower) & (f_arr <= f_upper)
    if not np.any(band):
        raise ConditioningError(
            f"PSD contains no frequency bins inside [{f_lower}, {f_upper}] Hz."
        )
    if np.any(vals[band] <= 0.0):
        raise ConditioningError(
            f"Estimated PSD has non-positive values inside [{f_lower}, {f_upper}] Hz."
        )


def evaluate_detector_timing(
    h1_peak_gps: float,
    l1_peak_gps: float,
    reference_gps: float,
    tolerance_s: float = TIMING_TOLERANCE_S,
) -> dict[str, Any]:
    """Evaluate inter-detector timing consistency against light-travel bounds."""
    if not all(math.isfinite(v) for v in (h1_peak_gps, l1_peak_gps, reference_gps, tolerance_s)):
        raise DataValidationError(
            "Timing evaluation inputs must all be finite floats "
            f"(got h1={h1_peak_gps}, l1={l1_peak_gps}, ref={reference_gps}, tol={tolerance_s})."
        )
    if tolerance_s < 0:
        raise DataValidationError(f"Timing tolerance must be non-negative, got {tolerance_s}.")

    dt_h1_minus_l1_s = float(h1_peak_gps - l1_peak_gps)
    abs_dt_s = abs(dt_h1_minus_l1_s)
    within_light_travel = abs_dt_s <= MAX_H1_L1_LIGHT_TRAVEL_S
    within_tolerance = abs_dt_s <= (MAX_H1_L1_LIGHT_TRAVEL_S + tolerance_s)

    return {
        "h1_peak_gps": float(h1_peak_gps),
        "l1_peak_gps": float(l1_peak_gps),
        "h1_minus_reference_s": float(h1_peak_gps - reference_gps),
        "l1_minus_reference_s": float(l1_peak_gps - reference_gps),
        "dt_h1_minus_l1_s": dt_h1_minus_l1_s,
        "dt_h1_minus_l1_ms": float(dt_h1_minus_l1_s * 1000.0),
        "abs_dt_ms": float(abs_dt_s * 1000.0),
        "max_light_travel_ms": float(MAX_H1_L1_LIGHT_TRAVEL_S * 1000.0),
        "tolerance_ms": float(tolerance_s * 1000.0),
        "within_physical_light_travel": bool(within_light_travel),
        "compatible_with_tolerance": bool(within_tolerance),
        "published_ref_dt_h1_minus_l1_ms": float(PUBLISHED_DT_H1_MINUS_L1_S * 1000.0),
    }


# =============================================================================
# Public GWOSC Data Acquisition & HDF5 Reader
# =============================================================================

_GWOSC_FILENAME_RE = re.compile(r"[-_](\d+)[-_](\d+)\.(?:hdf5|h5)$", re.IGNORECASE)
_GWOSC_REVISION_RE = re.compile(r"[_-]([RV])(\d+)[_-]", re.IGNORECASE)


def _parse_gwosc_span(url: str) -> tuple[float, float] | None:
    """Extract ``(gps_start, duration_s)`` from a GWOSC HDF5 filename."""
    name = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]
    match = _GWOSC_FILENAME_RE.search(name)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def select_covering_gwosc_url(
    urls: list[str],
    gps_start: float,
    gps_end: float,
    detector: str,
) -> str:
    """Select the best GWOSC HDF5 URL that strictly covers ``[gps_start, gps_end]``.

    ``gwosc.locate.get_urls`` returns all *overlapping* files (e.g., both 32 s
    and 4096 s releases for GW150914). Filtering to strictly covering spans
    avoids selecting a 32 s file for a 128 s analysis window.
    """
    covering: list[tuple[tuple[int, int, int, float, str], str]] = []
    for url in urls:
        span = _parse_gwosc_span(url)
        if span is None:
            continue
        file_start, file_dur = span
        file_end = file_start + file_dur
        if file_start <= gps_start and file_end >= gps_end:
            name = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]
            # Prefer GWOSC over legacy LOSC, higher release/version numbers, shortest covering duration.
            is_legacy_losc = 1 if "LOSC" in name.upper() else 0
            rev_match = _GWOSC_REVISION_RE.search(name)
            if rev_match:
                rev_kind = 0 if rev_match.group(1).upper() == "R" else 1
                rev_num = -int(rev_match.group(2))
            else:
                rev_kind = 2
                rev_num = 0
            sort_key = (is_legacy_losc, rev_kind, rev_num, file_dur, url)
            covering.append((sort_key, url))

    if not covering:
        raise DataValidationError(
            f"No single GWOSC HDF5 file for {detector} fully covers "
            f"[{gps_start:.3f}, {gps_end:.3f}] (found {len(urls)} overlapping candidate URL(s))."
        )

    covering.sort(key=lambda item: item[0])
    return covering[0][1]


def _decode_hdf5_scalar(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="ignore").strip()
    return str(value).strip()


def resolve_gwosc_hdf5_url(
    detector: str,
    gps_start: float,
    gps_end: float,
    sample_rate: int,
    host: str,
) -> str:
    """Query the official GWOSC API via ``gwosc.locate.get_urls`` for a covering HDF5 file."""
    try:
        from gwosc.locate import get_urls
    except ImportError as exc:
        raise MissingDependencyError(
            "The 'gwosc' package is required to query official GWOSC data URLs. "
            "Install with: pip install -r scripts/requirements_gw150914.txt"
        ) from exc

    q_start = int(math.floor(gps_start))
    q_end = int(math.ceil(gps_end))
    try:
        urls = get_urls(
            detector=detector,
            start=q_start,
            end=q_end,
            sample_rate=sample_rate,
            format="hdf5",
            host=host,
        )
    except Exception as exc:
        raise DataValidationError(
            f"GWOSC URL lookup failed for {detector} [{q_start}, {q_end}]: {exc}"
        ) from exc

    if not urls:
        raise DataValidationError(
            f"No GWOSC HDF5 files found for {detector} covering [{q_start}, {q_end}] "
            f"at {sample_rate} Hz."
        )

    return select_covering_gwosc_url(
        urls=list(urls),
        gps_start=gps_start,
        gps_end=gps_end,
        detector=detector,
    )


def download_file(url: str, dest: Path, logger: logging.Logger) -> tuple[Path, bool]:
    """Download a GWOSC HDF5 file to ``dest`` unless already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Using cached GWOSC file: %s (%d bytes)", dest, dest.stat().st_size)
        return dest, True

    logger.info("Downloading GWOSC data: %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "OpenGWAI-V2/1.0"})
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if tmp_path.stat().st_size == 0:
            raise DataValidationError(f"Downloaded file is empty: {url}")
        tmp_path.replace(dest)
    except urllib.error.URLError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise DataValidationError(f"Failed to download {url}: {exc}") from exc
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    logger.info("Saved %s (%d bytes)", dest, dest.stat().st_size)
    return dest, False


def read_and_validate_gwosc_hdf5(
    path: Path,
    expected_detector: str,
    req_gps_start: float,
    req_gps_end: float,
    expected_sample_rate: int,
    source_url: str,
    from_cache: bool,
) -> DetectorRecord:
    """Read a GWOSC HDF5 file, verify detector/GPS/rate/DQ metadata, and slice the segment."""
    if not path.exists() or not path.is_file():
        raise DataValidationError(f"HDF5 file not found: {path}")

    try:
        with h5py.File(path, "r") as fh:
            if "strain" not in fh or "Strain" not in fh["strain"]:
                raise DataValidationError(f"{path}: missing 'strain/Strain' dataset.")
            if "meta" not in fh:
                raise DataValidationError(f"{path}: missing 'meta' group.")

            meta = fh["meta"]
            for required_key in ("Detector", "GPSstart", "Duration"):
                if required_key not in meta:
                    raise DataValidationError(f"{path}: missing 'meta/{required_key}'.")

            detector_meta = _decode_hdf5_scalar(meta["Detector"][()])
            if detector_meta != expected_detector:
                raise DataValidationError(
                    f"{path}: detector mismatch (file='{detector_meta}', expected='{expected_detector}')."
                )

            try:
                file_gps_start = float(meta["GPSstart"][()])
                file_duration_s = float(meta["Duration"][()])
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"{path}: non-numeric GPS metadata ({exc}).") from exc

            if not (math.isfinite(file_gps_start) and math.isfinite(file_duration_s) and file_duration_s > 0):
                raise DataValidationError(
                    f"{path}: invalid GPS metadata (GPSstart={file_gps_start}, Duration={file_duration_s})."
                )

            utc_start = _decode_hdf5_scalar(meta["UTCstart"][()]) if "UTCstart" in meta else "Unknown"

            strain_ds = fh["strain"]["Strain"]
            if "Xspacing" not in strain_ds.attrs:
                raise DataValidationError(f"{path}: missing 'Xspacing' attribute on strain/Strain.")
            delta_t_s = float(strain_ds.attrs["Xspacing"])
            if not math.isfinite(delta_t_s) or delta_t_s <= 0:
                raise DataValidationError(f"{path}: invalid Xspacing={delta_t_s}.")

            file_sample_rate_hz = 1.0 / delta_t_s
            if not math.isclose(file_sample_rate_hz, float(expected_sample_rate), rel_tol=1e-6, abs_tol=1e-6):
                raise DataValidationError(
                    f"{path}: sample rate mismatch (got {file_sample_rate_hz} Hz, "
                    f"expected {expected_sample_rate} Hz)."
                )

            n_total = int(strain_ds.shape[0])
            computed_duration_s = n_total * delta_t_s
            if not math.isclose(file_duration_s, computed_duration_s, rel_tol=0.0, abs_tol=max(delta_t_s, 1e-3)):
                raise DataValidationError(
                    f"{path}: meta/Duration ({file_duration_s:.6f}s) disagrees with "
                    f"strain length * Xspacing ({computed_duration_s:.6f}s)."
                )
            file_gps_end = file_gps_start + computed_duration_s
            if req_gps_start < file_gps_start or req_gps_end > file_gps_end:
                raise DataValidationError(
                    f"{expected_detector}: requested segment [{req_gps_start:.3f}, {req_gps_end:.3f}] "
                    f"exceeds file coverage [{file_gps_start:.3f}, {file_gps_end:.3f}]."
                )

            start_idx = int(round((req_gps_start - file_gps_start) / delta_t_s))
            expected_n = int(round((req_gps_end - req_gps_start) / delta_t_s))
            end_idx = start_idx + expected_n
            if start_idx < 0 or end_idx > n_total or expected_n <= 0:
                raise DataValidationError(
                    f"{expected_detector}: invalid slice indices [{start_idx}, {end_idx}] "
                    f"for dataset length {n_total}."
                )

            raw_strain = np.asarray(strain_ds[start_idx:end_idx], dtype=np.float64)
            if raw_strain.size != expected_n:
                raise DataValidationError(
                    f"{expected_detector}: sliced sample count {raw_strain.size} != expected {expected_n}."
                )
            slice_gps_start = file_gps_start + start_idx * delta_t_s
            slice_gps_end = slice_gps_start + raw_strain.size * delta_t_s
            grid_snap_offset_s = float(slice_gps_start - req_gps_start)

            # Check GWOSC data-quality bitmask if available (1 Hz mask, bit 0 == DATA valid).
            dq_summary: dict[str, Any] = {"present": False}
            if "quality" in fh and "simple" in fh["quality"] and "DQmask" in fh["quality"]["simple"]:
                dq_ds = fh["quality"]["simple"]["DQmask"]
                dq_arr = np.asarray(dq_ds[:], dtype=np.int64)
                expected_dq_len = int(round(file_duration_s))
                if dq_arr.size != expected_dq_len:
                    raise DataValidationError(
                        f"{expected_detector}: DQmask length ({dq_arr.size}) does not match "
                        f"expected 1 Hz duration ({expected_dq_len})."
                    )
                dq_start_idx = max(0, int(math.floor(slice_gps_start - file_gps_start)))
                dq_end_idx = min(dq_arr.size, int(math.ceil(slice_gps_end - file_gps_start)))
                dq_slice = dq_arr[dq_start_idx:dq_end_idx]
                if dq_slice.size == 0:
                    raise DataValidationError(
                        f"{expected_detector}: DQmask slice is empty for requested analysis window."
                    )
                bad_seconds = int(np.count_nonzero((dq_slice & 1) == 0))
                dq_summary = {
                    "present": True,
                    "checked_seconds": int(dq_slice.size),
                    "bad_data_flag_seconds": bad_seconds,
                    "all_data_bit_set": bad_seconds == 0,
                }
                if bad_seconds > 0:
                    raise DataValidationError(
                        f"{expected_detector}: DQmask indicates {bad_seconds} second(s) "
                        "without valid DATA bit set in the analysis window."
                    )
    except OSError as exc:
        raise DataValidationError(f"Failed to read HDF5 file {path}: {exc}") from exc

    validation_stats = validate_strain_array(
        strain=raw_strain,
        detector=expected_detector,
        sample_rate_hz=file_sample_rate_hz,
        expected_sample_rate_hz=expected_sample_rate,
    )

    return DetectorRecord(
        detector=expected_detector,
        source_url=source_url,
        local_path=str(path),
        sha256=compute_sha256(path),
        file_size_bytes=int(path.stat().st_size),
        acquired_at_utc=datetime.now(timezone.utc).isoformat(),
        from_cache=from_cache,
        file_gps_start=file_gps_start,
        file_duration_s=file_duration_s,
        file_sample_rate_hz=file_sample_rate_hz,
        requested_gps_start=req_gps_start,
        requested_gps_end=req_gps_end,
        slice_gps_start=slice_gps_start,
        slice_gps_end=slice_gps_end,
        grid_snap_offset_s=grid_snap_offset_s,
        utc_start=utc_start,
        raw_strain=raw_strain,
        sample_rate_hz=file_sample_rate_hz,
        delta_t_s=delta_t_s,
        dq_summary=dq_summary,
        validation_stats=validation_stats,
    )


def acquire_detector_data(
    detector: str,
    cfg: AnalysisConfig,
    logger: logging.Logger,
) -> DetectorRecord:
    """Acquire and validate HDF5 strain data for a single detector."""
    local_override = cfg.local_h1 if detector == "H1" else cfg.local_l1
    if local_override:
        local_path = Path(local_override)
        logger.info("Loading local HDF5 override for %s: %s", detector, local_path)
        return read_and_validate_gwosc_hdf5(
            path=local_path,
            expected_detector=detector,
            req_gps_start=cfg.gps_start,
            req_gps_end=cfg.gps_end,
            expected_sample_rate=cfg.sample_rate,
            source_url=f"local://{local_path.resolve()}",
            from_cache=True,
        )

    if cfg.skip_download:
        raise DataValidationError(
            f"--skip-download set but no local file provided for {detector}."
        )

    url = resolve_gwosc_hdf5_url(
        detector=detector,
        gps_start=cfg.gps_start,
        gps_end=cfg.gps_end,
        sample_rate=cfg.sample_rate,
        host=cfg.gwosc_host,
    )
    filename = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]
    dest = Path(cfg.cache_dir) / filename
    local_path, from_cache = download_file(url, dest, logger)

    return read_and_validate_gwosc_hdf5(
        path=local_path,
        expected_detector=detector,
        req_gps_start=cfg.gps_start,
        req_gps_end=cfg.gps_end,
        expected_sample_rate=cfg.sample_rate,
        source_url=url,
        from_cache=from_cache,
    )


# =============================================================================
# Conditioning, Template Generation, and Matched Filtering (PyCBC)
# =============================================================================

def build_bandpass_taper(
    freqs: np.ndarray,
    f_lower_hz: float,
    f_upper_hz: float,
    taper_hz: float = 2.0,
) -> np.ndarray:
    """Build a smooth cosine-tapered bandpass window in frequency domain.

    Avoids Gibbs ringing from sharp brick-wall cutoffs while strictly zeroing
    DC (``k = 0``), Nyquist, and frequencies outside ``[f_lower_hz, f_upper_hz]``.
    """
    f_arr = np.asarray(freqs, dtype=np.float64)
    win = np.zeros_like(f_arr, dtype=np.float64)
    in_band = (f_arr >= f_lower_hz) & (f_arr <= f_upper_hz)
    if not np.any(in_band):
        return win

    win[in_band] = 1.0
    bw = f_upper_hz - f_lower_hz
    width = min(max(0.0, taper_hz), bw * 0.25)
    if width > 0.0:
        low_edge = (f_arr >= f_lower_hz) & (f_arr < f_lower_hz + width)
        win[low_edge] = 0.5 * (1.0 - np.cos(np.pi * (f_arr[low_edge] - f_lower_hz) / width))
        high_edge = (f_arr > f_upper_hz - width) & (f_arr <= f_upper_hz)
        win[high_edge] = 0.5 * (1.0 + np.cos(np.pi * (f_arr[high_edge] - (f_upper_hz - width)) / width))

    # Explicitly zero DC and Nyquist bins for real-valued inverse FFT.
    win[f_arr <= 0.0] = 0.0
    if win.size > 1:
        win[-1] = 0.0
    return win


def compute_whitened_array_numpy(
    strain_f: np.ndarray,
    freqs: np.ndarray,
    psd_vals: np.ndarray,
    delta_t: float,
    n_samples: int,
    f_lower_hz: float,
    f_upper_hz: float,
    taper_hz: float = 2.0,
) -> np.ndarray:
    """Whiten continuous-FT frequency-domain strain with exact Parseval σ normalization.

    Expects PyCBC's continuous FT convention (``rfft(x) * delta_t``) and a
    one-sided PSD ``S_n(f)``. Normalizes by ``sqrt(sum(taper[1:-1]^2) * df)``
    so stationary Gaussian noise in the passband has unit variance (σ ≈ 1)
    regardless of the chosen ``[f_lower_hz, f_upper_hz]`` band.
    """
    dt = _require_finite_number("delta_t", delta_t, ConditioningError)
    if dt <= 0.0:
        raise ConditioningError(f"delta_t must be > 0, got {dt}.")

    n = _require_positive_int("n_samples", n_samples, ConditioningError)
    if n < 2:
        raise ConditioningError(f"n_samples must be >= 2 for real FFT whitening, got {n}.")

    f_lo = _require_finite_number("f_lower_hz", f_lower_hz, ConditioningError)
    f_hi = _require_finite_number("f_upper_hz", f_upper_hz, ConditioningError)
    taper_w = _require_finite_number("taper_hz", taper_hz, ConditioningError)
    nyquist = 1.0 / (2.0 * dt)
    if f_lo <= 0.0 or f_hi <= f_lo or f_hi >= nyquist:
        raise ConditioningError(
            f"Whitening frequency bounds must satisfy 0 < f_lower_hz ({f_lo}) "
            f"< f_upper_hz ({f_hi}) < Nyquist ({nyquist})."
        )
    if taper_w < 0.0:
        raise ConditioningError(f"taper_hz must be >= 0, got {taper_w}.")

    sf = np.asarray(strain_f)
    f_arr = np.asarray(freqs, dtype=np.float64)
    p_arr = np.asarray(psd_vals, dtype=np.float64)
    if sf.ndim != 1 or f_arr.ndim != 1 or p_arr.ndim != 1:
        raise ConditioningError(
            f"strain_f, freqs, and psd_vals must all be 1D arrays "
            f"(got ndim={sf.ndim}, {f_arr.ndim}, {p_arr.ndim})."
        )

    expected_bins = n // 2 + 1
    if sf.size != expected_bins or f_arr.size != expected_bins or p_arr.size != expected_bins:
        raise ConditioningError(
            f"Real FFT bin count mismatch: expected {expected_bins} bins for "
            f"n_samples={n} (got strain_f={sf.size}, freqs={f_arr.size}, psd_vals={p_arr.size})."
        )
    if not np.all(np.isfinite(sf)):
        raise ConditioningError("strain_f contains NaN or Inf values.")

    validate_psd_array(p_arr, f_arr, f_lo, f_hi)
    taper = build_bandpass_taper(f_arr, f_lo, f_hi, taper_hz=taper_w)
    valid = (taper > 0.0) & (p_arr > 0.0)

    white_f = np.zeros(expected_bins, dtype=np.complex128)
    white_f[valid] = sf[valid] * taper[valid] / np.sqrt(p_arr[valid])

    df = 1.0 / (n * dt)
    eff_bw_hz = float(np.sum(taper[1:-1] ** 2) * df) if taper.size > 2 else 0.0
    if not math.isfinite(eff_bw_hz) or eff_bw_hz <= 0.0:
        raise ConditioningError("Effective whitening bandwidth is zero or invalid.")

    white_arr = np.fft.irfft(white_f, n=n) / (dt * math.sqrt(eff_bw_hz))
    if not np.all(np.isfinite(white_arr)):
        raise ConditioningError("Whitened strain contains NaN or Inf values.")
    return white_arr


def whiten_with_psd(
    conditioned_strain: Any,
    psd: Any,
    f_lower_hz: float,
    f_upper_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Whiten a PyCBC TimeSeries using the exact matched-filter PSD and tapered bandpass."""
    strain_f = conditioned_strain.to_frequencyseries()
    freqs = np.asarray(strain_f.sample_frequencies, dtype=np.float64)
    psd_vals = np.asarray(psd, dtype=np.float64)
    delta_t = float(conditioned_strain.delta_t)
    n_samples = len(conditioned_strain)

    white_arr = compute_whitened_array_numpy(
        strain_f=np.asarray(strain_f),
        freqs=freqs,
        psd_vals=psd_vals,
        delta_t=delta_t,
        n_samples=n_samples,
        f_lower_hz=f_lower_hz,
        f_upper_hz=f_upper_hz,
    )
    times = np.asarray(conditioned_strain.sample_times, dtype=np.float64)
    return times, white_arr


def generate_template(
    cfg: AnalysisConfig,
    target_length: int,
    delta_t: float,
    pycbc_api: dict[str, Any],
) -> tuple[Any, float, float, float]:
    """Generate and time-align a compact-binary waveform template using PyCBC."""
    get_td_waveform = pycbc_api["get_td_waveform"]
    mass_info = resolve_template_masses(cfg)
    tmpl_m1 = mass_info["template_mass1_solar"]
    tmpl_m2 = mass_info["template_mass2_solar"]
    try:
        hp, _hc = get_td_waveform(
            approximant=cfg.approximant,
            mass1=tmpl_m1,
            mass2=tmpl_m2,
            spin1z=cfg.spin1z,
            spin2z=cfg.spin2z,
            delta_t=delta_t,
            f_lower=cfg.f_lower_hz,
        )
    except Exception as exc:
        raise WaveformError(
            f"Failed to generate waveform '{cfg.approximant}' "
            f"(m1={tmpl_m1}, m2={tmpl_m2}, frame={mass_info['mass_frame']}, "
            f"f_lower={cfg.f_lower_hz}): {exc}"
        ) from exc

    template_duration_s = float(hp.duration)
    template_start_time_s = float(hp.start_time)
    if len(hp) == 0:
        raise WaveformError("Generated waveform template is empty.")
    if len(hp) > target_length:
        raise WaveformError(
            f"Template length ({len(hp)} samples, {template_duration_s:.2f}s) exceeds "
            f"conditioned strain length ({target_length} samples). Increase --duration."
        )
    if not np.all(np.isfinite(np.asarray(hp))):
        raise WaveformError("Generated waveform template contains NaN or Inf values.")

    hp.resize(target_length)
    # Shift coalescence (t = 0 in waveform frame) to index 0 so matched_filter
    # assigns the correlation peak to the true merger GPS time.
    aligned = hp.cyclic_time_shift(hp.start_time)

    # Diagnostic check: verify circular distance of peak amplitude from index 0.
    aligned_abs = np.abs(np.asarray(aligned, dtype=np.float64))
    peak_idx = int(np.argmax(aligned_abs))
    circ_samples = peak_idx if peak_idx <= target_length // 2 else peak_idx - target_length
    peak_offset_ms = float(circ_samples * delta_t * 1000.0)
    return aligned, template_duration_s, template_start_time_s, peak_offset_ms


def analyze_detector(
    record: DetectorRecord,
    cfg: AnalysisConfig,
    pycbc_api: dict[str, Any],
    logger: logging.Logger,
) -> DetectorAnalysis:
    """Condition strain, estimate Welch PSD, generate template, and run matched filtering."""
    detector = record.detector
    TimeSeries = pycbc_api["TimeSeries"]
    highpass_fir = pycbc_api["highpass_fir"]
    welch = pycbc_api["welch"]
    interpolate = pycbc_api["interpolate"]
    inverse_spectrum_truncation = pycbc_api["inverse_spectrum_truncation"]
    matched_filter = pycbc_api["matched_filter"]

    logger.info("[%s] Conditioning strain (highpass FIR %.1f Hz, order=%d)", detector, cfg.highpass_hz, cfg.highpass_order)
    # Keep raw_strain untouched; create a separate PyCBC TimeSeries copy.
    raw_ts = TimeSeries(
        record.raw_strain.copy(),
        delta_t=record.delta_t_s,
        epoch=record.slice_gps_start,
    )

    try:
        hp_ts = highpass_fir(raw_ts, frequency=cfg.highpass_hz, order=cfg.highpass_order)
        conditioned = hp_ts.crop(cfg.strain_crop_s, cfg.strain_crop_s)
    except Exception as exc:
        raise ConditioningError(f"[{detector}] Highpass filtering/cropping failed: {exc}") from exc

    if len(conditioned) == 0:
        raise ConditioningError(f"[{detector}] Conditioned strain is empty after cropping.")

    # Welch PSD estimation with median averaging to suppress GW150914 self-bias.
    seg_len = int(round(cfg.psd_seg_len_s * record.sample_rate_hz))
    seg_stride = int(round(cfg.psd_seg_stride_s * record.sample_rate_hz))
    max_filter_len = int(round(cfg.psd_max_filter_s * record.sample_rate_hz))

    if len(conditioned) < 2 * seg_len:
        raise ConditioningError(
            f"[{detector}] Conditioned strain ({len(conditioned)} samples) is too short "
            f"for Welch PSD estimation (seg_len={seg_len})."
        )

    logger.info(
        "[%s] Estimating Welch PSD (seg_len=%.1fs, stride=%.1fs, avg=%s)",
        detector,
        cfg.psd_seg_len_s,
        cfg.psd_seg_stride_s,
        cfg.psd_avg_method,
    )
    try:
        psd = welch(
            conditioned,
            seg_len=seg_len,
            seg_stride=seg_stride,
            avg_method=cfg.psd_avg_method,
        )
        psd = interpolate(psd, conditioned.delta_f)
        psd = inverse_spectrum_truncation(
            psd,
            max_filter_len=max_filter_len,
            low_frequency_cutoff=cfg.f_lower_hz,
            trunc_method="hann",
        )
    except Exception as exc:
        raise ConditioningError(f"[{detector}] PSD estimation failed: {exc}") from exc

    psd_freqs = np.asarray(psd.sample_frequencies, dtype=np.float64)
    psd_values = np.asarray(psd, dtype=np.float64)
    validate_psd_array(psd_values, psd_freqs, cfg.f_lower_hz, cfg.f_upper_hz)

    # Whitened strain strictly for visualization; matched_filter receives unwhitened
    # conditioned strain + PSD to avoid double-whitening.
    whitened_times, whitened_strain = whiten_with_psd(
        conditioned_strain=conditioned,
        psd=psd,
        f_lower_hz=cfg.f_lower_hz,
        f_upper_hz=cfg.f_upper_hz,
    )

    mass_info = resolve_template_masses(cfg)
    if mass_info["mass_frame"] == "source":
        logger.info(
            "[%s] Generating template: %s (source m1=%.2f, m2=%.2f M_sun, z=%.4f -> "
            "detector m1=%.2f, m2=%.2f M_sun, chi1z=%.2f, chi2z=%.2f)",
            detector,
            cfg.approximant,
            mass_info["source_mass1_solar"],
            mass_info["source_mass2_solar"],
            mass_info["assumed_redshift"],
            mass_info["detector_mass1_solar"],
            mass_info["detector_mass2_solar"],
            cfg.spin1z,
            cfg.spin2z,
        )
    else:
        logger.info(
            "[%s] Generating template: %s (frame=%s, m1=%.2f, m2=%.2f M_sun, chi1z=%.2f, chi2z=%.2f)",
            detector,
            cfg.approximant,
            mass_info["mass_frame"],
            mass_info["template_mass1_solar"],
            mass_info["template_mass2_solar"],
            cfg.spin1z,
            cfg.spin2z,
        )
    template, tmpl_duration_s, tmpl_start_time_s, tmpl_peak_offset_ms = generate_template(
        cfg=cfg,
        target_length=len(conditioned),
        delta_t=float(conditioned.delta_t),
        pycbc_api=pycbc_api,
    )
    if abs(tmpl_peak_offset_ms) > 25.0:
        logger.warning(
            "[%s] Template amplitude peak is %.2f ms from sample 0 after cyclic_time_shift; "
            "verify coalescence-time convention for approximant '%s'.",
            detector,
            tmpl_peak_offset_ms,
            cfg.approximant,
        )

    logger.info(
        "[%s] Running PyCBC matched_filter (band %.1f–%.1f Hz)",
        detector,
        cfg.f_lower_hz,
        cfg.f_upper_hz,
    )
    try:
        snr_ts = matched_filter(
            template,
            conditioned,
            psd=psd,
            low_frequency_cutoff=cfg.f_lower_hz,
            high_frequency_cutoff=cfg.f_upper_hz,
        )
    except Exception as exc:
        raise ConditioningError(f"[{detector}] Matched filtering failed: {exc}") from exc

    # Remove FFT wrap-around and inverse-PSD filter edge transients.
    snr_crop_s = max(cfg.snr_crop_s, abs(tmpl_start_time_s) + 0.5)
    try:
        snr_cropped = snr_ts.crop(snr_crop_s, snr_crop_s)
    except Exception as exc:
        raise ConditioningError(f"[{detector}] SNR boundary cropping failed: {exc}") from exc

    if len(snr_cropped) == 0:
        raise ConditioningError(f"[{detector}] SNR time series is empty after edge cropping.")

    snr_times = np.asarray(snr_cropped.sample_times, dtype=np.float64)
    snr_complex = np.asarray(snr_cropped, dtype=np.complex128)
    snr_abs = np.abs(snr_complex)
    if not np.all(np.isfinite(snr_abs)):
        raise ConditioningError(f"[{detector}] SNR time series contains NaN or Inf values.")

    global_idx = int(np.argmax(snr_abs))
    peak_gps = float(snr_times[global_idx])
    peak_snr = float(snr_abs[global_idx])
    global_peak_complex = complex(snr_complex[global_idx])

    ev_mask = np.abs(snr_times - cfg.reference_gps) <= cfg.event_search_window_s
    if not np.any(ev_mask):
        raise ConditioningError(
            f"[{detector}] Event search window ±{cfg.event_search_window_s}s around "
            f"GPS {cfg.reference_gps} lies outside the cropped SNR time series."
        )
    ev_indices = np.flatnonzero(ev_mask)
    ev_idx = int(ev_indices[np.argmax(snr_abs[ev_indices])])
    ev_peak_gps = float(snr_times[ev_idx])
    ev_peak_snr = float(snr_abs[ev_idx])
    ev_peak_complex = complex(snr_complex[ev_idx])

    logger.info(
        "[%s] Global peak |SNR|=%.2f at GPS %.6f (Δt_ref=%+.4fs) | "
        "Event-window peak |SNR|=%.2f at GPS %.6f (Δt_ref=%+.4fs)",
        detector,
        peak_snr,
        peak_gps,
        peak_gps - cfg.reference_gps,
        ev_peak_snr,
        ev_peak_gps,
        ev_peak_gps - cfg.reference_gps,
    )

    return DetectorAnalysis(
        detector=detector,
        record=record,
        conditioned_strain=conditioned,
        whitened_times=whitened_times,
        whitened_strain=whitened_strain,
        psd_freqs=psd_freqs,
        psd_values=psd_values,
        snr_times=snr_times,
        snr_abs=snr_abs,
        global_complex_snr_peak=global_peak_complex,
        event_window_complex_snr_peak=ev_peak_complex,
        peak_gps=peak_gps,
        peak_snr=peak_snr,
        peak_rel_to_ref_s=peak_gps - cfg.reference_gps,
        event_window_peak_gps=ev_peak_gps,
        event_window_peak_snr=ev_peak_snr,
        event_window_rel_to_ref_s=ev_peak_gps - cfg.reference_gps,
        global_peak_matches_event_window=(global_idx == ev_idx),
        template_duration_s=tmpl_duration_s,
        template_start_time_s=tmpl_start_time_s,
        template_peak_offset_ms=tmpl_peak_offset_ms,
        snr_crop_applied_s=snr_crop_s,
    )


# =============================================================================
# Publication-Quality Plotting
# =============================================================================

DETECTOR_COLORS = {"H1": "#1f77b4", "L1": "#d62728"}


def _style_axis(ax: Any) -> None:
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_figures(
    analyses: dict[str, DetectorAnalysis],
    timing: dict[str, Any],
    cfg: AnalysisConfig,
    output_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate the six publication-quality recovery figures."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingDependencyError(
            "Matplotlib is required to generate figures. Install with:\n"
            "  pip install -r scripts/requirements_gw150914.txt"
        ) from exc

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 200,
        }
    )

    ref = cfg.reference_gps
    created: list[str] = []

    def _save(fig: Any, filename: str) -> None:
        out_path = output_dir / filename
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        created.append(filename)
        logger.info("Saved figure: %s", out_path)

    # 1. Original raw H1 and L1 strain
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    for ax, det in zip(axes, ("H1", "L1")):
        rec = analyses[det].record
        t_rel = rec.slice_gps_start + np.arange(rec.raw_strain.size) * rec.delta_t_s - ref
        ax.plot(t_rel, rec.raw_strain, lw=0.45, color=DETECTOR_COLORS[det], label=f"{det} raw strain")
        ax.axvline(0.0, color="#333333", ls="--", lw=0.9, label="GW150914 ref GPS")
        ax.set_ylabel("Strain (dimensionless)")
        ax.set_title(f"{det} Original Unconditioned Strain (fs={rec.sample_rate_hz:.0f} Hz)")
        ax.legend(loc="upper right")
        _style_axis(ax)
    axes[-1].set_xlabel(f"Time relative to GPS {ref:.1f} (s)")
    fig.suptitle(f"{EVENT_NAME} — Original Public GWOSC Strain (H1 & L1)", y=1.01, fontweight="bold")
    fig.tight_layout()
    _save(fig, "01_original_strain.png")

    # 2. Conditioned and whitened strain (full + zoom)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
    for row, det in enumerate(("H1", "L1")):
        res = analyses[det]
        t_rel = res.whitened_times - ref
        edge = max(cfg.psd_max_filter_s, cfg.snr_crop_s)
        full_mask = (t_rel >= t_rel[0] + edge) & (t_rel <= t_rel[-1] - edge)
        zoom_mask = (t_rel >= -0.25) & (t_rel <= 0.15)

        ax_full = axes[row, 0]
        ax_full.plot(t_rel[full_mask], res.whitened_strain[full_mask], lw=0.4, color=DETECTOR_COLORS[det])
        ax_full.axvline(0.0, color="#333333", ls="--", lw=0.8)
        ax_full.set_title(f"{det} Whitened Strain — Full Segment ({cfg.f_lower_hz:.0f}–{cfg.f_upper_hz:.0f} Hz)")
        ax_full.set_ylabel("Whitened strain (σ)")
        _style_axis(ax_full)

        ax_zoom = axes[row, 1]
        ax_zoom.plot(t_rel[zoom_mask], res.whitened_strain[zoom_mask], lw=1.0, color=DETECTOR_COLORS[det])
        ax_zoom.axvline(0.0, color="#333333", ls="--", lw=0.9, label="Ref GPS")
        ax_zoom.axvline(res.event_window_rel_to_ref_s, color="#2ca02c", ls=":", lw=1.1, label="Matched-filter peak")
        ax_zoom.set_title(f"{det} Whitened Strain — Around Event")
        ax_zoom.legend(loc="upper left")
        _style_axis(ax_zoom)

    axes[1, 0].set_xlabel(f"Time relative to GPS {ref:.1f} (s)")
    axes[1, 1].set_xlabel(f"Time relative to GPS {ref:.1f} (s)")
    fig.suptitle(f"{EVENT_NAME} — Conditioned & Whitened Strain (PSD-Normalized)", y=1.01, fontweight="bold")
    fig.tight_layout()
    _save(fig, "02_conditioned_whitened_strain.png")

    # 3 & 4. Individual H1 and L1 matched-filter SNR time series
    for det, fname in (("H1", "03_h1_snr_timeseries.png"), ("L1", "04_l1_snr_timeseries.png")):
        res = analyses[det]
        t_rel = res.snr_times - ref
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.5, 1.0]})

        ax1.plot(t_rel, res.snr_abs, lw=0.7, color=DETECTOR_COLORS[det], label=f"{det} |SNR|")
        ax1.axvline(0.0, color="#333333", ls="--", lw=0.9, label="GW150914 ref GPS")
        ax1.scatter(
            [res.peak_rel_to_ref_s],
            [res.peak_snr],
            color="#2ca02c",
            zorder=5,
            label=f"Peak |SNR|={res.peak_snr:.2f}",
        )
        ax1.set_xlabel(f"Time relative to GPS {ref:.1f} (s)")
        ax1.set_ylabel("Matched-filter |SNR|")
        ax1.set_title(f"{det} Full Cropped Window")
        ax1.legend(loc="upper right")
        _style_axis(ax1)

        zoom = (t_rel >= -0.15) & (t_rel <= 0.15)
        ax2.plot(t_rel[zoom] * 1000.0, res.snr_abs[zoom], lw=1.3, color=DETECTOR_COLORS[det])
        ax2.axvline(0.0, color="#333333", ls="--", lw=0.9, label="Ref GPS (0 ms)")
        ax2.axvline(
            res.event_window_rel_to_ref_s * 1000.0,
            color="#2ca02c",
            ls=":",
            lw=1.2,
            label=f"Peak: {res.event_window_rel_to_ref_s * 1000.0:+.2f} ms",
        )
        ax2.set_xlabel(f"Time relative to GPS {ref:.1f} (ms)")
        ax2.set_ylabel("Matched-filter |SNR|")
        ax2.set_title(f"{det} Event Zoom (±150 ms)")
        ax2.legend(loc="upper right")
        _style_axis(ax2)

        mass_info = resolve_template_masses(cfg)
        if mass_info["mass_frame"] == "source":
            mass_desc = (
                f"det m1={mass_info['detector_mass1_solar']:.2f} M☉, "
                f"m2={mass_info['detector_mass2_solar']:.2f} M☉ from z={mass_info['assumed_redshift']}"
            )
        else:
            mass_desc = (
                f"m1={mass_info['template_mass1_solar']:.2f} M☉, "
                f"m2={mass_info['template_mass2_solar']:.2f} M☉, frame={mass_info['mass_frame']}"
            )
        fig.suptitle(
            f"{EVENT_NAME} — {det} Matched-Filter SNR ({cfg.approximant}, {mass_desc})",
            y=1.02,
            fontweight="bold",
        )
        fig.tight_layout()
        _save(fig, fname)

    # 5. Combined detector comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), gridspec_kw={"height_ratios": [1.0, 1.1]})
    for det in ("H1", "L1"):
        res = analyses[det]
        t_rel = res.snr_times - ref
        ax1.plot(t_rel, res.snr_abs, lw=0.8, alpha=0.88, color=DETECTOR_COLORS[det], label=f"{det} (peak={res.peak_snr:.2f})")
    ax1.axvline(0.0, color="#333333", ls="--", lw=0.9, label="GW150914 ref GPS")
    ax1.set_xlabel(f"Time relative to GPS {ref:.1f} (s)")
    ax1.set_ylabel("Matched-filter |SNR|")
    ax1.set_title("Full Cropped Segment — H1 vs L1 SNR")
    ax1.legend(loc="upper right")
    _style_axis(ax1)

    for det in ("H1", "L1"):
        res = analyses[det]
        t_ms = (res.snr_times - ref) * 1000.0
        zoom = (t_ms >= -50.0) & (t_ms <= 50.0)
        ax2.plot(
            t_ms[zoom],
            res.snr_abs[zoom],
            lw=1.6,
            color=DETECTOR_COLORS[det],
            label=f"{det} peak at {res.event_window_rel_to_ref_s * 1000.0:+.2f} ms (|SNR|={res.event_window_peak_snr:.2f})",
        )
        ax2.axvline(res.event_window_rel_to_ref_s * 1000.0, color=DETECTOR_COLORS[det], ls=":", lw=1.2)
    earlier_det = "L1" if analyses["L1"].event_window_peak_gps <= analyses["H1"].event_window_peak_gps else "H1"
    earlier_ms = analyses[earlier_det].event_window_rel_to_ref_s * 1000.0
    ax2.axvspan(
        earlier_ms - timing["max_light_travel_ms"],
        earlier_ms + timing["max_light_travel_ms"],
        color="#aaaaaa",
        alpha=0.18,
        label=f"±{timing['max_light_travel_ms']:.2f} ms causal bound from {earlier_det} peak",
    )
    ax2.set_xlabel(f"Time relative to GPS {ref:.1f} (ms)")
    ax2.set_ylabel("Matched-filter |SNR|")
    ax2.set_title(
        f"Event-Time Overlay — Δt(H1 - L1) = {timing['dt_h1_minus_l1_ms']:+.2f} ms "
        f"(light-travel bound: ±{timing['max_light_travel_ms']:.2f} ms)"
    )
    ax2.legend(loc="upper right")
    _style_axis(ax2)

    fig.suptitle(f"{EVENT_NAME} — H1 & L1 Matched-Filter Comparison", y=1.01, fontweight="bold")
    fig.tight_layout()
    _save(fig, "05_detector_comparison.png")

    # 6. Event-centered multi-panel analysis summary
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.2))
    # Panel A: whitened waveforms overlaid
    for det in ("H1", "L1"):
        res = analyses[det]
        t_ms = (res.whitened_times - ref) * 1000.0
        zoom = (t_ms >= -120.0) & (t_ms <= 80.0)
        axes[0].plot(t_ms[zoom], res.whitened_strain[zoom], lw=1.2, alpha=0.88, color=DETECTOR_COLORS[det], label=f"{det} whitened strain")
    axes[0].axvline(0.0, color="#333333", ls="--", lw=0.9, label="Ref GPS")
    axes[0].set_ylabel("Whitened strain (σ)")
    axes[0].set_xlabel(f"Time relative to GPS {ref:.1f} (ms)")
    axes[0].set_title("A. Whitened Strain Near Coalescence (Unshifted Detector Times)")
    axes[0].legend(loc="upper left")
    _style_axis(axes[0])

    # Panel B: Amplitude Spectral Density (ASD = sqrt(PSD))
    for det in ("H1", "L1"):
        res = analyses[det]
        mask = (res.psd_freqs >= 10.0) & (res.psd_freqs <= cfg.sample_rate / 2.0) & (res.psd_values > 0.0)
        axes[1].loglog(res.psd_freqs[mask], np.sqrt(res.psd_values[mask]), lw=1.1, color=DETECTOR_COLORS[det], label=f"{det} ASD")
    axes[1].axvline(cfg.f_lower_hz, color="#2ca02c", ls="--", lw=1.0, label=f"f_lower = {cfg.f_lower_hz:.0f} Hz")
    axes[1].axvline(cfg.f_upper_hz, color="#9467bd", ls="--", lw=1.0, label=f"f_upper = {cfg.f_upper_hz:.0f} Hz")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel(r"ASD (strain / $\sqrt{\mathrm{Hz}}$)")
    axes[1].set_title(f"B. Welch Amplitude Spectral Density (seg_len={cfg.psd_seg_len_s:.1f}s, {cfg.psd_avg_method})")
    axes[1].legend(loc="upper right")
    _style_axis(axes[1])

    # Panel C: Matched-filter SNR zoomed ±120 ms
    for det in ("H1", "L1"):
        res = analyses[det]
        t_ms = (res.snr_times - ref) * 1000.0
        zoom = (t_ms >= -120.0) & (t_ms <= 120.0)
        axes[2].plot(t_ms[zoom], res.snr_abs[zoom], lw=1.5, color=DETECTOR_COLORS[det], label=f"{det} |SNR| (peak={res.event_window_peak_snr:.2f})")
    axes[2].axvline(0.0, color="#333333", ls="--", lw=0.9, label="Ref GPS")
    axes[2].set_xlabel(f"Time relative to GPS {ref:.1f} (ms)")
    axes[2].set_ylabel("Matched-filter |SNR|")
    axes[2].set_title("C. Event-Centered Matched-Filter SNR")
    axes[2].legend(loc="upper right")
    _style_axis(axes[2])

    fig.suptitle(f"{EVENT_NAME} — Event-Centered Multi-Panel Diagnostic Summary", y=1.01, fontweight="bold")
    fig.tight_layout()
    _save(fig, "06_event_centered_analysis.png")

    return created


# =============================================================================
# Output Serialization & Scientific Report
# =============================================================================

def build_results_payload(
    analyses: dict[str, DetectorAnalysis],
    timing: dict[str, Any],
    cfg: AnalysisConfig,
    figure_files: list[str],
) -> dict[str, Any]:
    """Assemble machine-readable recovery results."""
    detectors_out: dict[str, Any] = {}
    for det, res in analyses.items():
        detectors_out[det] = {
            "peak_gps_global": res.peak_gps,
            "peak_snr_global": res.peak_snr,
            "peak_minus_ref_global_s": res.peak_rel_to_ref_s,
            "peak_complex_snr_global_real": float(res.global_complex_snr_peak.real),
            "peak_complex_snr_global_imag": float(res.global_complex_snr_peak.imag),
            "peak_gps_event_window": res.event_window_peak_gps,
            "peak_snr_event_window": res.event_window_peak_snr,
            "peak_minus_ref_event_window_s": res.event_window_rel_to_ref_s,
            "peak_complex_snr_event_window_real": float(res.event_window_complex_snr_peak.real),
            "peak_complex_snr_event_window_imag": float(res.event_window_complex_snr_peak.imag),
            "peak_phase_event_window_rad": float(
                math.atan2(
                    res.event_window_complex_snr_peak.imag,
                    res.event_window_complex_snr_peak.real,
                )
            ),
            "global_peak_matches_event_window": res.global_peak_matches_event_window,
            "template_duration_s": res.template_duration_s,
            "template_start_time_s": res.template_start_time_s,
            "template_peak_offset_ms": res.template_peak_offset_ms,
            "snr_crop_applied_s": res.snr_crop_applied_s,
        }

    h1_snr = analyses["H1"].event_window_peak_snr
    l1_snr = analyses["L1"].event_window_peak_snr
    coincident_quadrature_snr = float(math.sqrt(h1_snr**2 + l1_snr**2))
    both_global_in_window = bool(
        analyses["H1"].global_peak_matches_event_window
        and analyses["L1"].global_peak_matches_event_window
    )

    mass_info = resolve_template_masses(cfg)
    return {
        "event_name": cfg.event_name,
        "reference_gps": cfg.reference_gps,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detectors": detectors_out,
        "coincident_quadrature_snr": coincident_quadrature_snr,
        "coincident_quadrature_snr_definition": (
            "Coincident-detector quadrature SNR summary sqrt(rho_H1^2 + rho_L1^2) computed "
            "from independent single-detector event-window |SNR| peaks; NOT a coherent "
            "network matched-filter statistic."
        ),
        "timing_comparison": timing,
        "timing_within_physical_light_travel": bool(timing["within_physical_light_travel"]),
        "timing_compatible_with_tolerance": bool(timing["compatible_with_tolerance"]),
        "both_global_peaks_in_event_window": both_global_in_window,
        "statistical_significance_assessed": False,
        "compatible_dual_detector_response": bool(
            timing["compatible_with_tolerance"] and both_global_in_window
        ),
        "compatibility_scope_note": (
            "Indicates timing consistency and peak alignment in the event window only. "
            "No chi-squared signal-consistency veto, template bank, or background/FAR "
            "estimation is performed."
        ),
        "template": {
            "approximant": cfg.approximant,
            "mass1_solar": mass_info["template_mass1_solar"],
            "mass2_solar": mass_info["template_mass2_solar"],
            "mass_frame": mass_info["mass_frame"],
            "input_mass1_solar": mass_info["input_mass1_solar"],
            "input_mass2_solar": mass_info["input_mass2_solar"],
            "source_mass1_solar": mass_info["source_mass1_solar"],
            "source_mass2_solar": mass_info["source_mass2_solar"],
            "assumed_redshift": mass_info["assumed_redshift"],
            "conversion_formula": mass_info["conversion_formula"],
            "detector_mass1_solar": mass_info["detector_mass1_solar"],
            "detector_mass2_solar": mass_info["detector_mass2_solar"],
            "spin1z": cfg.spin1z,
            "spin2z": cfg.spin2z,
            "selection_basis": mass_info["note"],
        },
        "conditioning": {
            "highpass_hz": cfg.highpass_hz,
            "highpass_order": cfg.highpass_order,
            "f_lower_hz": cfg.f_lower_hz,
            "f_upper_hz": cfg.f_upper_hz,
            "psd_seg_len_s": cfg.psd_seg_len_s,
            "psd_seg_stride_s": cfg.psd_seg_stride_s,
            "psd_max_filter_s": cfg.psd_max_filter_s,
            "psd_avg_method": cfg.psd_avg_method,
            "strain_crop_s": cfg.strain_crop_s,
            "snr_crop_s": cfg.snr_crop_s,
        },
        "figures": figure_files,
        "scientific_disclaimer": (
            "Recovery of the known GW150914 event validates baseline pipeline execution only. "
            "It is NOT a new detection and does NOT establish sensitivity, background rate, "
            "or discovery capability for unknown events."
        ),
    }


def build_metadata_payload(
    analyses: dict[str, DetectorAnalysis],
    cfg: AnalysisConfig,
) -> dict[str, Any]:
    """Assemble provenance, environment, and data-integrity metadata."""
    sources: dict[str, Any] = {}
    for det, res in analyses.items():
        rec = res.record
        sources[det] = {
            "source_url": rec.source_url,
            "local_path": rec.local_path,
            "sha256": rec.sha256,
            "file_size_bytes": rec.file_size_bytes,
            "from_cache": rec.from_cache,
            "acquired_at_utc": rec.acquired_at_utc,
            "file_gps_start": rec.file_gps_start,
            "file_duration_s": rec.file_duration_s,
            "file_sample_rate_hz": rec.file_sample_rate_hz,
            "requested_gps_start": rec.requested_gps_start,
            "requested_gps_end": rec.requested_gps_end,
            "slice_gps_start": rec.slice_gps_start,
            "slice_gps_end": rec.slice_gps_end,
            "grid_snap_offset_s": rec.grid_snap_offset_s,
            "utc_start": rec.utc_start,
            "dq_summary": rec.dq_summary,
            "validation_stats": rec.validation_stats,
        }

    return {
        "pipeline": "OpenGWAI V2 GW150914 Recovery Pipeline",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "git_commit": get_git_commit(),
        "package_versions": get_package_versions(),
        "command_line": sys.argv,
        "mass_conversion": resolve_template_masses(cfg),
        "configuration": asdict(cfg),
        "data_sources": sources,
    }


def render_recovery_report(results: dict[str, Any], metadata: dict[str, Any]) -> str:
    """Render a human-readable Markdown recovery report from computed values."""
    h1 = results["detectors"]["H1"]
    l1 = results["detectors"]["L1"]
    tm = results["timing_comparison"]
    tpl = results["template"]
    cond = results["conditioning"]
    cfg = metadata["configuration"]

    lines = [
        f"# OpenGWAI V2 — {results['event_name']} Recovery Report",
        "",
        f"- **Generated (UTC):** `{results['generated_at_utc']}`",
        f"- **Git Commit:** `{metadata.get('git_commit') or 'unavailable'}`",
        f"- **Reference GPS Time:** `{results['reference_gps']:.1f} s`",
        f"- **Analysis Window:** `[{cfg['gps_start']:.1f}, {cfg['gps_end']:.1f}]` (`{cfg['duration_s']:.1f} s` @ `{cfg['sample_rate']} Hz`)"
        if "gps_start" in cfg
        else f"- **Analysis Duration:** `{cfg['duration_s']:.1f} s` @ `{cfg['sample_rate']} Hz`",
        "",
        "> **Scientific Scope Disclaimer:**",
        f"> {results['scientific_disclaimer']}",
        "",
        "## 1. Recovery Summary",
        "",
        "| Detector | Peak GPS (Event Window) | Peak \\|SNR\\| (Event Window) | Δt vs Ref (ms) | Global Peak Matches Event Window |",
        "| :--- | ---: | ---: | ---: | :---: |",
        f"| H1 | `{h1['peak_gps_event_window']:.6f}` | `{h1['peak_snr_event_window']:.2f}` | `{h1['peak_minus_ref_event_window_s'] * 1000.0:+.2f}` | `{'Yes' if h1['global_peak_matches_event_window'] else 'No'}` |",
        f"| L1 | `{l1['peak_gps_event_window']:.6f}` | `{l1['peak_snr_event_window']:.2f}` | `{l1['peak_minus_ref_event_window_s'] * 1000.0:+.2f}` | `{'Yes' if l1['global_peak_matches_event_window'] else 'No'}` |",
        "",
        f"- **Coincident-Detector Quadrature SNR Summary (√(ρ²_H1 + ρ²_L1)):** `{results['coincident_quadrature_snr']:.2f}` *(non-coherent summary of independent H1 and L1 peaks, not a coherent network matched-filter statistic)*",
        f"- **Measured Δt (H1 − L1):** `{tm['dt_h1_minus_l1_ms']:+.2f} ms` (`{tm['dt_h1_minus_l1_s']:+.6f} s`)",
        f"- **Physical H1–L1 Light-Travel Bound:** `±{tm['max_light_travel_ms']:.3f} ms`",
        f"- **Within Physical Light-Travel Bound:** `{'Yes' if tm['within_physical_light_travel'] else 'No'}`",
        f"- **Compatible Within Tolerance (±{tm['max_light_travel_ms'] + tm['tolerance_ms']:.2f} ms):** `{'Yes' if tm['compatible_with_tolerance'] else 'No'}`",
        f"- **Published Reference Δt (H1 − L1, Abbott et al. 2016):** `+{tm['published_ref_dt_h1_minus_l1_ms']:.1f} ms`",
        f"- **Dual-Detector Compatibility Assessment:** `{'Timing & event-window peak compatible' if results['compatible_dual_detector_response'] else 'Requires review'}` ({results['compatibility_scope_note']})",
        "",
        "## 2. Template, Mass-Frame & Conditioning Parameters",
        "",
        f"- **Approximant:** `{tpl['approximant']}`",
        f"- **Mass-Frame Convention:** `{tpl['mass_frame']}`",
        f"- **Input Masses:** `m1 = {tpl['input_mass1_solar']:.2f} M☉`, `m2 = {tpl['input_mass2_solar']:.2f} M☉`",
        f"- **Source-Frame Masses:** `m1 = {tpl['source_mass1_solar']:.2f} M☉`, `m2 = {tpl['source_mass2_solar']:.2f} M☉`"
        if tpl["source_mass1_solar"] is not None
        else "- **Source-Frame Masses:** `not assigned`",
        f"- **Assumed Redshift (z):** `{tpl['assumed_redshift']:.4f}` *(illustrative assumption, not authoritative posterior estimate)*"
        if tpl["assumed_redshift"] is not None
        else "- **Assumed Redshift (z):** `none`",
        f"- **Conversion Formula:** `{tpl['conversion_formula']}`"
        if tpl["conversion_formula"] is not None
        else "- **Conversion Formula:** `none`",
        f"- **Converted / Effective Detector-Frame Masses:** `m1 = {tpl['detector_mass1_solar']:.2f} M☉`, `m2 = {tpl['detector_mass2_solar']:.2f} M☉`"
        if tpl["detector_mass1_solar"] is not None
        else f"- **Effective Template Masses Passed to PyCBC:** `m1 = {tpl['mass1_solar']:.2f} M☉`, `m2 = {tpl['mass2_solar']:.2f} M☉` *(original mass frame unspecified)*",
        f"- **Aligned Spins:** `χ1z = {tpl['spin1z']:.2f}`, `χ2z = {tpl['spin2z']:.2f}`",
        f"- **Selection Basis / Note:** {tpl['selection_basis']}",
        f"- **Comparison Context:** Running `--mass-frame unspecified` (default `reports/gw150914_recovery`) preserves the original `36 + 29 M☉` baseline without retroactively assigning a frame. Running `--mass-frame source --redshift 0.09` (default `reports/gw150914_recovery_detector_frame`) scales the same `36 + 29 M☉` input to `39.24 + 31.61 M☉` under identical GWOSC data, GPS window, conditioning, PSD estimation, approximant, and search settings for controlled comparison.",
        f"- **Highpass FIR:** `{cond['highpass_hz']:.1f} Hz`, order `{cond['highpass_order']}`",
        f"- **Matched-Filter Band:** `{cond['f_lower_hz']:.1f} – {cond['f_upper_hz']:.1f} Hz`",
        f"- **Welch PSD:** `seg_len = {cond['psd_seg_len_s']:.1f} s`, `stride = {cond['psd_seg_stride_s']:.1f} s`, `avg = {cond['psd_avg_method']}`, `max_filter = {cond['psd_max_filter_s']:.1f} s`",
        f"- **Boundary Cropping:** strain `{cond['strain_crop_s']:.1f} s`/side, SNR H1 `{h1['snr_crop_applied_s']:.2f} s`/side & L1 `{l1['snr_crop_applied_s']:.2f} s`/side",
        "",
        "## 3. Data Provenance",
        "",
        "| Detector | Source URL | File GPS Start | File Duration (s) | SHA-256 (prefix) | DQ Data Bit Valid |",
        "| :--- | :--- | ---: | ---: | :--- | :---: |",
    ]

    for det in ("H1", "L1"):
        src = metadata["data_sources"][det]
        dq_ok = src["dq_summary"].get("all_data_bit_set", "n/a")
        lines.append(
            f"| {det} | `{src['source_url']}` | `{src['file_gps_start']:.1f}` | "
            f"`{src['file_duration_s']:.1f}` | `{src['sha256'][:16]}…` | `{dq_ok}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Interpretation of Timing & SNR Deviations",
            "",
            "- **Detector arrival-time difference:** Gravitational waves arrive at L1 and H1 at different GPS times depending on sky location; identical peak timestamps are not expected.",
            "- **Template mismatch:** Using fixed zero-spin template masses (instead of full Bayesian parameter estimation over masses, spins, inclination, and precession) causes slight SNR reduction and sub-millisecond timing offsets.",
            "- **PSD variance & conditioning:** Finite-duration Welch PSD estimation and inverse-spectrum truncation introduce small variance relative to an ideal stationary noise curve.",
            "- **Calibration & detector noise:** Real strain calibration uncertainties and non-Gaussian background noise affect recovered peak times and amplitudes.",
            "",
            "## 5. Generated Figures",
            "",
        ]
    )
    for fig_name in results["figures"]:
        lines.append(f"- [{fig_name}]({fig_name})")

    lines.append("")
    return "\n".join(lines)


def write_outputs(
    analyses: dict[str, DetectorAnalysis],
    timing: dict[str, Any],
    cfg: AnalysisConfig,
    figure_files: list[str],
    output_dir: Path,
    logger: logging.Logger,
) -> None:
    """Write config.json, results.json, metadata.json, and recovery_report.md."""
    mass_info = resolve_template_masses(cfg)
    config_payload = asdict(cfg)
    config_payload["gps_start"] = cfg.gps_start
    config_payload["gps_end"] = cfg.gps_end
    config_payload["mass_conversion"] = mass_info

    results = build_results_payload(analyses, timing, cfg, figure_files)
    metadata = build_metadata_payload(analyses, cfg)
    metadata["configuration"] = config_payload
    report_md = render_recovery_report(results, metadata)

    files = {
        "config.json": json.dumps(config_payload, indent=2),
        "results.json": json.dumps(results, indent=2),
        "metadata.json": json.dumps(metadata, indent=2),
        "recovery_report.md": report_md,
    }
    for name, content in files.items():
        path = output_dir / name
        path.write_text(content, encoding="utf-8")
        logger.info("Wrote %s", path)


# =============================================================================
# CLI & Main Entrypoint
# =============================================================================

def parse_args(argv: list[str] | None = None) -> AnalysisConfig:
    """Parse command-line arguments into an ``AnalysisConfig``."""
    parser = argparse.ArgumentParser(
        description="OpenGWAI V2 — Reproducible GW150914 Matched-Filter Recovery Pipeline"
    )
    parser.add_argument("--reference-gps", type=float, default=GW150914_GPS_REF)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S, help="Total window centered on event (s)")
    parser.add_argument("--highpass-hz", type=float, default=DEFAULT_HIGHPASS_HZ)
    parser.add_argument("--highpass-order", type=int, default=DEFAULT_HIGHPASS_ORDER)
    parser.add_argument("--f-lower", type=float, default=DEFAULT_FLOW_HZ)
    parser.add_argument("--f-upper", type=float, default=DEFAULT_FHIGH_HZ)
    parser.add_argument("--psd-seg-len", type=float, default=DEFAULT_PSD_SEG_LEN_S)
    parser.add_argument("--psd-seg-stride", type=float, default=DEFAULT_PSD_SEG_STRIDE_S)
    parser.add_argument("--psd-max-filter", type=float, default=DEFAULT_PSD_MAX_FILTER_S)
    parser.add_argument("--psd-avg-method", choices=("median", "mean", "median-mean"), default="median")
    parser.add_argument("--strain-crop", type=float, default=DEFAULT_STRAIN_CROP_S)
    parser.add_argument("--snr-crop", type=float, default=DEFAULT_SNR_CROP_S)
    parser.add_argument("--approximant", type=str, default=DEFAULT_APPROXIMANT)
    parser.add_argument("--mass1", type=float, default=DEFAULT_MASS1_SOLAR)
    parser.add_argument("--mass2", type=float, default=DEFAULT_MASS2_SOLAR)
    parser.add_argument(
        "--mass-frame",
        choices=VALID_MASS_FRAMES,
        default=DEFAULT_MASS_FRAME,
        help="Mass-frame convention for --mass1/--mass2 ('unspecified' preserves original baseline).",
    )
    parser.add_argument(
        "--redshift",
        type=float,
        default=None,
        help="Assumed redshift z for source-to-detector conversion (required only when --mass-frame source).",
    )
    parser.add_argument("--spin1z", type=float, default=DEFAULT_SPIN1Z)
    parser.add_argument("--spin2z", type=float, default=DEFAULT_SPIN2Z)
    parser.add_argument("--event-search-window", type=float, default=0.5)
    parser.add_argument("--timing-tolerance", type=float, default=TIMING_TOLERANCE_S)
    parser.add_argument("--gwosc-host", type=str, default=DEFAULT_GWOSC_HOST)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Output directory. Defaults to reports/gw150914_recovery for 'unspecified' "
            "baseline and reports/gw150914_recovery_detector_frame for explicit 'source'/'detector' runs."
        ),
    )
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--local-h1", type=str, default=None, help="Optional local GWOSC HDF5 path for H1")
    parser.add_argument("--local-l1", type=str, default=None, help="Optional local GWOSC HDF5 path for L1")
    parser.add_argument("--skip-download", action="store_true", help="Fail instead of querying/downloading GWOSC")

    ns = parser.parse_args(argv)
    if ns.output_dir is not None:
        output_dir = ns.output_dir
    elif ns.mass_frame == DEFAULT_MASS_FRAME:
        output_dir = str(DEFAULT_OUTPUT_DIR)
    else:
        output_dir = str(DEFAULT_DETECTOR_FRAME_OUTPUT_DIR)

    return AnalysisConfig(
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
        mass1_solar=ns.mass1,
        mass2_solar=ns.mass2,
        mass_frame=ns.mass_frame,
        redshift=ns.redshift,
        spin1z=ns.spin1z,
        spin2z=ns.spin2z,
        event_search_window_s=ns.event_search_window,
        timing_tolerance_s=ns.timing_tolerance,
        gwosc_host=ns.gwosc_host,
        output_dir=output_dir,
        cache_dir=ns.cache_dir,
        local_h1=ns.local_h1,
        local_l1=ns.local_l1,
        skip_download=ns.skip_download,
    )


def run_pipeline(cfg: AnalysisConfig) -> dict[str, Any]:
    """Execute the end-to-end GW150914 recovery pipeline."""
    output_dir = setup_output_dir(Path(cfg.output_dir))
    logger = configure_logging(output_dir)

    logger.info("Starting OpenGWAI V2 GW150914 recovery pipeline")
    logger.info("Event window: GPS [%.2f, %.2f] (%.1f s @ %d Hz)", cfg.gps_start, cfg.gps_end, cfg.duration_s, cfg.sample_rate)

    validate_config(cfg)
    pycbc_api = ensure_pycbc()

    analyses: dict[str, DetectorAnalysis] = {}
    for det in cfg.detectors:
        record = acquire_detector_data(det, cfg, logger)
        analyses[det] = analyze_detector(record, cfg, pycbc_api, logger)

    timing = evaluate_detector_timing(
        h1_peak_gps=analyses["H1"].event_window_peak_gps,
        l1_peak_gps=analyses["L1"].event_window_peak_gps,
        reference_gps=cfg.reference_gps,
        tolerance_s=cfg.timing_tolerance_s,
    )
    logger.info(
        "Detector timing: Δt(H1 - L1) = %+.2f ms (light-travel bound ±%.2f ms, within=%s, compatible=%s)",
        timing["dt_h1_minus_l1_ms"],
        timing["max_light_travel_ms"],
        timing["within_physical_light_travel"],
        timing["compatible_with_tolerance"],
    )

    figure_files = generate_figures(analyses, timing, cfg, output_dir, logger)
    write_outputs(analyses, timing, cfg, figure_files, output_dir, logger)

    logger.info("Pipeline completed successfully. Outputs saved to %s", output_dir)
    return build_results_payload(analyses, timing, cfg, figure_files)


def main(argv: list[str] | None = None) -> int:
    try:
        cfg = parse_args(argv)
        run_pipeline(cfg)
        return 0
    except PipelineError as exc:
        logger = logging.getLogger("opengwai.gw150914")
        if logger.handlers:
            logger.error("Pipeline aborted: %s", exc)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger = logging.getLogger("opengwai.gw150914")
        if logger.handlers:
            logger.exception("Unexpected error during pipeline execution: %s", exc)
        else:
            print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
