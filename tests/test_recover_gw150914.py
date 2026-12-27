"""Validation tests for scripts/recover_gw150914.py.

These tests verify data integrity checks, GPS/sample-rate metadata validation,
PSD validation, waveform parameter validation, filtering boundary checks,
output-directory handling, timing consistency, and report generation without
requiring PyCBC to be installed (runs cleanly in Python 3.11+ with h5py/numpy).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

# Allow importing scripts/recover_gw150914.py as a module.
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recover_gw150914 as rg  # noqa: E402


def _write_synthetic_gwosc_hdf5(
    path: Path,
    detector: str = "H1",
    gps_start: float = 1126259400.0,
    duration_s: int = 128,
    sample_rate: int = 4096,
    strain: np.ndarray | None = None,
    dq_mask: np.ndarray | None = None,
    include_meta: bool = True,
    include_xspacing: bool = True,
    include_strain: bool = True,
    detector_meta: str | None = None,
    gps_meta: float | None = None,
) -> Path:
    rng = np.random.default_rng(42)
    n_samples = duration_s * sample_rate
    if strain is None:
        strain = rng.normal(loc=0.0, scale=1e-19, size=n_samples)
    with h5py.File(path, "w") as fh:
        if include_strain:
            grp = fh.create_group("strain")
            ds = grp.create_dataset("Strain", data=strain)
            if include_xspacing:
                ds.attrs["Xspacing"] = 1.0 / sample_rate
        if include_meta:
            m = fh.create_group("meta")
            m.create_dataset("Detector", data=np.bytes_(detector_meta or detector))
            m.create_dataset("GPSstart", data=float(gps_start if gps_meta is None else gps_meta))
            m.create_dataset("Duration", data=float(duration_s))
            m.create_dataset("UTCstart", data=np.bytes_("2015-09-14T09:50:00"))
        if dq_mask is not None:
            q = fh.create_group("quality").create_group("simple")
            q.create_dataset("DQmask", data=dq_mask)
    return path


class TestConfigAndBoundaryValidation(unittest.TestCase):
    def test_default_config_valid(self) -> None:
        cfg = rg.AnalysisConfig()
        rg.validate_config(cfg)

    def test_invalid_reference_gps(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(reference_gps=-1.0))

    def test_invalid_sample_rate(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(sample_rate=0))

    def test_invalid_detector_list(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(detectors=("X9",)))

    def test_highpass_above_flow_rejected(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(rg.AnalysisConfig(highpass_hz=25.0, f_lower_hz=20.0))

    def test_fupper_above_nyquist_rejected(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(rg.AnalysisConfig(sample_rate=1024, f_upper_hz=1024.0))

    def test_filtering_boundary_strain_crop_too_large(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(rg.AnalysisConfig(duration_s=16.0, strain_crop_s=8.0))

    def test_filtering_boundary_snr_crop_too_large(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(
                rg.AnalysisConfig(duration_s=16.0, strain_crop_s=2.0, snr_crop_s=6.0)
            )

    def test_odd_highpass_order_rejected(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(rg.AnalysisConfig(highpass_order=511))

    def test_psd_segment_too_long_for_duration(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(
                rg.AnalysisConfig(duration_s=10.0, strain_crop_s=2.0, psd_seg_len_s=4.0)
            )

    def test_psd_stride_exceeds_length(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(
                rg.AnalysisConfig(psd_seg_len_s=4.0, psd_seg_stride_s=5.0)
            )


class TestWaveformValidation(unittest.TestCase):
    def test_valid_waveform_params(self) -> None:
        rg.validate_waveform_params("SEOBNRv4_opt", 36.0, 29.0, 0.0, 0.0, 20.0, 1024.0)

    def test_empty_approximant_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            rg.validate_waveform_params("", 36.0, 29.0, 0.0, 0.0, 20.0, 1024.0)

    def test_non_positive_mass_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            rg.validate_waveform_params("SEOBNRv4_opt", 36.0, -5.0, 0.0, 0.0, 20.0, 1024.0)

    def test_mass1_less_than_mass2_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            rg.validate_waveform_params("SEOBNRv4_opt", 20.0, 35.0, 0.0, 0.0, 20.0, 1024.0)

    def test_unphysical_spin_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            rg.validate_waveform_params("SEOBNRv4_opt", 36.0, 29.0, 1.0, 0.0, 20.0, 1024.0)

    def test_bad_frequency_bounds_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            rg.validate_waveform_params("SEOBNRv4_opt", 36.0, 29.0, 0.0, 0.0, 100.0, 50.0)


class TestStrainAndPsdValidation(unittest.TestCase):
    def test_valid_strain_array(self) -> None:
        rng = np.random.default_rng(1)
        arr = rng.normal(0.0, 1e-19, size=4096)
        stats = rg.validate_strain_array(arr, "H1", 4096.0, expected_sample_rate_hz=4096)
        self.assertEqual(stats["num_samples"], 4096)
        self.assertEqual(stats["nan_count"], 0)
        self.assertEqual(stats["inf_count"], 0)

    def test_empty_strain_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(np.array([]), "H1", 4096.0)

    def test_multidimensional_strain_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(np.ones((10, 10)), "H1", 4096.0)

    def test_nan_and_inf_rejected(self) -> None:
        arr = np.ones(100, dtype=np.float64) + np.linspace(0, 1, 100)
        arr[5] = np.nan
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(arr, "H1", 4096.0)

        arr[5] = np.inf
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(arr, "H1", 4096.0)

    def test_constant_strain_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(np.full(256, 1.0), "L1", 4096.0)

    def test_excessive_zero_dropouts_rejected(self) -> None:
        arr = np.linspace(1.0, 2.0, 1000)
        arr[:100] = 0.0
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(arr, "H1", 4096.0)

    def test_sample_rate_mismatch_rejected(self) -> None:
        arr = np.linspace(0.1, 2.0, 256)
        with self.assertRaises(rg.DataValidationError):
            rg.validate_strain_array(arr, "H1", 2048.0, expected_sample_rate_hz=4096)

    def test_psd_validation_rejects_nan_and_nonpositive(self) -> None:
        freqs = np.linspace(0.0, 2048.0, 2049)
        good_psd = np.full_like(freqs, 1e-46)
        rg.validate_psd_array(good_psd, freqs, 20.0, 1024.0)

        bad_nan = good_psd.copy()
        bad_nan[100] = np.nan
        with self.assertRaises(rg.ConditioningError):
            rg.validate_psd_array(bad_nan, freqs, 20.0, 1024.0)

        bad_zero = good_psd.copy()
        bad_zero[100] = 0.0
        with self.assertRaises(rg.ConditioningError):
            rg.validate_psd_array(bad_zero, freqs, 20.0, 1024.0)

        with self.assertRaises(rg.ConditioningError):
            rg.validate_psd_array(good_psd, freqs, 3000.0, 4000.0)


class TestGwoscHdf5Validation(unittest.TestCase):
    def test_valid_hdf5_slice_and_dq_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "H-H1_GWOSC_4KHZ_R1-1126259400-128.hdf5"
            dq = np.ones(128, dtype=np.int64)
            _write_synthetic_gwosc_hdf5(
                path, detector="H1", gps_start=1126259400.0, duration_s=128, sample_rate=4096, dq_mask=dq
            )
            rec = rg.read_and_validate_gwosc_hdf5(
                path=path,
                expected_detector="H1",
                req_gps_start=1126259430.0,
                req_gps_end=1126259494.0,
                expected_sample_rate=4096,
                source_url="local://test",
                from_cache=True,
            )
            self.assertEqual(rec.detector, "H1")
            self.assertEqual(rec.raw_strain.size, 64 * 4096)
            self.assertTrue(rec.dq_summary["all_data_bit_set"])
            self.assertEqual(len(rec.sha256), 64)

    def test_missing_file_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.read_and_validate_gwosc_hdf5(
                path=Path("does_not_exist.hdf5"),
                expected_detector="H1",
                req_gps_start=1126259400.0,
                req_gps_end=1126259432.0,
                expected_sample_rate=4096,
                source_url="local://missing",
                from_cache=True,
            )

    def test_detector_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong_ifo.hdf5"
            _write_synthetic_gwosc_hdf5(path, detector="H1", detector_meta="L1")
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259400.0, 1126259432.0, 4096, "local://t", True
                )

    def test_out_of_bounds_gps_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.hdf5"
            _write_synthetic_gwosc_hdf5(path, duration_s=16, sample_rate=512)
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259390.0, 1126259410.0, 512, "local://t", True
                )

    def test_missing_strain_dataset_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "no_strain.hdf5"
            _write_synthetic_gwosc_hdf5(path, include_strain=False, duration_s=8, sample_rate=256)
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259400.0, 1126259408.0, 256, "local://t", True
                )

    def test_bad_dq_mask_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_dq.hdf5"
            dq = np.ones(16, dtype=np.int64)
            dq[4] = 0
            _write_synthetic_gwosc_hdf5(path, duration_s=16, sample_rate=256, dq_mask=dq)
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259400.0, 1126259416.0, 256, "local://t", True
                )

    def test_missing_xspacing_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "no_xspacing.hdf5"
            _write_synthetic_gwosc_hdf5(
                path, duration_s=8, sample_rate=256, include_xspacing=False
            )
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259400.0, 1126259408.0, 256, "local://t", True
                )


class TestTimingAndOutputHandling(unittest.TestCase):
    def test_timing_evaluation_physical_bound(self) -> None:
        ref = rg.GW150914_GPS_REF
        # Typical physical arrival offset (~6.9 ms)
        res_ok = rg.evaluate_detector_timing(ref + 0.0020, ref - 0.0049, ref)
        self.assertTrue(res_ok["within_physical_light_travel"])
        self.assertTrue(res_ok["compatible_with_tolerance"])
        self.assertAlmostEqual(res_ok["dt_h1_minus_l1_ms"], 6.9, places=3)

        # Unphysical offset (> 10.012 ms + 5 ms tolerance)
        res_bad = rg.evaluate_detector_timing(ref + 0.025, ref, ref)
        self.assertFalse(res_bad["within_physical_light_travel"])
        self.assertFalse(res_bad["compatible_with_tolerance"])

    def test_missing_output_directory_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "reports" / "gw150914_recovery"
            self.assertFalse(nested.exists())
            created = rg.setup_output_dir(nested)
            self.assertTrue(created.exists())
            self.assertTrue(created.is_dir())

    def test_missing_output_dir_path_is_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "not_a_dir"
            blocker.write_text("block", encoding="utf-8")
            with self.assertRaises(rg.PipelineError):
                rg.setup_output_dir(blocker)

    def test_missing_pycbc_reports_clear_error(self) -> None:
        # In environments without PyCBC (e.g. native Windows), ensure_pycbc raises MissingDependencyError.
        try:
            rg.ensure_pycbc()
        except rg.MissingDependencyError as exc:
            self.assertIn("Google Colab", str(exc))

    def test_skip_download_without_local_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = rg.setup_output_dir(Path(tmp))
            logger = rg.configure_logging(out)
            cfg = rg.AnalysisConfig(skip_download=True, output_dir=str(out))
            with self.assertRaises(rg.DataValidationError):
                rg.acquire_detector_data("H1", cfg, logger)
            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)

    def test_config_round_trip_json(self) -> None:
        cfg = rg.AnalysisConfig()
        text = json.dumps({"gps_start": cfg.gps_start, "gps_end": cfg.gps_end, "ref": cfg.reference_gps})
        parsed = json.loads(text)
        self.assertAlmostEqual(parsed["gps_end"] - parsed["gps_start"], cfg.duration_s)

    def test_non_finite_timing_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.evaluate_detector_timing(float("nan"), rg.GW150914_GPS_REF, rg.GW150914_GPS_REF)
        with self.assertRaises(rg.DataValidationError):
            rg.evaluate_detector_timing(rg.GW150914_GPS_REF, float("inf"), rg.GW150914_GPS_REF)
        with self.assertRaises(rg.DataValidationError):
            rg.evaluate_detector_timing(rg.GW150914_GPS_REF, rg.GW150914_GPS_REF, rg.GW150914_GPS_REF, -0.1)


class TestAuditedScientificAndProvenanceChecks(unittest.TestCase):
    """Tests added after the scientific audit (synthetic checks only — not real GW150914)."""

    def test_missing_h1_or_l1_detector_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(detectors=("H1",)))
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(detectors=("H1", "V1")))

    def test_strain_crop_shorter_than_fir_order_rejected(self) -> None:
        with self.assertRaises(rg.ConditioningError):
            rg.validate_config(
                rg.AnalysisConfig(sample_rate=4096, highpass_order=1024, strain_crop_s=0.1)
            )

    def test_invalid_search_window_and_tolerance_rejected(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(event_search_window_s=0.0))
        with self.assertRaises(rg.DataValidationError):
            rg.validate_config(rg.AnalysisConfig(timing_tolerance_s=-0.001))

    def test_select_covering_gwosc_url_skips_32s_for_128s_window(self) -> None:
        gps_start = 1126259398.4
        gps_end = 1126259526.4
        urls = [
            "https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126259447-32.hdf5",
            "https://gwosc.org/archive/data/O1/1125908480/H-H1_LOSC_4_V1-1126257414-4096.hdf5",
            "https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126257415-4096.hdf5",
            "https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R2-1126257415-4096.hdf5",
        ]
        chosen = rg.select_covering_gwosc_url(urls, gps_start, gps_end, "H1")
        self.assertIn("R2-1126257415-4096.hdf5", chosen)

    def test_select_covering_gwosc_url_rejects_when_none_cover(self) -> None:
        urls = [
            "https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126259447-32.hdf5",
        ]
        with self.assertRaises(rg.DataValidationError):
            rg.select_covering_gwosc_url(urls, 1126259398.4, 1126259526.4, "H1")

    def test_hdf5_duration_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_duration.hdf5"
            rng = np.random.default_rng(7)
            strain = rng.normal(0.0, 1e-19, size=8 * 256)
            with h5py.File(path, "w") as fh:
                ds = fh.create_group("strain").create_dataset("Strain", data=strain)
                ds.attrs["Xspacing"] = 1.0 / 256
                m = fh.create_group("meta")
                m.create_dataset("Detector", data=np.bytes_("H1"))
                m.create_dataset("GPSstart", data=1126259400.0)
                m.create_dataset("Duration", data=16.0)  # mismatch vs 8s strain
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259400.0, 1126259408.0, 256, "local://bad", True
                )

    def test_hdf5_dqmask_wrong_length_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_dq_len.hdf5"
            _write_synthetic_gwosc_hdf5(
                path, duration_s=16, sample_rate=256, dq_mask=np.ones(4, dtype=np.int64)
            )
            with self.assertRaises(rg.DataValidationError):
                rg.read_and_validate_gwosc_hdf5(
                    path, "H1", 1126259400.0, 1126259416.0, 256, "local://bad_dq", True
                )

    def test_subsample_gps_grid_snap_tracked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snap.hdf5"
            _write_synthetic_gwosc_hdf5(
                path, detector="H1", gps_start=1126259400.0, duration_s=128, sample_rate=4096
            )
            req_start = 1126259462.4 - 32.0
            req_end = 1126259462.4 + 32.0
            rec = rg.read_and_validate_gwosc_hdf5(
                path, "H1", req_start, req_end, 4096, "local://snap", True
            )
            self.assertLessEqual(abs(rec.grid_snap_offset_s), 0.5 / 4096.0 + 1e-12)
            self.assertAlmostEqual(rec.slice_gps_start - req_start, rec.grid_snap_offset_s, places=12)

    def test_whitening_parseval_unit_variance_white_and_colored_noise(self) -> None:
        rng = np.random.default_rng(99)
        fs = 4096
        dt = 1.0 / fs
        duration_s = 64.0
        n = int(fs * duration_s)
        freqs = np.fft.rfftfreq(n, d=dt)
        df = 1.0 / duration_s

        # 1. White unit-variance noise: S_n(f) = 2 * dt
        x_white = rng.normal(0.0, 1.0, size=n)
        X_white = np.fft.rfft(x_white) * dt
        psd_white = np.full_like(freqs, 2.0 * dt)
        w = rg.compute_whitened_array_numpy(
            X_white, freqs, psd_white, dt, n, f_lower_hz=20.0, f_upper_hz=1024.0, taper_hz=2.0
        )
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertAlmostEqual(float(np.std(w)), 1.0, delta=0.05)

        # 2. Colored noise synthesized from known analytical ASD curve
        asd_model = np.where(freqs > 0, 1e-23 * (1.0 + (30.0 / np.maximum(freqs, 1.0)) ** 2), 1.0)
        psd_color = asd_model**2
        # Generate frequency-domain Gaussian noise matching E[|X(f)|^2] = (T/2) * S_n(f)
        sigma = np.sqrt(0.5 * psd_color / df / 2.0)
        X_color = (rng.normal(size=freqs.size) + 1j * rng.normal(size=freqs.size)) * sigma
        X_color[0] = 0.0
        X_color[-1] = 0.0
        w_color = rg.compute_whitened_array_numpy(
            X_color, freqs, psd_color, dt, n, f_lower_hz=20.0, f_upper_hz=1024.0, taper_hz=2.0
        )
        self.assertTrue(np.all(np.isfinite(w_color)))
        self.assertAlmostEqual(float(np.std(w_color)), 1.0, delta=0.05)

    def test_synthetic_chirp_matched_filter_timing_alignment(self) -> None:
        """Pure-NumPy synthetic injection check for cyclic shift & H1/L1 Δt math.

        This validates FFT correlation timing conventions only; it does NOT
        represent PyCBC execution or real GW150914 recovery.
        """
        rng = np.random.default_rng(2026)
        fs = 4096
        dt = 1.0 / fs
        duration_s = 16.0
        n = int(fs * duration_s)
        epoch = rg.GW150914_GPS_REF - duration_s / 2.0
        times = epoch + np.arange(n) * dt

        # Synthetic band-limited chirp packet of length 0.8s with merger at waveform t=0
        t_tmpl = np.arange(-0.6, 0.2, dt)
        env = np.exp(-0.5 * (t_tmpl / 0.06) ** 2)
        freq_inst = 40.0 + 180.0 * np.clip((t_tmpl + 0.6) / 0.6, 0.0, 1.0) ** 2
        phase = 2.0 * np.pi * np.cumsum(freq_inst) * dt
        tmpl = env * np.cos(phase)
        tmpl_start_time = float(t_tmpl[0])  # -0.6 s

        # Resize & cyclic shift by tmpl_start_time (same convention as generate_template)
        freqs = np.fft.rfftfreq(n, d=dt)
        padded = np.zeros(n, dtype=np.float64)
        padded[: tmpl.size] = tmpl
        padded_f = np.fft.rfft(padded)
        # PyCBC cyclic_time_shift(dt) moves sample index t=0 -> t=+dt
        aligned_f = padded_f * np.exp(-2j * np.pi * freqs * tmpl_start_time)

        def _inject_and_recover(target_gps: float, noise_std: float = 0.08) -> float:
            data = rng.normal(0.0, noise_std, size=n)
            # Place merger (t_tmpl == 0) at target_gps
            merger_idx = int(round((target_gps - epoch) / dt))
            start_idx = merger_idx + int(round(tmpl_start_time / dt))
            data[start_idx : start_idx + tmpl.size] += tmpl
            # Frequency-domain complex matched filter for white noise
            data_f = np.fft.rfft(data)
            corr = np.fft.irfft(data_f * np.conj(aligned_f), n=n)
            peak_idx = int(np.argmax(np.abs(corr)))
            return float(times[peak_idx])

        true_h1 = rg.GW150914_GPS_REF + 0.0030
        true_l1 = rg.GW150914_GPS_REF - 0.0040
        rec_h1 = _inject_and_recover(true_h1)
        rec_l1 = _inject_and_recover(true_l1)

        self.assertLessEqual(abs(rec_h1 - true_h1), dt)
        self.assertLessEqual(abs(rec_l1 - true_l1), dt)
        timing = rg.evaluate_detector_timing(rec_h1, rec_l1, rg.GW150914_GPS_REF)
        self.assertTrue(timing["within_physical_light_travel"])
        self.assertAlmostEqual(timing["dt_h1_minus_l1_ms"], 7.0, delta=0.5)

    def test_results_payload_separates_global_and_event_complex_snr(self) -> None:
        cfg = rg.AnalysisConfig()

        def _make_analysis(det: str, peak_gps_ev: float, snr_ev: float, snr_gl: float, ph_ev: float) -> rg.DetectorAnalysis:
            rec = rg.DetectorRecord(
                detector=det,
                source_url="local://synthetic",
                local_path="synthetic.hdf5",
                sha256="0" * 64,
                file_size_bytes=1,
                acquired_at_utc="2026-01-01T00:00:00+00:00",
                from_cache=True,
                file_gps_start=cfg.gps_start,
                file_duration_s=cfg.duration_s,
                file_sample_rate_hz=4096.0,
                requested_gps_start=cfg.gps_start,
                requested_gps_end=cfg.gps_end,
                slice_gps_start=cfg.gps_start,
                slice_gps_end=cfg.gps_end,
                grid_snap_offset_s=0.0,
                utc_start="2015-09-14T09:50:00",
                raw_strain=np.zeros(16),
                sample_rate_hz=4096.0,
                delta_t_s=1.0 / 4096.0,
                dq_summary={"present": False},
                validation_stats={},
            )
            ev_c = snr_ev * complex(np.cos(ph_ev), np.sin(ph_ev))
            gl_c = snr_gl * complex(1.0, 0.0)
            return rg.DetectorAnalysis(
                detector=det,
                record=rec,
                conditioned_strain=None,
                whitened_times=np.zeros(1),
                whitened_strain=np.zeros(1),
                psd_freqs=np.array([20.0, 100.0]),
                psd_values=np.array([1e-46, 1e-46]),
                snr_times=np.array([peak_gps_ev]),
                snr_abs=np.array([snr_ev]),
                global_complex_snr_peak=gl_c,
                event_window_complex_snr_peak=ev_c,
                peak_gps=cfg.reference_gps + 20.0,  # loud glitch outside event window
                peak_snr=snr_gl,
                peak_rel_to_ref_s=20.0,
                event_window_peak_gps=peak_gps_ev,
                event_window_peak_snr=snr_ev,
                event_window_rel_to_ref_s=peak_gps_ev - cfg.reference_gps,
                global_peak_matches_event_window=False,
                template_duration_s=0.8,
                template_start_time_s=-0.6,
                template_peak_offset_ms=0.0,
                snr_crop_applied_s=4.0,
            )

        analyses = {
            "H1": _make_analysis("H1", cfg.reference_gps + 0.002, 12.0, 25.0, 0.5),
            "L1": _make_analysis("L1", cfg.reference_gps - 0.004, 10.0, 18.0, -0.3),
        }
        timing = rg.evaluate_detector_timing(
            analyses["H1"].event_window_peak_gps,
            analyses["L1"].event_window_peak_gps,
            cfg.reference_gps,
        )
        payload = rg.build_results_payload(analyses, timing, cfg, [])
        self.assertTrue(payload["timing_within_physical_light_travel"])
        self.assertFalse(payload["both_global_peaks_in_event_window"])
        self.assertFalse(payload["compatible_dual_detector_response"])
        self.assertFalse(payload["statistical_significance_assessed"])
        self.assertAlmostEqual(payload["detectors"]["H1"]["peak_phase_event_window_rad"], 0.5, places=6)
        self.assertAlmostEqual(payload["detectors"]["H1"]["peak_complex_snr_global_real"], 25.0, places=6)
        self.assertIn("coincident_quadrature_snr", payload)
        self.assertNotIn("combined_quadrature_snr", payload)
        self.assertIn("NOT a coherent", payload["coincident_quadrature_snr_definition"])
        self.assertAlmostEqual(payload["coincident_quadrature_snr"], float(np.hypot(12.0, 10.0)), places=6)

        metadata = rg.build_metadata_payload(analyses, cfg)
        report = rg.render_recovery_report(payload, metadata)
        self.assertIn("Coincident-Detector Quadrature SNR Summary", report)
        self.assertIn("not a coherent network matched-filter statistic", report)


class TestFinalPreExecutionValidation(unittest.TestCase):
    """Focused validation tests for config finiteness, whitening guards, and SNR wording."""

    def test_nan_and_inf_in_all_numeric_config_params_rejected(self) -> None:
        numeric_fields = (
            "reference_gps",
            "duration_s",
            "highpass_hz",
            "f_lower_hz",
            "f_upper_hz",
            "psd_seg_len_s",
            "psd_seg_stride_s",
            "psd_max_filter_s",
            "strain_crop_s",
            "snr_crop_s",
            "mass1_solar",
            "mass2_solar",
            "spin1z",
            "spin2z",
            "event_search_window_s",
            "timing_tolerance_s",
        )
        for field in numeric_fields:
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=bad_val):
                    cfg = rg.AnalysisConfig(**{field: bad_val})
                    with self.assertRaises(rg.PipelineError):
                        rg.validate_config(cfg)

    def test_boolean_and_invalid_int_config_fields_rejected(self) -> None:
        for bad_sr in (True, False, 0, -4096, 4096.0):
            with self.subTest(sample_rate=bad_sr):
                with self.assertRaises(rg.DataValidationError):
                    rg.validate_config(rg.AnalysisConfig(sample_rate=bad_sr))  # type: ignore[arg-type]
        for bad_order in (True, False, 0, -512, 512.0):
            with self.subTest(highpass_order=bad_order):
                with self.assertRaises(rg.ConditioningError):
                    rg.validate_config(rg.AnalysisConfig(highpass_order=bad_order))  # type: ignore[arg-type]

    def test_frequency_ordering_and_nyquist_strict_violations_rejected(self) -> None:
        bad_configs = (
            dict(sample_rate=2048, f_upper_hz=1024.0),  # f_upper == Nyquist
            dict(sample_rate=2048, f_upper_hz=1200.0),  # f_upper > Nyquist
            dict(f_lower_hz=100.0, f_upper_hz=100.0),   # f_lower == f_upper
            dict(f_lower_hz=120.0, f_upper_hz=80.0),    # f_lower > f_upper
            dict(highpass_hz=20.0, f_lower_hz=20.0),    # highpass == f_lower
            dict(highpass_hz=0.0),                      # zero highpass
            dict(snr_crop_s=0.0),                       # zero snr crop
            dict(strain_crop_s=0.0),                    # zero strain crop
        )
        for kwargs in bad_configs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(rg.ConditioningError):
                    rg.validate_config(rg.AnalysisConfig(**kwargs))

    def _valid_whitening_inputs(self, n: int = 1024, fs: int = 256) -> dict:
        dt = 1.0 / fs
        freqs = np.fft.rfftfreq(n, d=dt)
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=n)
        strain_f = np.fft.rfft(x) * dt
        psd = np.full_like(freqs, 2.0 * dt)
        return dict(
            strain_f=strain_f,
            freqs=freqs,
            psd_vals=psd,
            delta_t=dt,
            n_samples=n,
            f_lower_hz=10.0,
            f_upper_hz=80.0,
            taper_hz=2.0,
        )

    def test_whitening_invalid_dimensions_rejected(self) -> None:
        base = self._valid_whitening_inputs()
        for key in ("strain_f", "freqs", "psd_vals"):
            bad = dict(base)
            bad[key] = base[key].reshape(1, -1)
            with self.subTest(key=key):
                with self.assertRaises(rg.ConditioningError):
                    rg.compute_whitened_array_numpy(**bad)

    def test_whitening_psd_shape_and_rfft_bin_count_mismatch_rejected(self) -> None:
        base = self._valid_whitening_inputs()
        for key in ("strain_f", "freqs", "psd_vals"):
            bad = dict(base)
            bad[key] = base[key][:-1]
            with self.subTest(key=key):
                with self.assertRaises(rg.ConditioningError):
                    rg.compute_whitened_array_numpy(**bad)

    def test_whitening_invalid_psd_and_freq_values_rejected(self) -> None:
        base = self._valid_whitening_inputs()
        for bad_val in (0.0, -1.0, float("nan"), float("inf")):
            bad_psd = base["psd_vals"].copy()
            bad_psd[100] = bad_val
            with self.subTest(psd_val=bad_val):
                with self.assertRaises(rg.ConditioningError):
                    rg.compute_whitened_array_numpy(**{**base, "psd_vals": bad_psd})

        bad_freqs_nan = base["freqs"].copy()
        bad_freqs_nan[10] = float("nan")
        with self.assertRaises(rg.ConditioningError):
            rg.compute_whitened_array_numpy(**{**base, "freqs": bad_freqs_nan})

        bad_freqs_order = base["freqs"].copy()
        bad_freqs_order[20] = bad_freqs_order[19]
        with self.assertRaises(rg.ConditioningError):
            rg.compute_whitened_array_numpy(**{**base, "freqs": bad_freqs_order})

        bad_freqs_neg = base["freqs"].copy()
        bad_freqs_neg[0] = -1.0
        with self.assertRaises(rg.ConditioningError):
            rg.compute_whitened_array_numpy(**{**base, "freqs": bad_freqs_neg})

    def test_whitening_invalid_delta_t_and_n_samples_rejected(self) -> None:
        base = self._valid_whitening_inputs()
        for bad_dt in (0.0, -1.0 / 256, float("nan"), float("inf"), True):
            with self.subTest(delta_t=bad_dt):
                with self.assertRaises(rg.ConditioningError):
                    rg.compute_whitened_array_numpy(**{**base, "delta_t": bad_dt})  # type: ignore[arg-type]

        for bad_n in (0, -10, 1, True, 1024.0):
            with self.subTest(n_samples=bad_n):
                with self.assertRaises(rg.ConditioningError):
                    rg.compute_whitened_array_numpy(**{**base, "n_samples": bad_n})  # type: ignore[arg-type]

    def test_whitening_non_finite_strain_f_and_overflow_rejected(self) -> None:
        base = self._valid_whitening_inputs()
        for bad_val in (float("nan"), float("inf"), complex(1.0, float("inf"))):
            bad_sf = base["strain_f"].copy()
            bad_sf[100] = bad_val
            with self.subTest(strain_f_val=bad_val):
                with self.assertRaises(rg.ConditioningError):
                    rg.compute_whitened_array_numpy(**{**base, "strain_f": bad_sf})

        # Tiny PSD causing division overflow to Inf in whitened output
        tiny_psd = np.full_like(base["psd_vals"], 1e-320)
        huge_sf = np.full_like(base["strain_f"], 1e200)
        with self.assertRaises(rg.ConditioningError):
            rg.compute_whitened_array_numpy(**{**base, "strain_f": huge_sf, "psd_vals": tiny_psd})


class TestMassFrameConversion(unittest.TestCase):
    """Tests for explicit source-frame to detector-frame mass conversion."""

    def test_source_to_detector_conversion_gw150914_illustrative(self) -> None:
        m1_det, m2_det = rg.convert_source_to_detector_masses(36.0, 29.0, 0.09)
        self.assertAlmostEqual(m1_det, 39.24, places=10)
        self.assertAlmostEqual(m2_det, 31.61, places=10)

    def test_zero_redshift_preserves_masses(self) -> None:
        m1_det, m2_det = rg.convert_source_to_detector_masses(36.0, 29.0, 0.0)
        self.assertAlmostEqual(m1_det, 36.0, places=12)
        self.assertAlmostEqual(m2_det, 29.0, places=12)

    def test_negative_and_zero_masses_rejected(self) -> None:
        for m1, m2 in ((-36.0, 29.0), (36.0, -29.0), (0.0, 29.0), (36.0, 0.0)):
            with self.subTest(m1=m1, m2=m2):
                with self.assertRaises(rg.WaveformError):
                    rg.convert_source_to_detector_masses(m1, m2, 0.09)

    def test_invalid_redshift_rejected(self) -> None:
        for bad_z in (-0.01, -1.0, True, False, "0.09"):
            with self.subTest(redshift=bad_z):
                with self.assertRaises(rg.WaveformError):
                    rg.convert_source_to_detector_masses(36.0, 29.0, bad_z)  # type: ignore[arg-type]

    def test_nan_and_inf_mass_and_redshift_rejected(self) -> None:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad_val):
                with self.assertRaises(rg.WaveformError):
                    rg.convert_source_to_detector_masses(bad_val, 29.0, 0.09)
                with self.assertRaises(rg.WaveformError):
                    rg.convert_source_to_detector_masses(36.0, bad_val, 0.09)
                with self.assertRaises(rg.WaveformError):
                    rg.convert_source_to_detector_masses(36.0, 29.0, bad_val)

    def test_baseline_unspecified_frame_not_retroactively_labeled(self) -> None:
        cfg = rg.parse_args([])
        info = rg.resolve_template_masses(cfg)
        self.assertEqual(cfg.mass_frame, "unspecified")
        self.assertIsNone(cfg.redshift)
        self.assertIsNone(info["source_mass1_solar"])
        self.assertIsNone(info["detector_mass1_solar"])
        self.assertAlmostEqual(info["template_mass1_solar"], 36.0, places=12)
        self.assertAlmostEqual(info["template_mass2_solar"], 29.0, places=12)
        self.assertEqual(cfg.output_dir, str(rg.DEFAULT_OUTPUT_DIR))

    def test_source_frame_cli_defaults_to_separate_output_dir(self) -> None:
        cfg = rg.parse_args(["--mass-frame", "source", "--redshift", "0.09"])
        rg.validate_config(cfg)
        info = rg.resolve_template_masses(cfg)
        self.assertEqual(info["mass_frame"], "source")
        self.assertEqual(info["conversion_formula"], "m_detector = m_source * (1 + z)")
        self.assertAlmostEqual(info["source_mass1_solar"], 36.0, places=12)
        self.assertAlmostEqual(info["source_mass2_solar"], 29.0, places=12)
        self.assertAlmostEqual(info["assumed_redshift"], 0.09, places=12)
        self.assertAlmostEqual(info["detector_mass1_solar"], 39.24, places=10)
        self.assertAlmostEqual(info["detector_mass2_solar"], 31.61, places=10)
        self.assertEqual(cfg.output_dir, str(rg.DEFAULT_DETECTOR_FRAME_OUTPUT_DIR))
        self.assertNotEqual(cfg.output_dir, str(rg.DEFAULT_OUTPUT_DIR))

    def test_redshift_validation_against_mass_frame(self) -> None:
        with self.assertRaises(rg.WaveformError):
            rg.validate_config(rg.AnalysisConfig(mass_frame="source", redshift=None))
        with self.assertRaises(rg.WaveformError):
            rg.validate_config(rg.AnalysisConfig(mass_frame="unspecified", redshift=0.09))
        with self.assertRaises(rg.WaveformError):
            rg.validate_config(rg.AnalysisConfig(mass_frame="detector", redshift=0.09))
        with self.assertRaises(rg.WaveformError):
            rg.validate_config(rg.AnalysisConfig(mass_frame="invalid"))  # type: ignore[arg-type]

    def test_report_and_results_include_mass_frame_metadata(self) -> None:
        cfg = rg.parse_args(["--mass-frame", "source", "--redshift", "0.09"])
        rec = rg.DetectorRecord(
            detector="H1",
            source_url="local://synthetic",
            local_path="synthetic.hdf5",
            sha256="0" * 64,
            file_size_bytes=1,
            acquired_at_utc="2026-01-01T00:00:00+00:00",
            from_cache=True,
            file_gps_start=cfg.gps_start,
            file_duration_s=cfg.duration_s,
            file_sample_rate_hz=4096.0,
            requested_gps_start=cfg.gps_start,
            requested_gps_end=cfg.gps_end,
            slice_gps_start=cfg.gps_start,
            slice_gps_end=cfg.gps_end,
            grid_snap_offset_s=0.0,
            utc_start="2015-09-14T09:50:00",
            raw_strain=np.zeros(16),
            sample_rate_hz=4096.0,
            delta_t_s=1.0 / 4096.0,
            dq_summary={"present": False},
            validation_stats={},
        )
        analyses = {
            det: rg.DetectorAnalysis(
                detector=det,
                record=rec,
                conditioned_strain=None,
                whitened_times=np.zeros(1),
                whitened_strain=np.zeros(1),
                psd_freqs=np.array([20.0, 100.0]),
                psd_values=np.array([1e-46, 1e-46]),
                snr_times=np.array([cfg.reference_gps]),
                snr_abs=np.array([1.0]),
                global_complex_snr_peak=complex(1.0, 0.0),
                event_window_complex_snr_peak=complex(1.0, 0.0),
                peak_gps=cfg.reference_gps,
                peak_snr=1.0,
                peak_rel_to_ref_s=0.0,
                event_window_peak_gps=cfg.reference_gps,
                event_window_peak_snr=1.0,
                event_window_rel_to_ref_s=0.0,
                global_peak_matches_event_window=True,
                template_duration_s=0.8,
                template_start_time_s=-0.6,
                template_peak_offset_ms=0.0,
                snr_crop_applied_s=4.0,
            )
            for det in ("H1", "L1")
        }
        timing = rg.evaluate_detector_timing(cfg.reference_gps, cfg.reference_gps, cfg.reference_gps)
        results = rg.build_results_payload(analyses, timing, cfg, [])
        metadata = rg.build_metadata_payload(analyses, cfg)
        report = rg.render_recovery_report(results, metadata)

        tpl = results["template"]
        self.assertEqual(tpl["mass_frame"], "source")
        self.assertAlmostEqual(tpl["source_mass1_solar"], 36.0)
        self.assertAlmostEqual(tpl["source_mass2_solar"], 29.0)
        self.assertAlmostEqual(tpl["assumed_redshift"], 0.09)
        self.assertAlmostEqual(tpl["detector_mass1_solar"], 39.24)
        self.assertAlmostEqual(tpl["detector_mass2_solar"], 31.61)
        self.assertEqual(tpl["conversion_formula"], "m_detector = m_source * (1 + z)")
        self.assertIn("mass_conversion", metadata)
        self.assertIn("39.24", report)
        self.assertIn("31.61", report)
        self.assertIn("m_detector = m_source * (1 + z)", report)
        self.assertIn("illustrative assumption", report)


if __name__ == "__main__":
    unittest.main()
