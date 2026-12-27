"""Unit tests for scripts/run_software_injections_gw150914.py.

Validates injection configuration reproducibility, GW150914 separation,
clean-PSD interval exclusion, polarization projection, sub-sample waveform
placement, optimal SNR math, blind trigger clustering, recovery bookkeeping,
and CSV/JSON/Markdown serialization without requiring PyCBC or GWOSC data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recover_gw150914 as rg  # noqa: E402
import run_mass_grid_gw150914 as mg  # noqa: E402
import run_software_injections_gw150914 as si  # noqa: E402


class TestInjectionConfigAndPlacement(unittest.TestCase):
    def test_reproducible_generation_and_required_masses(self) -> None:
        start = si.DEFAULT_NOISE_CENTER_GPS - si.DEFAULT_DURATION_S / 2.0
        a = si.generate_injection_configs(start, si.DEFAULT_DURATION_S, seed=12345)
        b = si.generate_injection_configs(start, si.DEFAULT_DURATION_S, seed=12345)
        c = si.generate_injection_configs(start, si.DEFAULT_DURATION_S, seed=54321)

        self.assertEqual(a, b)
        self.assertNotEqual(a[0].ra_rad, c[0].ra_rad)
        self.assertEqual([(x.mass1_solar, x.mass2_solar) for x in a], [(35.0, 25.0), (40.0, 30.0), (30.0, 20.0)])
        self.assertEqual(len({x.tc_geocenter_gps for x in a}), 3)

    def test_noise_window_rejects_overlap_with_gw150914(self) -> None:
        with self.assertRaises(rg.DataValidationError):
            si.validate_noise_window_away_from_gw150914(1126259400.0, 1126259600.0)
        si.validate_noise_window_away_from_gw150914(1126258072.0, 1126258328.0)

    def test_blind_grid_excludes_exact_inj_a_and_inj_c(self) -> None:
        grid = mg.build_mass_grid(si.BLIND_M1_GRID, si.BLIND_M2_GRID, include_references=False)
        pairs = {(t.mass1_solar, t.mass2_solar) for t in grid}
        self.assertNotIn((35.0, 25.0), pairs)
        self.assertNotIn((30.0, 20.0), pairs)
        self.assertTrue(all(m1 >= m2 for m1, m2 in pairs))

    def test_clean_psd_intervals_exclude_all_injections(self) -> None:
        excl = [(100.0, 110.0), (200.0, 210.0), (205.0, 220.0)]
        clean = si.select_clean_psd_intervals(0.0, 300.0, excl, min_duration_s=4.0)
        self.assertEqual(clean, [(0.0, 100.0), (110.0, 200.0), (220.0, 300.0)])
        for cs, ce in clean:
            for es, ee in excl:
                self.assertTrue(ce <= es or cs >= ee)

    def test_polarization_projection_and_non_identical_response(self) -> None:
        hp = np.array([0.0, 1.0, -1.0, 0.0])
        hc = np.array([1.0, 0.0, 0.0, -1.0])
        h_h1 = si.project_polarizations(hp, hc, fp=0.6, fc=-0.2)
        h_l1 = si.project_polarizations(hp, hc, fp=-0.5, fc=0.4)
        self.assertFalse(np.allclose(h_h1, h_l1))
        np.testing.assert_allclose(h_h1, 0.6 * hp - 0.2 * hc)

    def test_subsample_waveform_placement_preserves_original_and_timing(self) -> None:
        fs = 1024
        dt = 1.0 / fs
        n = 4096
        epoch = 1000.0
        noise = np.zeros(n, dtype=np.float64)
        t_wf = np.arange(-0.2, 0.2, dt)
        wf = np.exp(-0.5 * (t_wf / 0.01) ** 2)
        target_gps = 1002.0 + 0.37 * dt

        injected = si.place_waveform_sub_sample(noise, epoch, dt, wf, target_gps, float(t_wf[0]))
        # Original noise must remain untouched.
        self.assertEqual(float(np.max(np.abs(noise))), 0.0)
        peak_gps = epoch + int(np.argmax(injected)) * dt
        self.assertLessEqual(abs(peak_gps - target_gps), dt)

    def test_subsample_placement_rejects_out_of_bounds(self) -> None:
        with self.assertRaises(rg.WaveformError):
            si.place_waveform_sub_sample(
                np.zeros(200), 1000.0, 1.0 / 100.0, np.ones(50), 1000.1, -0.2
            )

    def test_optimal_snr_matches_analytical_white_noise(self) -> None:
        fs = 1024
        dt = 1.0 / fs
        n = 4096
        t = (np.arange(n) - n // 2) * dt
        wf = np.exp(-0.5 * (t / 0.02) ** 2) * np.cos(2.0 * np.pi * 100.0 * t)
        sigma = 0.5
        freqs = np.fft.rfftfreq(n, d=dt)
        psd = np.full_like(freqs, 2.0 * dt * sigma**2)
        opt = si.compute_optimal_snr_numpy(wf, dt, freqs, psd, 20.0, 400.0)
        expected = float(np.sqrt(np.sum(wf**2) / sigma**2))
        self.assertAlmostEqual(opt, expected, delta=0.05 * expected)


class TestRecoveryBookkeepingAndSerialization(unittest.TestCase):
    def test_cluster_triggers_and_match_bookkeeping(self) -> None:
        times = np.array([10.0, 10.05, 10.1, 70.0, 130.0])
        quad = np.array([8.0, 14.5, 9.0, 5.2, 12.0])
        h1_s = np.array([6.0, 10.0, 7.0, 3.5, 9.0])
        l1_s = np.array([5.3, 10.5, 5.7, 3.8, 7.9])
        h1_g = times + 0.002
        l1_g = times - 0.004
        tids = ["t1", "t2", "t3", "t4", "t5"]
        m1 = np.array([36.0, 36.0, 36.0, 32.0, 28.0])
        m2 = np.array([26.0, 26.0, 26.0, 22.0, 22.0])

        triggers = si.cluster_triggers(
            times, quad, h1_s, l1_s, h1_g, l1_g, tids, m1, m2, threshold=6.0, cluster_window_s=0.25
        )
        self.assertEqual(len(triggers), 2)
        self.assertAlmostEqual(triggers[0]["trigger_mid_gps"], 10.05)

        injections = [
            {
                "injection_id": "inj_A",
                "status": "pending",
                "mass1_solar": 35.0,
                "mass2_solar": 25.0,
                "tc_geocenter_gps": 10.05,
                "tc_h1_gps": 10.052,
                "tc_l1_gps": 10.046,
                "dt_h1_minus_l1_ms": 6.0,
                "distance_mpc": 450.0,
                "ra_rad": 1.0,
                "dec_rad": 0.2,
                "inclination_rad": 0.5,
                "polarization_rad": 0.3,
                "coa_phase_rad": 0.4,
                "expected_opt_snr_h1": 10.5,
                "expected_opt_snr_l1": 10.0,
                "expected_opt_quad_snr": (10.5**2 + 10.0**2) ** 0.5,
            },
            {
                "injection_id": "inj_B",
                "status": "pending",
                "mass1_solar": 40.0,
                "mass2_solar": 30.0,
                "tc_geocenter_gps": 70.0,
                "tc_h1_gps": 70.002,
                "tc_l1_gps": 69.997,
                "dt_h1_minus_l1_ms": 5.0,
                "distance_mpc": 500.0,
                "ra_rad": 2.0,
                "dec_rad": -0.3,
                "inclination_rad": 0.7,
                "polarization_rad": 0.8,
                "coa_phase_rad": 1.1,
                "expected_opt_snr_h1": 7.0,
                "expected_opt_snr_l1": 6.0,
                "expected_opt_quad_snr": (7.0**2 + 6.0**2) ** 0.5,
            },
            {
                "injection_id": "inj_C",
                "status": "failed",
                "error_type": "WaveformError",
                "error_message": "Simulated failure",
                "mass1_solar": 30.0,
                "mass2_solar": 20.0,
                "tc_geocenter_gps": 130.0,
                "distance_mpc": 400.0,
                "ra_rad": 0.5,
                "dec_rad": 0.1,
                "inclination_rad": 0.2,
                "polarization_rad": 0.4,
                "coa_phase_rad": 0.6,
            },
        ]

        rows = si.match_recoveries_to_injections(injections, triggers, match_window_s=0.1)
        summary = si.summarize_injection_results(rows)
        self.assertEqual(summary["total_injections"], 3)
        self.assertEqual(summary["recovered_count"], 1)
        self.assertEqual(summary["missed_count"], 1)
        self.assertEqual(summary["failed_count"], 1)
        self.assertAlmostEqual(summary["recovery_rate"], 1.0 / 3.0, places=6)
        self.assertTrue(rows[0]["coincidence_consistent"])

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "injection_results.csv"
            si.write_csv(rows, csv_path)
            with csv_path.open("r", encoding="utf-8") as fh:
                parsed = list(csv.DictReader(fh))
            self.assertEqual(len(parsed), 3)
            self.assertEqual([r["status"] for r in parsed], ["recovered", "missed", "failed"])

            md = si.render_report_md(
                {
                    "generated_at_utc": "2026-12-27T00:00:00+00:00",
                    "git_commit": "test",
                    "configuration": {
                        "gps_start": 0.0,
                        "gps_end": 256.0,
                        "duration_s": 256.0,
                        "sample_rate": 4096,
                        "approximant": "SEOBNRv4_opt",
                        "seed": 1,
                        "snr_threshold": 6.0,
                        "match_window_s": 0.1,
                    },
                    "summary": summary,
                    "results": rows,
                }
            )
            self.assertIn("NOT astrophysical detections", md)
            self.assertIn("NOT a coherent network matched-filter statistic", md)
            self.assertIn("long-wavelength", md)


class TestPreflightAuditFixes(unittest.TestCase):
    """Tests for transactional injection, explicit peak pairing, and geometry."""

    def _make_record(self, det: str, epoch: float, n: int, fs: int = 4096) -> rg.DetectorRecord:
        rng = np.random.default_rng(1 if det == "H1" else 2)
        return rg.DetectorRecord(
            detector=det,
            source_url="local://synthetic",
            local_path="synthetic.hdf5",
            sha256="0" * 64,
            file_size_bytes=1,
            acquired_at_utc="2026-12-27T00:00:00+00:00",
            from_cache=True,
            file_gps_start=epoch,
            file_duration_s=n / fs,
            file_sample_rate_hz=float(fs),
            requested_gps_start=epoch,
            requested_gps_end=epoch + n / fs,
            slice_gps_start=epoch,
            slice_gps_end=epoch + n / fs,
            grid_snap_offset_s=0.0,
            utc_start="2015-09-14T09:50:00",
            raw_strain=rng.normal(0.0, 1e-23, size=n),
            sample_rate_hz=float(fs),
            delta_t_s=1.0 / fs,
            dq_summary={"present": False},
            validation_stats={},
        )

    def _make_fake_psd(self, n: int, fs: int = 4096) -> object:
        dt = 1.0 / fs
        freqs = np.fft.rfftfreq(n, d=dt)

        class FakePSD:
            sample_frequencies = freqs

            def __array__(self, dtype=None):
                arr = np.full_like(freqs, 1e-46)
                return arr.astype(dtype) if dtype is not None else arr

        return FakePSD()

    def test_transactional_injection_rolls_back_both_detectors_on_l1_failure(self) -> None:
        import logging

        fs = 4096
        dt = 1.0 / fs
        n = 40 * fs
        epoch = 1126258100.0
        records = {
            "H1": self._make_record("H1", epoch, n, fs),
            "L1": self._make_record("L1", epoch, n, fs),
        }
        orig_h1 = records["H1"].raw_strain.copy()
        orig_l1 = records["L1"].raw_strain.copy()
        clean_psds = {"H1": self._make_fake_psd(n, fs), "L1": self._make_fake_psd(n, fs)}

        class FakeWF:
            def __init__(self, arr: np.ndarray, start_time: float):
                self._arr = arr
                self.start_time = start_time

            def __array__(self, dtype=None):
                return self._arr.astype(dtype) if dtype is not None else self._arr

        captured_kwargs: list[dict] = []

        def fake_get_td_waveform(**kwargs):
            captured_kwargs.append(dict(kwargs))
            t = np.arange(-0.4, 0.1, dt)
            hp = 1e-21 * np.exp(-0.5 * (t / 0.03) ** 2) * np.cos(2.0 * np.pi * 120.0 * t)
            hc = 1e-21 * np.exp(-0.5 * (t / 0.03) ** 2) * np.sin(2.0 * np.pi * 120.0 * t)
            return FakeWF(hp, float(t[0])), FakeWF(hc, float(t[0]))

        class FakeDetector:
            def __init__(self, name: str):
                self.name = name

            def antenna_pattern(self, ra, dec, pol, t_gps):
                if self.name == "H1":
                    return (0.65, -0.25)
                return (-0.50, 0.35)

            def time_delay_from_earth_center(self, ra, dec, t_gps):
                if self.name == "H1":
                    return 0.0040
                # Force L1 to fail on inj_A (tc_geo == epoch + 10.0)
                if abs(t_gps - (epoch + 10.0)) < 1e-6:
                    raise RuntimeError("Simulated L1 geometry failure")
                return -0.0030

        injs = [
            si.InjectionConfig("inj_fail", "SEOBNRv4_opt", 35.0, 25.0, 0.0, 0.0, epoch + 10.0, 450.0, 1.0, 0.2, 0.5, 0.3, 0.4, 1),
            si.InjectionConfig("inj_ok", "SEOBNRv4_opt", 40.0, 30.0, 0.0, 0.0, epoch + 25.0, 500.0, 2.0, -0.1, 0.7, 0.8, 1.2, 1),
        ]
        cfg = rg.AnalysisConfig(reference_gps=epoch + 20.0, duration_s=40.0, sample_rate=fs)
        api = {"Detector": FakeDetector, "get_td_waveform": fake_get_td_waveform}
        logger = logging.getLogger("test_transactional")
        logger.addHandler(logging.NullHandler())

        out_arrays, meta, excl = si.inject_signals_into_noise(records, injs, cfg, api, clean_psds, logger)

        # Verify failed injection rolled back BOTH H1 and L1 around t = epoch + 10.0.
        self.assertEqual(meta[0]["status"], "failed")
        self.assertEqual(meta[0]["error_type"], "RuntimeError")
        fail_slice = slice(int(8 * fs), int(12 * fs))
        np.testing.assert_array_equal(out_arrays["H1"][fail_slice], orig_h1[fail_slice])
        np.testing.assert_array_equal(out_arrays["L1"][fail_slice], orig_l1[fail_slice])
        self.assertEqual(len(excl), 2)  # Only inj_ok's H1 and L1 exclusion windows committed.

        # Verify inj_ok succeeded, passed distance/inclination/coa_phase, and obeyed geometry.
        self.assertEqual(meta[1]["status"], "injected")
        self.assertAlmostEqual(captured_kwargs[1]["distance"], 500.0)
        self.assertAlmostEqual(captured_kwargs[1]["inclination"], 0.7)
        self.assertAlmostEqual(captured_kwargs[1]["coa_phase"], 1.2)
        self.assertAlmostEqual(meta[1]["dt_h1_minus_l1_ms"], 7.0, places=6)
        self.assertLessEqual(abs(meta[1]["dt_h1_minus_l1_ms"]), rg.MAX_H1_L1_LIGHT_TRAVEL_S * 1000.0)
        self.assertLessEqual(meta[1]["fp_h1"] ** 2 + meta[1]["fc_h1"] ** 2, 1.0)
        self.assertLessEqual(meta[1]["fp_l1"] ** 2 + meta[1]["fc_l1"] ** 2, 1.0)

        # Verify H1 and L1 residuals peak near their distinct detector merger GPS times.
        res_h1 = out_arrays["H1"] - orig_h1
        res_l1 = out_arrays["L1"] - orig_l1
        peak_h1_gps = epoch + int(np.argmax(np.abs(res_h1))) * dt
        peak_l1_gps = epoch + int(np.argmax(np.abs(res_l1))) * dt
        self.assertLessEqual(abs(peak_h1_gps - meta[1]["tc_h1_gps"]), 0.02)
        self.assertLessEqual(abs(peak_l1_gps - meta[1]["tc_l1_gps"]), 0.02)

    def test_explicit_local_peak_finding_and_one_to_one_pairing(self) -> None:
        t = np.linspace(100.0, 100.1, 1001)  # 0.1 ms spacing
        h1 = np.full_like(t, 1.0)
        l1 = np.full_like(t, 1.0)
        # H1 peak at 100.020 (SNR 10) and plateau peak at 100.060 (SNR 8)
        h1[200] = 10.0
        h1[599] = 8.0
        h1[600] = 8.0
        # L1 peak at 100.013 (SNR 9, valid dt=+7 ms with 100.020),
        # L1 ripple at 100.017 (SNR 7, within 10 ms sep so suppressed),
        # L1 distant peak at 100.095 (dt=+35 ms > 15.012 ms, must NOT pair!)
        l1[130] = 9.0
        l1[170] = 7.0
        l1[950] = 11.0

        h1_peaks = si.find_local_snr_peaks(t, h1, min_height=3.5, min_separation_s=0.010)
        l1_peaks = si.find_local_snr_peaks(t, l1, min_height=3.5, min_separation_s=0.010)
        self.assertEqual(len(h1_peaks), 2)
        self.assertEqual(len(l1_peaks), 2)

        paired = si.pair_coincident_peaks(
            h1_peaks, l1_peaks, max_dt_s=0.015012,
            template_id="tpl_a", mass1_solar=36.0, mass2_solar=26.0, min_quad_snr=6.0,
        )
        self.assertEqual(len(paired), 1)
        self.assertAlmostEqual(paired[0]["h1_gps"], 100.020, places=6)
        self.assertAlmostEqual(paired[0]["l1_gps"], 100.013, places=6)
        self.assertAlmostEqual(paired[0]["dt_h1_minus_l1_ms"], 7.0, places=4)
        self.assertAlmostEqual(paired[0]["coincident_quad_snr"], float(np.hypot(10.0, 9.0)), places=6)

        # Strict one-to-one pairing: 2 close H1 peaks, 1 L1 peak -> only 1 pair formed.
        two_h1 = [(100.000, 9.0), (100.011, 10.0)]
        one_l1 = [(100.005, 8.0)]
        one_pair = si.pair_coincident_peaks(
            two_h1, one_l1, max_dt_s=0.015012,
            template_id="tpl_b", mass1_solar=40.0, mass2_solar=30.0, min_quad_snr=6.0,
        )
        self.assertEqual(len(one_pair), 1)
        self.assertAlmostEqual(one_pair[0]["h1_gps"], 100.011, places=6)

    def test_blind_recovery_signature_excludes_truth_parameters(self) -> None:
        import inspect

        params = set(inspect.signature(si.run_blind_recovery).parameters.keys())
        for forbidden in ("injections", "inj_meta", "injection_gps", "mass1", "mass2", "tc_geocenter"):
            self.assertNotIn(forbidden, params)

    def test_cross_template_trigger_clustering_keeps_best_quad_snr(self) -> None:
        raw = [
            {"trigger_mid_gps": 50.00, "h1_gps": 50.002, "l1_gps": 49.998, "dt_h1_minus_l1_ms": 4.0, "h1_snr": 8.0, "l1_snr": 7.0, "coincident_quad_snr": 10.63, "template_id": "t1", "mass1_solar": 32.0, "mass2_solar": 26.0},
            {"trigger_mid_gps": 50.02, "h1_gps": 50.022, "l1_gps": 50.018, "dt_h1_minus_l1_ms": 4.0, "h1_snr": 10.0, "l1_snr": 9.0, "coincident_quad_snr": 13.45, "template_id": "t2", "mass1_solar": 36.0, "mass2_solar": 26.0},
            {"trigger_mid_gps": 90.00, "h1_gps": 90.003, "l1_gps": 89.997, "dt_h1_minus_l1_ms": 6.0, "h1_snr": 9.0, "l1_snr": 8.0, "coincident_quad_snr": 12.04, "template_id": "t3", "mass1_solar": 40.0, "mass2_solar": 30.0},
        ]
        clustered = si.cluster_coincident_triggers(raw, cluster_window_s=0.25)
        self.assertEqual(len(clustered), 2)
        self.assertEqual(clustered[0]["template_id"], "t2")
        self.assertEqual(clustered[1]["template_id"], "t3")

    def test_real_pycbc_detector_geometry_if_available(self) -> None:
        try:
            from pycbc.detector import Detector
        except ImportError:
            self.skipTest("PyCBC not installed in local Windows environment (runs in Colab/Linux).")

        h1 = Detector("H1")
        l1 = Detector("L1")
        ra, dec, pol, t_gps = 1.95, -1.27, 0.8, rg.GW150914_GPS_REF
        fp_h1, fc_h1 = h1.antenna_pattern(ra, dec, pol, t_gps)
        fp_l1, fc_l1 = l1.antenna_pattern(ra, dec, pol, t_gps)
        dt_h1 = float(h1.time_delay_from_earth_center(ra, dec, t_gps))
        dt_l1 = float(l1.time_delay_from_earth_center(ra, dec, t_gps))
        self.assertLessEqual(fp_h1**2 + fc_h1**2, 1.0 + 1e-9)
        self.assertLessEqual(fp_l1**2 + fc_l1**2, 1.0 + 1e-9)
        self.assertLessEqual(abs(dt_h1 - dt_l1), rg.MAX_H1_L1_LIGHT_TRAVEL_S + 1e-4)
        self.assertAlmostEqual(
            dt_h1 - dt_l1,
            float(h1.time_delay_from_detector(l1, ra, dec, t_gps)),
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
