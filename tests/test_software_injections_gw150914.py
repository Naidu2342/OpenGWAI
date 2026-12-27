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


if __name__ == "__main__":
    unittest.main()
