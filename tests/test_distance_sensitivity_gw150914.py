"""Unit tests for scripts/run_distance_sensitivity_gw150914.py.

Verifies inverse-distance amplitude scaling, non-mutation of original noise
and reference waveforms, clean per-trial isolation, blind recovery signature
isolation, missed-injection bookkeeping, invalid-distance rejection, summary
statistics, and pilot-experiment disclaimers without requiring PyCBC.
"""

from __future__ import annotations

import csv
import inspect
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
import run_distance_sensitivity_gw150914 as ds  # noqa: E402
import run_software_injections_gw150914 as si  # noqa: E402


class TestDistanceLadderAndScaling(unittest.TestCase):
    def test_default_distance_ladder(self) -> None:
        ladder = ds.validate_distance_ladder(ds.DEFAULT_DISTANCE_LADDER_MPC)
        self.assertEqual(ladder, (200.0, 300.0, 450.0, 600.0, 800.0, 1000.0))

    def test_invalid_distances_rejected(self) -> None:
        bad_ladders = (
            (),
            (0.0,),
            (-200.0,),
            (float("nan"),),
            (float("inf"),),
            (float("-inf"),),
            (True,),
            (200.0, 200.0),
        )
        for bad in bad_ladders:
            with self.subTest(ladder=bad):
                with self.assertRaises(rg.WaveformError):
                    ds.validate_distance_ladder(bad)  # type: ignore[arg-type]

    def test_inverse_distance_amplitude_scaling_and_non_mutation(self) -> None:
        base_wf = np.array([0.0, 1.0, -2.0, 0.5, 0.0], dtype=np.float64)
        base_copy = base_wf.copy()

        w_200 = ds.scale_waveform_by_distance(base_wf, 400.0, 200.0)
        w_800 = ds.scale_waveform_by_distance(base_wf, 400.0, 800.0)

        np.testing.assert_allclose(w_200, 2.0 * base_wf)
        np.testing.assert_allclose(w_800, 0.5 * base_wf)
        np.testing.assert_allclose(w_200 / np.where(w_800 != 0, w_800, 1.0), np.where(w_800 != 0, 4.0, 0.0))
        np.testing.assert_array_equal(base_wf, base_copy)

    def test_scale_rejects_invalid_inputs(self) -> None:
        wf = np.ones(16, dtype=np.float64)
        with self.assertRaises(rg.WaveformError):
            ds.scale_waveform_by_distance(wf, 0.0, 400.0)
        with self.assertRaises(rg.WaveformError):
            ds.scale_waveform_by_distance(wf, 400.0, -10.0)
        with self.assertRaises(rg.WaveformError):
            ds.scale_waveform_by_distance(np.array([1.0, np.nan]), 400.0, 200.0)


class TestTrialIsolationAndBookkeeping(unittest.TestCase):
    def _make_record(self, det: str, epoch: float, n: int, fs: int = 1024) -> rg.DetectorRecord:
        rng = np.random.default_rng(10 if det == "H1" else 20)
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

    def test_every_trial_starts_from_clean_copy_with_no_accumulation(self) -> None:
        fs = 1024
        dt = 1.0 / fs
        n = 10 * fs
        epoch = 1126258100.0
        records = {"H1": self._make_record("H1", epoch, n, fs), "L1": self._make_record("L1", epoch, n, fs)}
        base_noise = {ifo: records[ifo].raw_strain.copy() for ifo in ("H1", "L1")}
        orig_h1 = base_noise["H1"].copy()
        orig_l1 = base_noise["L1"].copy()

        t_wf = np.arange(-0.2, 0.1, dt)
        wf_ref = 1e-21 * np.exp(-0.5 * (t_wf / 0.02) ** 2) * np.cos(2.0 * np.pi * 100.0 * t_wf)
        fam = si.InjectionConfig("inj_A", "SEOBNRv4_opt", 35.0, 25.0, 0.0, 0.0, epoch + 5.0, 400.0, 1.0, 0.2, 0.5, 0.3, 0.4, 20261227)
        fam_cache = {
            "family": fam,
            "reference_distance_mpc": 400.0,
            "waveform_start_time_s": float(t_wf[0]),
            "detectors": {
                "H1": {"fp": 0.6, "fc": -0.2, "time_delay_s": 0.003, "tc_det_gps": epoch + 5.003, "proj_ref": wf_ref, "opt_snr_ref": 10.0},
                "L1": {"fp": -0.5, "fc": 0.3, "time_delay_s": -0.004, "tc_det_gps": epoch + 4.996, "proj_ref": 0.8 * wf_ref, "opt_snr_ref": 8.0},
            },
        }

        arr_200, meta_200 = ds.build_single_trial_injection(base_noise, records, fam_cache, 200.0)
        arr_800, meta_800 = ds.build_single_trial_injection(base_noise, records, fam_cache, 800.0)

        # Original noise untouched across both trials.
        np.testing.assert_array_equal(base_noise["H1"], orig_h1)
        np.testing.assert_array_equal(base_noise["L1"], orig_l1)

        # Residual at 800 Mpc must be exactly 1/4 of residual at 200 Mpc (no accumulation!).
        res_200_h1 = arr_200["H1"] - orig_h1
        res_800_h1 = arr_800["H1"] - orig_h1
        np.testing.assert_allclose(res_200_h1, 4.0 * res_800_h1, rtol=1e-9, atol=1e-30)

        # Optimal SNR scales strictly as 1/D_L.
        self.assertAlmostEqual(meta_200["expected_opt_snr_h1"], 20.0, places=9)
        self.assertAlmostEqual(meta_800["expected_opt_snr_h1"], 5.0, places=9)
        self.assertAlmostEqual(meta_200["dt_h1_minus_l1_ms"], 7.0, places=6)
        self.assertEqual(meta_200["status"], "injected")

    def test_blind_recovery_cannot_access_injection_truth(self) -> None:
        params = set(inspect.signature(si.run_blind_recovery).parameters.keys())
        for forbidden in ("injections", "inj_meta", "injection_gps", "distance_mpc", "mass1", "mass2"):
            self.assertNotIn(forbidden, params)

    def test_missed_injections_summary_and_report_serialization(self) -> None:
        rows = [
            {
                "trial_id": "inj_A_d200Mpc",
                "family_id": "inj_A",
                "distance_mpc": 200.0,
                "status": "recovered",
                "error_type": "",
                "error_message": "",
                "inj_mass1_solar": 35.0,
                "inj_mass2_solar": 25.0,
                "inj_chirp_mass_solar": 25.7,
                "expected_opt_snr_h1": 20.0,
                "expected_opt_snr_l1": 16.0,
                "expected_opt_quad_snr": 25.61,
                "rec_h1_snr": 19.5,
                "rec_l1_snr": 15.8,
                "rec_coincident_quad_snr": 25.10,
                "gps_error_h1_ms": 0.4,
                "gps_error_l1_ms": -0.3,
                "rec_mass1_solar": 36.0,
                "rec_mass2_solar": 26.0,
                "chirp_mass_mismatch_solar": 0.9,
                "coincidence_consistent": True,
            },
            {
                "trial_id": "inj_A_d1000Mpc",
                "family_id": "inj_A",
                "distance_mpc": 1000.0,
                "status": "missed",
                "error_type": "",
                "error_message": "",
                "inj_mass1_solar": 35.0,
                "inj_mass2_solar": 25.0,
                "inj_chirp_mass_solar": 25.7,
                "expected_opt_snr_h1": 4.0,
                "expected_opt_snr_l1": 3.2,
                "expected_opt_quad_snr": 5.12,
                "rec_h1_snr": None,
                "rec_l1_snr": None,
                "rec_coincident_quad_snr": None,
                "gps_error_h1_ms": None,
                "gps_error_l1_ms": None,
                "rec_mass1_solar": None,
                "rec_mass2_solar": None,
                "chirp_mass_mismatch_solar": None,
                "coincidence_consistent": None,
            },
        ]
        summary = ds.summarize_distance_sensitivity(rows, (200.0, 1000.0))
        self.assertEqual(summary["total_trials"], 2)
        self.assertEqual(summary["recovered_count"], 1)
        self.assertEqual(summary["missed_count"], 1)
        self.assertAlmostEqual(summary["overall_recovery_fraction"], 0.5)
        self.assertFalse(summary["sensitive_volume_reported"])
        self.assertFalse(summary["horizon_range_reported"])
        self.assertEqual(summary["per_distance"][1]["missed_count"], 1)

        payload = {
            "generated_at_utc": "2026-12-27T00:00:00+00:00",
            "git_commit": "test",
            "configuration": {
                "distance_ladder_mpc": [200.0, 1000.0],
                "families": [{}],
                "gps_start": 0.0,
                "gps_end": 256.0,
                "duration_s": 256.0,
                "sample_rate": 4096,
                "approximant": "SEOBNRv4_opt",
                "seed": 20261227,
                "snr_threshold": 6.0,
                "single_det_snr_min": 3.5,
            },
            "summary": summary,
            "results": rows,
        }
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "distance_results.csv"
            ds.write_csv(rows, csv_path)
            with csv_path.open("r", encoding="utf-8") as fh:
                parsed = list(csv.DictReader(fh))
            self.assertEqual([r["status"] for r in parsed], ["recovered", "missed"])

            md = ds.render_report_md(payload)
            self.assertIn("PILOT EXPERIMENT", md)
            self.assertIn("No sensitive volume", md)
            self.assertIn("NOT a coherent network matched-filter statistic", md)
            self.assertIn("inj_A_d1000Mpc", md)


if __name__ == "__main__":
    unittest.main()
