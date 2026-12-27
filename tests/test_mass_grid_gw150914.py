"""Unit tests for scripts/run_mass_grid_gw150914.py.

Tests mass-grid generation, deduplication, m1 >= m2 enforcement, numerical
validity, failure tracking, summary analysis, and CSV/JSON/Markdown serialization
without requiring PyCBC or live GWOSC data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recover_gw150914 as rg  # noqa: E402
import run_mass_grid_gw150914 as mg  # noqa: E402


class TestMassGridGeneration(unittest.TestCase):
    def test_default_grid_counts_and_references(self) -> None:
        templates = mg.build_mass_grid(mg.DEFAULT_M1_GRID, mg.DEFAULT_M2_GRID, include_references=True)
        grid_only = [t for t in templates if t.entry_type == "grid"]
        refs_base = [t for t in templates if t.entry_type == "reference_baseline"]
        refs_conv = [t for t in templates if t.entry_type == "reference_converted"]

        self.assertEqual(len(grid_only), 25)
        self.assertEqual(len(refs_base), 1)
        self.assertEqual(len(refs_conv), 1)
        self.assertEqual(len(templates), 27)

        self.assertEqual((refs_base[0].mass1_solar, refs_base[0].mass2_solar), (36.0, 29.0))
        self.assertEqual(refs_base[0].mass_frame, "unspecified")
        self.assertEqual((refs_conv[0].mass1_solar, refs_conv[0].mass2_solar), (39.24, 31.61))
        self.assertEqual(refs_conv[0].mass_frame, "detector")

    def test_no_duplicate_combinations(self) -> None:
        templates = mg.build_mass_grid(include_references=True)
        pairs = [(round(t.mass1_solar, 6), round(t.mass2_solar, 6)) for t in templates]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_duplicate_input_grid_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            mg.build_mass_grid((36.0, 36.0), (28.0,), include_references=False)

    def test_all_templates_satisfy_m1_ge_m2(self) -> None:
        templates = mg.build_mass_grid(include_references=True)
        for t in templates:
            self.assertGreaterEqual(t.mass1_solar, t.mass2_solar)
            self.assertGreater(t.mass1_solar, 0.0)
            self.assertGreater(t.mass2_solar, 0.0)
            self.assertLessEqual(t.mass_ratio_q, 1.0)
            self.assertGreater(t.total_mass_solar, 0.0)

    def test_m1_less_than_m2_combinations_filtered_out(self) -> None:
        templates = mg.build_mass_grid((30.0, 36.0), (28.0, 34.0), include_references=False)
        pairs = {(t.mass1_solar, t.mass2_solar) for t in templates}
        self.assertEqual(pairs, {(30.0, 28.0), (36.0, 28.0), (36.0, 34.0)})

    def test_invalid_numerical_grid_values_rejected(self) -> None:
        for bad in (0.0, -36.0, float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(bad=bad):
                with self.assertRaises(rg.WaveformError):
                    mg.build_mass_grid((bad,), (26.0,), include_references=False)  # type: ignore[arg-type]
                with self.assertRaises(rg.WaveformError):
                    mg.build_mass_grid((36.0,), (bad,), include_references=False)  # type: ignore[arg-type]

    def test_empty_filtered_grid_rejected(self) -> None:
        with self.assertRaises(rg.WaveformError):
            mg.build_mass_grid((20.0,), (30.0,), include_references=False)


class TestMassGridSummaryAndSerialization(unittest.TestCase):
    def _sample_rows(self) -> list[dict]:
        return [
            {
                "template_id": "grid_m1_38.00_m2_30.00",
                "entry_type": "grid",
                "mass_frame": "detector",
                "mass1_solar": 38.0,
                "mass2_solar": 30.0,
                "total_mass_solar": 68.0,
                "mass_ratio_q": 30.0 / 38.0,
                "status": "completed",
                "error_type": "",
                "error_message": "",
                "h1_event_snr": 18.0,
                "h1_event_gps": 1126259462.42,
                "h1_minus_ref_ms": 20.0,
                "h1_global_snr": 18.0,
                "h1_global_matches_event": True,
                "l1_event_snr": 12.0,
                "l1_event_gps": 1126259462.413,
                "l1_minus_ref_ms": 13.0,
                "l1_global_snr": 12.0,
                "l1_global_matches_event": True,
                "coincident_quadrature_snr": (18.0**2 + 12.0**2) ** 0.5,
                "dt_h1_minus_l1_ms": 7.0,
                "within_physical_light_travel": True,
                "compatible_with_tolerance": True,
                "template_duration_s": 0.9,
                "template_start_time_s": -0.7,
                "template_peak_offset_ms": 0.0,
                "snr_crop_applied_s": 4.0,
                "note": "synthetic test row",
            },
            {
                "template_id": "grid_m1_40.00_m2_32.00",
                "entry_type": "grid",
                "mass_frame": "detector",
                "mass1_solar": 40.0,
                "mass2_solar": 32.0,
                "total_mass_solar": 72.0,
                "mass_ratio_q": 32.0 / 40.0,
                "status": "completed",
                "error_type": "",
                "error_message": "",
                "h1_event_snr": 17.0,
                "h1_event_gps": 1126259462.421,
                "h1_minus_ref_ms": 21.0,
                "h1_global_snr": 17.0,
                "h1_global_matches_event": True,
                "l1_event_snr": 13.0,
                "l1_event_gps": 1126259462.414,
                "l1_minus_ref_ms": 14.0,
                "l1_global_snr": 13.0,
                "l1_global_matches_event": True,
                "coincident_quadrature_snr": (17.0**2 + 13.0**2) ** 0.5,
                "dt_h1_minus_l1_ms": 7.0,
                "within_physical_light_travel": True,
                "compatible_with_tolerance": True,
                "template_duration_s": 0.85,
                "template_start_time_s": -0.65,
                "template_peak_offset_ms": 0.0,
                "snr_crop_applied_s": 4.0,
                "note": "synthetic test row",
            },
            {
                "template_id": "grid_m1_42.00_m2_34.00",
                "entry_type": "grid",
                "mass_frame": "detector",
                "mass1_solar": 42.0,
                "mass2_solar": 34.0,
                "total_mass_solar": 76.0,
                "mass_ratio_q": 34.0 / 42.0,
                "status": "failed",
                "error_type": "WaveformError",
                "error_message": "Simulated waveform failure",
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
                "note": "synthetic failed row",
            },
        ]

    def test_summary_tracks_maxima_failures_and_non_coherent_note(self) -> None:
        rows = self._sample_rows()
        summary = mg.summarize_grid_results(rows, strong_fraction=0.90)
        self.assertEqual(summary["total_attempted"], 3)
        self.assertEqual(summary["total_completed"], 2)
        self.assertEqual(summary["total_failed"], 1)
        self.assertEqual(summary["best_h1"]["template_id"], "grid_m1_38.00_m2_30.00")
        self.assertEqual(summary["best_l1"]["template_id"], "grid_m1_40.00_m2_32.00")
        self.assertEqual(len(summary["strong_dual_detector_region"]), 2)
        self.assertEqual(summary["timing_summary"]["within_physical_light_travel_count"], 2)
        self.assertIn("NOT a coherent network", summary["coincident_quadrature_snr_definition"])
        self.assertEqual(summary["failed_templates"][0]["error_type"], "WaveformError")

    def test_csv_json_and_markdown_serialization(self) -> None:
        rows = self._sample_rows()
        summary = mg.summarize_grid_results(rows)
        payload = {
            "experiment": "Test Mass Grid",
            "generated_at_utc": "2026-12-27T00:00:00+00:00",
            "git_commit": "test",
            "configuration": {
                "approximant": "SEOBNRv4_opt",
                "spin1z": 0.0,
                "spin2z": 0.0,
                "reference_gps": rg.GW150914_GPS_REF,
                "f_lower_hz": 20.0,
                "f_upper_hz": 1024.0,
            },
            "summary": summary,
            "figures": ["mass_grid_snr_heatmap.png", "mass_grid_h1_snr.png", "mass_grid_l1_snr.png"],
            "results": rows,
        }
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "mass_grid_results.csv"
            json_path = Path(tmp) / "mass_grid_results.json"
            mg.write_grid_csv(rows, csv_path)
            mg.write_grid_json(payload, json_path)

            with csv_path.open("r", encoding="utf-8") as fh:
                parsed_csv = list(csv.DictReader(fh))
            self.assertEqual(len(parsed_csv), 3)
            self.assertEqual(parsed_csv[2]["status"], "failed")

            parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json["summary"]["total_failed"], 1)

            md = mg.render_grid_summary_md(parsed_json)
            self.assertIn("Failed Combinations", md)
            self.assertIn("NOT a coherent network matched-filter statistic", md)
            self.assertIn("Bayesian parameter estimation", md)


if __name__ == "__main__":
    unittest.main()
