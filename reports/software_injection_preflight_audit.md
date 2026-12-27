# OpenGWAI V2 — Software Injection Preflight Scientific Audit

- **Repository:** `https://github.com/Naidu2342/OpenGWAI`
- **Branch:** `research/opengwai-v2`
- **Audit Date (UTC):** `2026-12-27`
- **Files Reviewed & Updated:**
  - `scripts/run_software_injections_gw150914.py`
  - `tests/test_software_injections_gw150914.py`
- **Environment:** Windows 11, Python 3.11.9 (`venv` without PyCBC, GWOSC, or Matplotlib)

> **Scope Note:** No full GWOSC experiment was executed, no commits or pushes were performed, and no previous experiments or output directories were modified.

---

## 1. Changes Implemented

### FIX 1 — Transactional Injection (`inject_signals_into_noise()`)
- Allocated per-injection temporary buffers `candidate_arrays = {ifo: injected_arrays[ifo].copy() for ifo in ("H1", "L1")}`, `candidate_meta`, and `candidate_exclusions`.
- Performed waveform generation, antenna-pattern projection (`F+`, `Fx`), Earth-center time delay, sub-sample placement, and optimal-SNR computation strictly on the temporary buffers.
- Committed `injected_arrays`, `exclusion_windows`, and `meta["status"] = "injected"` **only** after both H1 and L1 succeeded.
- On any exception in either detector, both temporary buffers are discarded, leaving the noise arrays completely uncontaminated, and the injection is recorded with `status = "failed"`, `error_type`, and `error_message`.
- **Bonus precision fix caught by audit tests:** Computed `dt_h1_minus_l1_ms` directly from `(time_delay_h1_s - time_delay_l1_s) * 1000.0` rather than subtracting two `~1.126e9 s` GPS timestamps, eliminating IEEE-754 float64 cancellation (~`3.05e-5 ms`).

### FIX 2 — Explicit Coincident Local-Peak Pairing (`run_blind_recovery()`)
- Completely removed the `scipy.ndimage.maximum_filter1d` coincidence approximation.
- Added pure-NumPy, deterministic functions:
  - `find_local_snr_peaks(times, snr_abs, min_height, min_separation_s)` — interior local maxima detection (plateau-safe `>=` left, `>` right) with greedy descending-SNR suppression.
  - `pair_coincident_peaks(h1_peaks, l1_peaks, max_dt_s, ...)` — explicit one-to-one causal pairing using independent H1 and L1 GPS timestamps, requiring `|t_H1 - t_L1| <= MAX_H1_L1_LIGHT_TRAVEL_S + timing_tolerance_s` and non-coherent `sqrt(H1_SNR^2 + L1_SNR^2) >= snr_threshold`, sorted by descending quadrature SNR so no detector peak is paired twice.
  - `cluster_coincident_triggers(triggers, cluster_window_s)` — cross-template deduplication keeping the highest non-coherent quadrature SNR trigger while preserving exact template ID, component masses, and H1/L1 peak GPS times.
- Added CLI parameters `--single-det-snr-min` (default `3.5`) and `--peak-min-separation` (default `0.010 s`).
- Diagnostic envelope arrays (`h1_env`, `l1_env`) are interpolated onto a common span strictly for plotting (`injection_recovery_plot.png`) and are never used for coincidence pairing.
- Verified `coincident_quadrature_snr` is consistently described as a **non-coherent summary, NOT a coherent network matched-filter statistic**.

### FIX 3 — Physical Geometry & Audit Unit Tests (`tests/test_software_injections_gw150914.py`)
Added `TestPreflightAuditFixes` (5 new test methods):
- `test_transactional_injection_rolls_back_both_detectors_on_l1_failure` — Forces L1 failure after H1 succeeds; verifies both arrays remain bit-for-bit identical to input noise, exclusion windows are uncommitted, `status="failed"` recorded, and a subsequent valid injection still succeeds with exact `distance`, `inclination`, `coa_phase`, antenna-pattern power `F+^2 + Fx^2 <= 1`, causal `|Δt| <= 10.012 ms`, and distinct H1/L1 residual merger GPS times.
- `test_explicit_local_peak_finding_and_one_to_one_pairing` — Verifies plateau handling, ripple suppression, rejection of unphysical `|Δt| > 15.012 ms`, and strict one-to-one peak assignment.
- `test_blind_recovery_signature_excludes_truth_parameters` — Inspects `run_blind_recovery()` signature to verify no injection truth parameters are passed.
- `test_cross_template_trigger_clustering_keeps_best_quad_snr` — Verifies deduplication across templates preserves the highest quadrature-SNR template ID and masses.
- `test_real_pycbc_detector_geometry_if_available` — Real `pycbc.detector.Detector("H1")` / `Detector("L1")` integration test checking `F+^2 + Fx^2 <= 1` and `dt_h1 - dt_l1 == h1.time_delay_from_detector(l1, ...)` (cleanly skipped on Windows without PyCBC; runs automatically in Colab/Linux).

### FIX 4 — Scientific Validation Checklist

| Check | Status | Verification |
| :--- | :---: | :--- |
| `distance` in Mpc passed to `get_td_waveform` | **PASS** | `distance=inj.distance_mpc` verified by code & mock assertion |
| `inclination` and `coa_phase` applied consistently | **PASS** | Passed directly to `get_td_waveform` and recorded in metadata |
| Injection waveform starts at correct GPS (`tc_det + hp.start_time`) | **PASS** | Verified in `place_waveform_sub_sample` and residual peak test |
| H1 & L1 use independent antenna responses & delays | **PASS** | Separate `Detector("H1")` and `Detector("L1")` calls; `dt_h1_minus_l1_ms` computed directly from relative delays |
| PSD strictly excludes injection windows | **PASS** | `ex_windows` padded by `±(4.0 + 0.510012) s` around geocenter GPS; `select_clean_psd_intervals` unit-tested |
| Recovery stage never receives injection truth params | **PASS** | Verified by `inspect.signature(run_blind_recovery)` test |
| `maximum_filter1d` removed | **PASS** | `Select-String` returned zero matches |

---

## 2. Test Results (Actually Executed)

Environment: Windows 11, `.\venv\Scripts\python.exe` (Python 3.11.9).

| Check | Command | Result |
| :--- | :--- | :--- |
| Compilation | `.\venv\Scripts\python.exe -m py_compile scripts\recover_gw150914.py scripts\run_mass_grid_gw150914.py scripts\run_software_injections_gw150914.py tests\test_recover_gw150914.py tests\test_mass_grid_gw150914.py tests\test_software_injections_gw150914.py` | **PASS (exit 0)** |
| Full unit test suite | `.\venv\Scripts\python.exe -m unittest discover -s tests -v` | **PASS — Ran 90 tests in 0.440s — OK (skipped=1)** *(1 skip: `test_real_pycbc_detector_geometry_if_available`, PyCBC not installed locally)* |
| CLI help | `.\venv\Scripts\python.exe scripts\run_software_injections_gw150914.py --help` | **PASS (`HELP_EXIT=0`)** |

---

## 3. Remaining Limitations

- **Live PyCBC / GWOSC execution pending:** `test_real_pycbc_detector_geometry_if_available` and the full injection-recovery script have **not** yet been executed in Google Colab or Linux.
- **No statistical search metrics:** Software injections do not establish false-alarm rates (FAR), χ² veto performance, or astrophysical sensitivity.
- **Detector-response approximation:** Long-wavelength rigid-arm antenna pattern and Earth-center delay model only; no calibration error or frequency-dependent response modelling.
- **Non-coherent pairing statistic:** `sqrt(H1_SNR^2 + L1_SNR^2)` is a non-coherent summary, not a coherent network matched-filter statistic.

---

## 4. Readiness Verdict

**READY FOR GOOGLE COLAB / LINUX EXECUTION** (code, transactional safety, explicit one-to-one peak pairing, numerical precision, and unit tests are verified). Real-data validation remains **PENDING** until executed with PyCBC and official GWOSC data in Colab:

```bash
python -m unittest discover -s tests -v
python scripts/run_software_injections_gw150914.py \
  --cache-dir data/gwosc_cache \
  --output-dir reports/software_injection_validation
```
