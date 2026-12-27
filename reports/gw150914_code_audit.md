# OpenGWAI V2 — GW150914 Recovery Pipeline Scientific Code Audit

- **Branch:** `research/opengwai-v2`
- **Baseline Tag Preserved:** `v1-prototype` (`675eb80`)
- **Audit Scope:**
  - `scripts/recover_gw150914.py`
  - `tests/test_recover_gw150914.py`
  - `docs/gw150914_recovery_guide.md`
  - `scripts/requirements_gw150914.txt`
- **Audit Environment:** Windows 11, Python 3.11.9 (`venv` without PyCBC, GWOSC, or Matplotlib)

> **Important:** Passing unit tests and synthetic NumPy checks verify mathematical conventions and validation guards only. They do **not** establish real GW150914 event recovery, which requires running the pipeline against live GWOSC data with PyCBC on Google Colab or Linux.

---

## 1. Executive Summary

A line-by-line scientific and engineering review of the GW150914 recovery pipeline identified **3 critical scientific bugs**, **5 major implementation/diagnostic bugs**, and **4 minor engineering gaps** (including missing numerical/scientific unit tests). All confirmed bugs have been fixed without modifying any preserved V1 prototype files, model weights, training data, or `requirements.txt`.

The two highest-impact confirmed bugs would have directly compromised real-data execution:
1. `resolve_gwosc_hdf5_url()` preferred 32 s GWOSC files over 4096 s files without verifying coverage of the requested 128 s window — guaranteed to fail on real GWOSC queries.
2. `whiten_with_psd()` used full-band `sqrt(2 * delta_t)` scaling on a `[20, 1024] Hz` bandpassed spectrum (yielding `~0.70 σ` instead of `1.00 σ` for stationary noise) and applied a sharp brick-wall frequency cutoff.

After fixes and test expansion, `py_compile`, CLI `--help`, and **50/50** unit tests (including synthetic Parseval whitening and chirp timing-alignment tests) pass locally. End-to-end GWOSC/PyCBC execution remains **pending** on Google Colab or Linux.

---

## 2. Critical Scientific Issues (Confirmed Bugs — Fixed)

### C1. Non-covering GWOSC HDF5 file selection
- **File / Function:** `scripts/recover_gw150914.py` → `resolve_gwosc_hdf5_url()`
- **Issue:** `gwosc.locate.get_urls()` returns all files that *overlap* `[start, end]`, not necessarily files that *cover* it. For the default 128 s window around GW150914 (`[1126259398.4, 1126259526.4]`), GWOSC returns both the 32 s event file (`...1126259447-32.hdf5`) and the 4096 s file (`...1126257415-4096.hdf5`). The original `_prefer_key` ranked `32` ahead of `4096`, causing immediate failure during HDF5 coverage validation. It also did not prioritize newer `GWOSC` releases (`R2 > R1`) over legacy `LOSC` (`V1`).
- **Fix:** Added `_parse_gwosc_span()` and `select_covering_gwosc_url()` to strictly filter to URLs satisfying `file_start <= gps_start` and `file_start + file_dur >= gps_end`, preferring modern `GWOSC` releases, highest revision number (`R2 > R1 > V2 > V1`), and shortest covering duration. Raises `DataValidationError` if no single returned file covers the span.

### C2. Bandpass whitening amplitude mis-scaling & brick-wall cutoff
- **File / Function:** `scripts/recover_gw150914.py` → `whiten_with_psd()`
- **Issue:** Scaling bandpassed inverse-PSD whitened data by `sqrt(2 * delta_t)` is mathematically valid only across the full `[0, f_Nyq]` band. Verified numerically in NumPy for `[20, 1024] Hz` at `fs = 4096 Hz`: stationary unit-variance white noise scaled to `0.7005 σ` instead of `1.000 σ`. Additionally, the rectangular frequency mask introduced Gibbs ringing at filter edges.
- **Fix:** Added `build_bandpass_taper()` (smooth cosine-tapered roll-off, DC and Nyquist explicitly zeroed) and `compute_whitened_array_numpy()`, normalizing by the exact Parseval effective one-sided noise bandwidth `sqrt(sum(taper[1:-1]^2) * df)`. Confirmed numerically to produce `σ ≈ 1.00` for both white and colored Gaussian noise. Matched filtering continues to receive the unwhitened highpassed strain and interpolated/truncated Welch PSD (no double-whitening).

### C3. Global vs. event-window complex SNR mismatch
- **File / Function:** `scripts/recover_gw150914.py` → `DetectorAnalysis`, `analyze_detector()`, `build_results_payload()`
- **Issue:** `snr_complex_peak` was captured from `global_idx` while primary recovery metrics and timing comparisons used the event window (`±0.5 s`). If a louder non-Gaussian glitch occurred outside the event window, `results.json` would mix the glitch's complex SNR with the event-window peak GPS/SNR.
- **Fix:** Separated and serialized both `global_complex_snr_peak` and `event_window_complex_snr_peak` (plus `peak_phase_event_window_rad` computed via `atan2`).

---

## 3. Major Implementation Issues (Confirmed Bugs — Fixed)

### M1. Missing HDF5 duration cross-check, empty `DQmask` guard, and sub-sample grid tracking
- **File / Function:** `scripts/recover_gw150914.py` → `read_and_validate_gwosc_hdf5()`
- **Issue:**
  - `meta/Duration` was not cross-checked against `len(strain) * Xspacing` (truncated files could slip past metadata validation).
  - Empty `DQmask` slices silently evaluated `bad_seconds = 0` (`all_data_bit_set = True`), and non-1 Hz mask lengths were unchecked.
  - Because `1126259462.4` is not an exact integer multiple of `1/4096 s`, `round(...)` snaps the slice start by up to `0.5 * delta_t` (`~0.12 ms`), which was not recorded explicitly in provenance metadata.
- **Fix:** Added strict cross-check between `meta/Duration` and `n_total * delta_t_s`, exact `raw_strain.size == expected_n` assertion, `dq_arr.size == round(file_duration_s)` and `dq_slice.size > 0` checks, and explicit provenance recording of `requested_gps_start`, `requested_gps_end`, and `grid_snap_offset_s`.

### M2. Incomplete filtering-boundary and detector-list validation
- **File / Function:** `scripts/recover_gw150914.py` → `validate_config()`
- **Issue:**
  - `strain_crop_s` was not enforced to be `>= highpass_order / sample_rate` (PyCBC `highpass_fir` corrupts `order` samples per side).
  - `validate_config()` accepted single-detector tuples or `("H1", "V1")`, whereas `run_pipeline()` indexes `analyses["H1"]` and `analyses["L1"]` directly.
  - Non-positive `event_search_window_s` and negative `timing_tolerance_s` were unchecked.
- **Fix:** Added explicit validation checks for all three conditions.

### M3. Potentially misleading figure edge cropping and light-travel shading
- **File / Function:** `scripts/recover_gw150914.py` → `generate_figures()`
- **Issue:**
  - In `02_conditioned_whitened_strain.png`, `full_mask` only trimmed `strain_crop_s + 2.0 s` while the inverse-PSD whitening filter duration is `psd_max_filter_s = 4.0 s`, leaving edge transients visible.
  - In `05_detector_comparison.png`, the `±10.01 ms` band was shaded around the *reference GPS*, which could mislead readers into thinking each detector must individually lie within `±10.01 ms` of `1126259462.4`. Physically, the light-travel bound constrains the inter-detector difference `|t_H1 − t_L1| ≤ 10.012 ms`.
- **Fix:** Trimmed `02_conditioned_whitened_strain.png` using `max(cfg.psd_max_filter_s, cfg.snr_crop_s)` and anchored the `±10.012 ms` causal band in `05_detector_comparison.png` on the earlier detector's recovered peak.

### M4. Timing validation & statistical significance wording
- **File / Function:** `scripts/recover_gw150914.py` → `evaluate_detector_timing()`, `build_results_payload()`, `render_recovery_report()`
- **Issue:** Non-finite GPS times (`NaN`/`Inf`) silently returned `False` rather than raising an error, and `compatible_dual_detector_response` needed explicit separation from statistical detection claims.
- **Fix:** Added finiteness and non-negative tolerance checks in `evaluate_detector_timing()`. Added explicit flags `timing_within_physical_light_travel`, `timing_compatible_with_tolerance`, `both_global_peaks_in_event_window`, `statistical_significance_assessed: False`, and `compatibility_scope_note`.

### M5. Missing runtime diagnostic for template coalescence alignment
- **File / Function:** `scripts/recover_gw150914.py` → `generate_template()`, `analyze_detector()`
- **Issue:** `hp.cyclic_time_shift(hp.start_time)` relies on PyCBC's `t = 0` merger convention (confirmed via PyCBC documentation), but there was no runtime check confirming the shifted template peak actually sits near sample index `0`.
- **Fix:** Added circular peak-offset calculation (`template_peak_offset_ms`) recorded in `results.json` with a warning logged if `|offset| > 25 ms`.

---

## 4. Minor Engineering Issues (Fixed)

- **E1 (`render_recovery_report`):** Printed H1's `snr_crop_applied_s` for both detectors instead of reporting H1 and L1 separately. Fixed.
- **E2 (`DetectorRecord` / `metadata.json`):** Renamed `downloaded_at_utc` to `acquired_at_utc` so cached/local runs are labeled accurately alongside `from_cache`. Fixed.
- **E3 (`acquire_detector_data`, `_parse_gwosc_span`):** Used `urllib.parse.urlparse(url).path` so query parameters cannot break filename parsing. Fixed.
- **E4 (`docs/gw150914_recovery_guide.md`):** Updated with covering-file selection, whitening scaling, causal timing bound notes, and `IMRPhenomD` fallback guidance.

---

## 5. Potential Risks & Methodological Recommendations (Not Changed)

1. **Source-frame vs. detector-frame masses:** Default `mass1=36.0 M☉, mass2=29.0 M☉` (zero aligned spins) are Abbott et al. (2016) *source-frame* baseline medians. Redshifting by `(1 + z) ≈ 1.09` shifts detector-frame masses slightly upward (`~39 / 32 M☉`). Keeping the fixed prior baseline avoids tuning to maximize SNR, while slight mismatch is expected and documented.
2. **No signal-consistency veto or background estimation:** This baseline recovery pipeline does not compute χ² vetoes (e.g., Allen χ²), newSNR, template-bank maximization, or time-slide false-alarm rates (FAR). These are required before claiming candidate search capability on unknown data.
3. **`SEOBNRv4_opt` wheel availability:** Some PyCBC/LALSuite installations omit specific approximants; `--approximant IMRPhenomD` is available as an explicit CLI fallback.
4. **Software-injection validation in PyCBC:** On the first Google Colab run, consider adding a PyCBC software-injection sanity check (injecting a known `get_td_waveform` signal through the actual `highpass_fir` + `welch` + `matched_filter` chain) to verify zero residual filter-delay bias in the exact installed PyCBC version.
5. **GWOSC `DQmask` assumption:** Assumes 1 Hz `quality/simple/DQmask` with bit 0 representing valid `DATA`. If future observing runs use different quality schemas, handle explicitly with dataset-aware metadata parsing.

---

## 6. Audit of Existing Tests & New Tests Added

### Gaps Identified in Original 38 Tests
- No test for `resolve_gwosc_hdf5_url()` / `select_covering_gwosc_url()` choosing covering 4096 s over overlapping 32 s files.
- No test for HDF5 `meta/Duration` vs `len(Strain) * Xspacing` mismatch or wrong `DQmask` length.
- No test verifying sub-sample GPS snapping (`1126259462.4` @ `4096 Hz`).
- No numerical PSD/whitening variance test (which missed the `0.70 σ` scaling bug!).
- No synthetic chirp matched-filter time-alignment test verifying H1/L1 offset recovery.
- No test verifying separation of global vs. event-window complex SNR when a loud glitch exists outside the event window.
- No test for `strain_crop_s < highpass_order / sample_rate`, non-finite timing inputs, or missing H1/L1 detector checks.

### Added Tests (12 new tests in `tests/test_recover_gw150914.py`)
- `test_missing_h1_or_l1_detector_rejected`
- `test_strain_crop_shorter_than_fir_order_rejected`
- `test_invalid_search_window_and_tolerance_rejected`
- `test_select_covering_gwosc_url_skips_32s_for_128s_window`
- `test_select_covering_gwosc_url_rejects_when_none_cover`
- `test_hdf5_duration_mismatch_rejected`
- `test_hdf5_dqmask_wrong_length_rejected`
- `test_subsample_gps_grid_snap_tracked`
- `test_whitening_parseval_unit_variance_white_and_colored_noise` *(synthetic math check)*
- `test_synthetic_chirp_matched_filter_timing_alignment` *(synthetic injection check: `true_h1 = ref + 3.0 ms`, `true_l1 = ref - 4.0 ms`, `Δt = +7.0 ms`; NOT real GW150914)*
- `test_non_finite_timing_rejected`
- `test_results_payload_separates_global_and_event_complex_snr`

---

## 7. Test Results (Actually Executed)

Executed locally on Windows (`.\venv\Scripts\python.exe`, Python 3.11.9):

| Check | Command | Result |
| :--- | :--- | :--- |
| Compilation | `.\venv\Scripts\python.exe -m py_compile scripts\recover_gw150914.py tests\test_recover_gw150914.py` | **Passed** |
| Unit & synthetic suite | `.\venv\Scripts\python.exe -m unittest discover -s tests -v` | **Ran 50 tests in 0.307s — OK** |
| CLI help | `.\venv\Scripts\python.exe scripts\recover_gw150914.py --help` | **Passed (`HELP_EXIT=0`)** |
| V1 preservation | `git status -s` | Only `?? docs/`, `?? reports/`, `?? scripts/`, `?? tests/` (V1 untouched) |

---

## 8. End-to-End Validation Status

- **GWOSC live API query & HDF5 download:** **Pending** (not executed on Windows)
- **PyCBC `highpass_fir`, `welch`, `inverse_spectrum_truncation`, `get_td_waveform`, `matched_filter`:** **Pending** (PyCBC not installed on Windows)
- **Matplotlib PNG generation (6 figures):** **Pending** (Matplotlib not installed in local V1 `venv`)
- **Real GW150914 SNR / peak GPS recovery values:** **None reported** (must be generated by actual execution)

---

## 9. Recommended Next Steps

1. Commit and push `scripts/`, `tests/`, `docs/`, and `reports/gw150914_code_audit.md` on `research/opengwai-v2`.
2. Execute the recovery pipeline in Google Colab (commands in `docs/gw150914_recovery_guide.md`):
   ```bash
   !git clone -b research/opengwai-v2 https://github.com/Naidu2342/OpenGWAI.git
   %cd OpenGWAI
   !pip install -q -r scripts/requirements_gw150914.txt
   !python scripts/recover_gw150914.py
   !python -m unittest discover -s tests -v
   ```
3. Inspect `reports/gw150914_recovery/recovery_report.md`, `results.json`, `metadata.json`, and all 6 generated figures — specifically verifying:
   - Actual H1 and L1 peak GPS times and `Δt(H1 − L1)` relative to `~+6.9 ms` (Abbott et al. 2016)
   - `global_peak_matches_event_window == true` for both detectors
   - `template_peak_offset_ms` near `0 ms`
   - Whitened noise RMS near `1.0 σ` outside the merger window
   - Clean PSD/ASD shape and absence of edge ringing in `02_conditioned_whitened_strain.png`
4. Only after validating real GW150914 recovery, extend V2 toward multi-template search, χ² signal-consistency veto, and empirical background estimation.
