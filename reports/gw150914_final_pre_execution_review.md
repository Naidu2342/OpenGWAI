# OpenGWAI V2 — Final Pre-Execution Code Review (GW150914 Pipeline)

- **Repository:** `https://github.com/Naidu2342/OpenGWAI`
- **Branch:** `research/opengwai-v2`
- **Preserved Baseline Tag:** `v1-prototype`
- **Review Date (UTC):** `2026-12-27`
- **Environment:** Windows 11, Python 3.11.9 (`venv` without PyCBC, GWOSC, or Matplotlib)

> **Scientific Scope:** Recovering the known GW150914 event validates baseline pipeline execution only. It is **not** a new detection, does **not** establish statistical significance or discovery capability, and no real GW150914 SNR or GPS recovery results are claimed here.

---

## 1. Issues Identified

1. **Silent `NaN` bypass & strict Nyquist bound in `validate_config()`**
   - `highpass_hz`, `f_lower_hz`, `f_upper_hz`, `strain_crop_s`, `snr_crop_s`, `psd_seg_len_s`, `psd_seg_stride_s`, and `psd_max_filter_s` lacked explicit `math.isfinite()` checks, so `NaN` values bypassed inequality comparisons.
   - `f_upper_hz == Nyquist` was permitted (`<= nyquist`) instead of enforcing strict `f_lower < f_upper < Nyquist`.
   - `snr_crop_s <= 0` and `strain_crop_s <= 0` were not directly rejected.
   - Boolean values (`True`/`False`) pass `isinstance(x, int)` in Python and could slip past integer validation for `sample_rate` and `highpass_order`.
2. **Incomplete input validation in `compute_whitened_array_numpy()` and `validate_psd_array()`**
   - `compute_whitened_array_numpy()` did not validate `delta_t` (`finite > 0`), `n_samples` (non-boolean int `>= 2`), `f_lower_hz`/`f_upper_hz`/`taper_hz`, 1D array dimensions, exact real-FFT bin count (`n_samples // 2 + 1`), or finiteness of `strain_f`.
   - `validate_psd_array()` checked `psd_vals` finiteness but did not check `freqs` finiteness, non-negativity, or strict monotonicity (`np.diff(f_arr) > 0`).
   - Whitening mathematics (`build_bandpass_taper()`, Parseval effective-bandwidth normalization) were verified unchanged.
3. **Ambiguous network SNR terminology**
   - `build_results_payload()` stored `sqrt(rho_H1^2 + rho_L1^2)` under `"combined_quadrature_snr"` (variable `network_snr`) and `render_recovery_report()` labeled it `"Combined Quadrature SNR"` without explicitly stating it is a **non-coherent coincident-detector summary**, not a coherent network matched-filter statistic.

---

## 2. Exact Files & Functions Modified

| File | Functions / Sections | Change Summary |
| :--- | :--- | :--- |
| `scripts/recover_gw150914.py` | `_require_finite_number()`, `_require_positive_int()`, `validate_config()`, `validate_waveform_params()` | Added explicit non-boolean finiteness and positivity checks for all numeric configuration parameters; enforced `0 < highpass_hz < f_lower_hz < f_upper_hz < Nyquist` and `strain_crop_s > 0`, `snr_crop_s > 0`. |
| `scripts/recover_gw150914.py` | `validate_psd_array()`, `compute_whitened_array_numpy()` | Added 1D shape checks, exact `rfft` bin-count check (`n_samples // 2 + 1`), `delta_t`/`n_samples`/`taper_hz` validation, frequency-array finiteness/non-negativity/strict-monotonicity checks, and `strain_f` finiteness check. Whitening math unchanged. |
| `scripts/recover_gw150914.py` | `build_results_payload()`, `render_recovery_report()` | Renamed `combined_quadrature_snr` → `coincident_quadrature_snr` (`coincident_quadrature_snr_definition` added) and updated report prose to explicitly describe `sqrt(rho_H1^2 + rho_L1^2)` as a non-coherent coincident-detector quadrature SNR summary, not a coherent network matched-filter statistic. |
| `docs/gw150914_recovery_guide.md` | Outputs list | Updated `results.json` description to match non-coherent coincident-detector quadrature SNR terminology. |
| `tests/test_recover_gw150914.py` | `TestAuditedScientificAndProvenanceChecks`, `TestFinalPreExecutionValidation` | Verified updated SNR terminology and added 8 test methods covering `NaN`/`Inf`/`-Inf` across all 16 float config parameters, boolean/invalid ints, strict frequency/Nyquist ordering, zero crops, whitening dimensions, rFFT bin mismatches, invalid PSD/frequency arrays, invalid `delta_t`/`n_samples`, and non-finite/overflowing whitening inputs. |

No PyCBC matched-filter logic, GW150914 reference GPS (`1126259462.4`), template defaults (`SEOBNRv4_opt`, `m1=36.0 M☉`, `m2=29.0 M☉`, `spin1z=spin2z=0.0`), V1 files, model weights, or training data were modified. No commits or pushes were performed.

---

## 3. Actual Test Commands & Results

Executed locally on Windows (`.\venv\Scripts\python.exe`, Python 3.11.9):

| Command | Result |
| :--- | :--- |
| `.\venv\Scripts\python.exe -m py_compile scripts\recover_gw150914.py tests\test_recover_gw150914.py` | **Exit 0 (PASS)** |
| `.\venv\Scripts\python.exe -m unittest discover -s tests -v` | **Ran 58 tests in 0.346s — OK (PASS)** *(includes synthetic Parseval whitening and pure-NumPy synthetic chirp timing tests; NOT real GWOSC recovery)* |
| `.\venv\Scripts\python.exe scripts\recover_gw150914.py --help` | **Exit 0 (PASS)** |
| `git branch --show-current` | `research/opengwai-v2` |
| `git tag -l v1-prototype` | `v1-prototype` |
| `git status -s` | `?? docs/`, `?? reports/`, `?? scripts/`, `?? tests/` (V1 untouched; no commit/push) |

*Note:* `test_whitening_non_finite_strain_f_and_overflow_rejected` deliberately passes `1e200 / sqrt(1e-320)` and emits expected NumPy `RuntimeWarning`s before `compute_whitened_array_numpy()` catches the resulting non-finite output and raises `ConditioningError`.

---

## 4. Validation Stage Status

| Stage | Status | Notes |
| :--- | :---: | :--- |
| Configuration finiteness, bounds & strict Nyquist validation | **PASS** | All numeric config parameters verified via unit tests. |
| Whitening input shapes, rFFT bins, PSD & finite-output guards | **PASS** | Verified via unit tests; whitening math preserved unchanged. |
| Coincident-detector quadrature SNR terminology | **PASS** | Clarified in `results.json` payload, Markdown report, and guide. |
| Python compilation (`py_compile`) | **PASS** | Zero syntax errors. |
| Local unit & synthetic NumPy test suite | **PASS** | 58/58 passed (synthetic checks only). |
| CLI `--help` check | **PASS** | Exit code 0. |
| Git branch & `v1-prototype` safety | **PASS** | Only untracked V2 files under `docs/`, `reports/`, `scripts/`, `tests/`. |
| Live GWOSC query & HDF5 download | **PENDING** | Not executed on Windows. |
| PyCBC matched filtering (`H1` & `L1` real data) | **PENDING** | PyCBC not installed in Windows environment. |
| Matplotlib 6-figure generation | **PENDING** | Matplotlib not installed in local V1 `venv`. |
| Real GW150914 recovery validation | **PENDING** | Must be executed in Google Colab or Linux. |

---

## 5. Remaining Limitations

- **No real-data execution yet:** GWOSC data retrieval, PyCBC matched filtering, and figure rendering have not run on real H1/L1 data.
- **Approximant wheel availability:** If `SEOBNRv4_opt` is unavailable in the Colab LALSuite wheel, pass `--approximant IMRPhenomD`.
- **Single-template baseline scope:** No template bank, no χ² signal-consistency veto, no background/FAR estimation, and no statistical significance calculation (`statistical_significance_assessed: false`).
- **Fixed prior baseline masses:** Zero-spin Abbott et al. (2016) source-frame medians (`m1=36.0 M☉`, `m2=29.0 M☉`) are intentionally retained without tuning.

---

## 6. Exact Google Colab Commands for Real-Data Execution

First commit and push `scripts/`, `tests/`, `docs/`, and `reports/` on `research/opengwai-v2` (not done automatically by this review), then run in Google Colab:

```python
!git clone -b research/opengwai-v2 https://github.com/Naidu2342/OpenGWAI.git
%cd OpenGWAI
!pip install -q -r scripts/requirements_gw150914.txt
!python scripts/recover_gw150914.py
!python -m unittest discover -s tests -v
```

Fallback if `SEOBNRv4_opt` is unavailable in the installed wheel:

```python
!python scripts/recover_gw150914.py --approximant IMRPhenomD
```

To inspect generated outputs in Colab:

```python
from pathlib import Path
from IPython.display import Image, Markdown, display

out = Path("reports/gw150914_recovery")
display(Markdown((out / "recovery_report.md").read_text(encoding="utf-8")))
for img in sorted(out.glob("*.png")):
    display(Image(filename=str(img)))
```
