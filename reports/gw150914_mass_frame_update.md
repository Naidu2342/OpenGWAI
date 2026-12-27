# OpenGWAI V2 — GW150914 Mass-Frame Conversion Update

- **Repository:** `https://github.com/Naidu2342/OpenGWAI`
- **Branch:** `research/opengwai-v2`
- **Preserved Baseline Tag:** `v1-prototype`
- **Update Date (UTC):** `2026-12-27`

> **Scientific Scope:** Unit tests verify mass-conversion arithmetic, validation guards, CLI defaults, and metadata serialization only. They do **not** validate real GW150914 recovery, and no SNR values, GPS peak times, or detection claims are fabricated here. Recovering the known GW150914 event remains baseline pipeline validation, not a new discovery.

---

## 1. Summary of Changes

Implemented explicit source-frame to detector-frame mass conversion in the GW150914 recovery pipeline while preserving the original `36.0 + 29.0 M☉` baseline configuration without retroactively labeling its undocumented mass-frame convention as source-frame or detector-frame.

### Files Created / Modified
- **Modified:** `scripts/recover_gw150914.py`
  - Added constants: `DEFAULT_MASS_FRAME = "unspecified"`, `VALID_MASS_FRAMES = ("unspecified", "detector", "source")`, `MASS_CONVERSION_FORMULA = "m_detector = m_source * (1 + z)"`, `ILLUSTRATIVE_REDSHIFT = 0.09`, `DEFAULT_DETECTOR_FRAME_OUTPUT_DIR = Path("reports/gw150914_recovery_detector_frame")`.
  - Extended `AnalysisConfig` with `mass_frame: str = "unspecified"` and `redshift: float | None = None`.
  - Added `convert_source_to_detector_masses(mass1_source, mass2_source, redshift)` implementing `m_detector = m_source * (1 + z)` with strict finiteness, non-boolean, positivity, `mass1 >= mass2`, and `redshift >= 0` checks.
  - Added `resolve_template_masses(cfg)` producing full mass-frame provenance:
    - `unspecified` (default baseline): preserves `36.0 + 29.0 M☉` with `source_mass*_solar = null`, `detector_mass*_solar = null`, `assumed_redshift = null`, `conversion_formula = null`.
    - `source`: requires `redshift`, converts via `m_detector = m_source * (1 + z)`, passes converted detector-frame masses to PyCBC `get_td_waveform()`, and records both source and detector masses plus illustrative-assumption warning.
    - `detector`: marks input masses explicitly as detector-frame without redshift scaling (rejects `--redshift`).
  - Updated `validate_config()`, `generate_template()`, `analyze_detector()`, `generate_figures()`, `build_results_payload()`, `build_metadata_payload()`, `write_outputs()`, `render_recovery_report()`, and `parse_args()`.
  - Updated default `--output-dir` resolution so baseline (`unspecified`) runs default to `reports/gw150914_recovery`, while explicit `source` / `detector` runs default to `reports/gw150914_recovery_detector_frame` (preventing accidental overwrite of previous results).
  - Removed retroactive `"source-frame"` / `"detector-frame"` phrasing from the baseline description in `selection_basis` and `render_recovery_report()`.
- **Modified:** `docs/gw150914_recovery_guide.md` — Added both baseline and illustrative detector-frame comparison commands, `--mass-frame` / `--redshift` documentation, and illustrative-assumption notice.
- **Modified:** `tests/test_recover_gw150914.py` — Added `TestMassFrameConversion` (9 test methods).
- **Created:** `reports/gw150914_mass_frame_update.md` (this report).

Preserved unchanged: V1 prototype (`v1-prototype`), model weights, training data, PyCBC matched-filtering method, coincident-detector quadrature SNR terminology (`sqrt(rho_H1^2 + rho_L1^2)`, explicitly non-coherent), and GW150914 reference GPS (`1126259462.4`).

---

## 2. Mass Conversion Formulation & Illustrative Comparison

$$\mathrm{m_{detector} = m_{source} \times (1 + z)}$$

| Configuration | `--mass-frame` | Input Masses (`M☉`) | Assumed `z` | Formula | Masses Passed to PyCBC (`M☉`) | Default Output Directory |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Preserved Baseline | `unspecified` | `36.00`, `29.00` | `None` | `None` | `36.00`, `29.00` *(frame intentionally unspecified)* | `reports/gw150914_recovery` |
| Illustrative Detector-Frame Comparison | `source` | `36.00`, `29.00` | `0.09` | `m_detector = m_source * (1 + z)` | `39.24`, `31.61` | `reports/gw150914_recovery_detector_frame` |

> **Important Limitation:** The values `m1_source = 36.0 M☉`, `m2_source = 29.0 M☉`, and `z = 0.09` are **illustrative assumptions only**, **not** authoritative posterior estimates for GW150914.

Both runs share identical GWOSC data (`data/gwosc_cache`), GPS interval (`[1126259398.4, 1126259526.4]`), sample rate (`4096 Hz`), highpass FIR (`15.0 Hz`, order `512`), matched-filter band (`20.0–1024.0 Hz`), Welch PSD settings (`seg_len=4.0 s`, `stride=2.0 s`, `median`, `max_filter=4.0 s`), cropping, approximant (`SEOBNRv4_opt`), aligned spins (`0.0`, `0.0`), and search settings.

---

## 3. Outputs Updated

When executed on Linux / Google Colab, each run writes to its own directory:
- `config.json` — Includes `mass_frame`, `redshift`, and `mass_conversion` (input masses, source masses, assumed redshift, formula, converted detector-frame masses, effective template masses, and note).
- `results.json` — `template` block includes all mass-frame provenance fields alongside `approximant`, `spin1z`, `spin2z`, and `selection_basis`.
- `metadata.json` — Includes `mass_conversion` and full `configuration` snapshot.
- `recovery_report.md` — Section 2 explicitly reports mass-frame convention, input masses, source masses, assumed redshift, conversion formula, converted/effective masses, approximant, and controlled-comparison explanation.

---

## 4. Test Results (Executed Locally — Unit Tests Only)

Environment: Windows 11, `.\venv\Scripts\python.exe` (Python 3.11.9, without PyCBC / GWOSC / Matplotlib).

| Check | Command | Result |
| :--- | :--- | :--- |
| Compilation | `.\venv\Scripts\python.exe -m py_compile scripts\recover_gw150914.py tests\test_recover_gw150914.py` | **PASS (exit 0)** |
| Full unit test suite | `.\venv\Scripts\python.exe -m unittest discover -s tests -v` | **PASS — Ran 67 tests in 0.366s — OK** *(9 new mass-frame conversion tests)* |
| CLI help | `.\venv\Scripts\python.exe scripts\recover_gw150914.py --help` | **PASS (`HELP_EXIT=0`)** |
| Branch / Tag check | `git branch --show-current` / `git tag -l v1-prototype` | `research/opengwai-v2` / `v1-prototype` |
| Git status | `git status -s` | `M docs/gw150914_recovery_guide.md`, `M scripts/recover_gw150914.py`, `M tests/test_recover_gw150914.py` (plus this new report; no commit/push) |

New tests verified:
- `36.0, 29.0, z=0.09` → `39.24, 31.61`
- `z=0.0` leaves masses unchanged
- Negative and zero mass rejection
- Negative, boolean, and non-numeric redshift rejection
- `NaN`, `+Inf`, `-Inf` rejection for `mass1`, `mass2`, and `redshift`
- Baseline `unspecified` frame keeps `36 + 29 M☉` without retroactive labeling and defaults to `reports/gw150914_recovery`
- `--mass-frame source --redshift 0.09` defaults to `reports/gw150914_recovery_detector_frame` (distinct from baseline)
- `--redshift` required when `mass_frame='source'` and rejected when `mass_frame` is `unspecified` or `detector`
- `results.json`, `metadata.json`, and `recovery_report.md` payloads include all required mass-frame metadata fields

---

## 5. Remaining Limitations

- **End-to-end GWOSC / PyCBC execution is PENDING:** Not run on Windows (PyCBC/GWOSC/Matplotlib not installed in local `venv`). No real GW150914 SNR or peak GPS results are reported.
- **No search-grade validation features added:** No χ² signal-consistency veto, template bank, background estimation, or FAR calculation in this task.
- **Fixed illustrative parameters:** `36 + 29 M☉` and `z = 0.09` are illustrative assumptions, not authoritative posterior estimates.
- **Approximant fallback:** Pass `--approximant IMRPhenomD` if `SEOBNRv4_opt` is unavailable in the Colab LALSuite wheel.

---

## 6. Exact Commands to Run Both Configurations (Google Colab / Linux)

After committing and pushing `research/opengwai-v2`:

```bash
git clone -b research/opengwai-v2 https://github.com/Naidu2342/OpenGWAI.git
cd OpenGWAI
pip install -q -r scripts/requirements_gw150914.txt

# 1. Preserved baseline (36 + 29 M_sun, mass-frame unspecified)
python scripts/recover_gw150914.py \
  --output-dir reports/gw150914_recovery

# 2. Illustrative detector-frame comparison (36 + 29 M_sun source, z=0.09 -> 39.24 + 31.61 M_sun)
python scripts/recover_gw150914.py \
  --mass-frame source \
  --mass1 36.0 \
  --mass2 29.0 \
  --redshift 0.09 \
  --output-dir reports/gw150914_recovery_detector_frame

# 3. Run unit tests
python -m unittest discover -s tests -v
```

*(Both runs automatically reuse the identical downloaded GWOSC HDF5 files in `data/gwosc_cache`.)*
