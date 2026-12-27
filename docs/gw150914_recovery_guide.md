# OpenGWAI V2 — GW150914 Recovery Pipeline Guide

This guide covers running [`scripts/recover_gw150914.py`](../scripts/recover_gw150914.py) in **Google Colab** or a compatible Linux environment with PyCBC installed.

> **Important:** Native Windows execution of PyCBC is not supported. Use Google Colab or Linux (including WSL2/Docker).
>
> **Scientific Scope:** Recovering the known GW150914 event validates baseline pipeline operation only. It is not a new detection and does not establish sensitivity or false-alarm rates for unknown events.

## Google Colab Quick Start

Run the following cells in a fresh Colab notebook:

```python
# 1. Clone OpenGWAI on the V2 research branch
!git clone -b research/opengwai-v2 https://github.com/Naidu2342/OpenGWAI.git
%cd OpenGWAI

# 2. Install PyCBC, GWOSC, and scientific dependencies
!pip install -q -r scripts/requirements_gw150914.txt

# 3. Run the preserved baseline (36 + 29 M_sun, mass frame intentionally unspecified)
!python scripts/recover_gw150914.py --output-dir reports/gw150914_recovery

# 4. Run the illustrative detector-frame comparison (36 + 29 M_sun source, z=0.09 -> 39.24 + 31.61 M_sun)
#    Reuses the exact same cached GWOSC data, GPS window, conditioning, PSD, approximant, and search settings.
!python scripts/recover_gw150914.py \
  --mass-frame source \
  --mass1 36.0 \
  --mass2 29.0 \
  --redshift 0.09 \
  --output-dir reports/gw150914_recovery_detector_frame

# 5. Run validation unit tests
!python -m unittest discover -s tests -v
```

## Optional: Inspect Outputs in Colab

```python
from pathlib import Path
from IPython.display import Image, Markdown, display

out = Path("reports/gw150914_recovery")
display(Markdown((out / "recovery_report.md").read_text(encoding="utf-8")))

for img in sorted(out.glob("*.png")):
    display(Image(filename=str(img)))
```

## CLI Configuration Options

All analysis parameters are configurable from the command line:

```bash
python scripts/recover_gw150914.py \
  --reference-gps 1126259462.4 \
  --duration 128 \
  --sample-rate 4096 \
  --highpass-hz 15.0 \
  --highpass-order 512 \
  --f-lower 20.0 \
  --f-upper 1024.0 \
  --psd-seg-len 4.0 \
  --psd-seg-stride 2.0 \
  --psd-max-filter 4.0 \
  --psd-avg-method median \
  --approximant SEOBNRv4_opt \
  --mass1 36.0 \
  --mass2 29.0 \
  --mass-frame unspecified \
  --spin1z 0.0 \
  --spin2z 0.0 \
  --output-dir reports/gw150914_recovery \
  --cache-dir data/gwosc_cache
```

For explicit source-to-detector conversion (`m_detector = m_source * (1 + z)`), pass `--mass-frame source --redshift 0.09`. When `--output-dir` is omitted, baseline (`unspecified`) runs default to `reports/gw150914_recovery`, while explicit `source`/`detector` runs default to `reports/gw150914_recovery_detector_frame` so previous results are not overwritten.

> **Illustrative Assumption Note:** The comparison values `m1_source=36.0 M☉`, `m2_source=29.0 M☉`, and `z=0.09` (`39.24 + 31.61 M☉` detector-frame) are illustrative assumptions, **not** authoritative posterior estimates for GW150914. The original `36 + 29 M☉` baseline mass-frame convention was not documented and is intentionally kept as `unspecified`.

Use `--local-h1` and `--local-l1` with `--skip-download` for offline runs against archived GWOSC HDF5 files.

## Key Methodological Notes

- **GWOSC file selection:** `gwosc.locate.get_urls` returns all *overlapping* files (e.g., both 32 s and 4096 s releases for GW150914). The pipeline filters strictly to files whose GPS span fully covers the requested window (default `128 s`), preferring modern `GWOSC` revisions (`R2 > R1 > V2 > V1`) and the shortest covering duration.
- **Whitening scaling:** Visualization whitening uses a cosine-tapered bandpass (`[f_lower, f_upper]`) normalized by effective one-sided noise bandwidth so stationary in-band noise has `σ ≈ 1`. Matched filtering still receives the unwhitened highpassed strain plus the interpolated, inverse-spectrum-truncated Welch PSD (no double-whitening).
- **Fallback approximant:** If `SEOBNRv4_opt` is unavailable in a given LALSuite wheel, pass `--approximant IMRPhenomD`.
- **Causal timing bound:** The `±10.012 ms` light-travel bound applies to the inter-detector arrival-time difference `|t_H1 − t_L1|`, not to each detector individually relative to the reference GPS.

## Outputs (`reports/gw150914_recovery/`)

- `config.json` — Complete analysis configuration snapshot
- `results.json` — Machine-readable peak GPS times, SNRs, complex SNR peaks, coincident-detector quadrature SNR summary (non-coherent), timing differences, compatibility flags, and disclaimers
- `metadata.json` — Data source URLs, SHA-256 checksums, HDF5 metadata, DQ summary, package versions, and Git commit
- `recovery_report.md` — Formatted scientific summary and deviation discussion
- `execution.log` — Timestamped UTC execution log
- `01_original_strain.png` — Unconditioned H1 and L1 GWOSC strain
- `02_conditioned_whitened_strain.png` — Conditioned, PSD-whitened strain (full segment + event zoom)
- `03_h1_snr_timeseries.png` — H1 matched-filter `|SNR|` time series
- `04_l1_snr_timeseries.png` — L1 matched-filter `|SNR|` time series
- `05_detector_comparison.png` — Combined H1 vs L1 SNR and inter-detector arrival-time comparison
- `06_event_centered_analysis.png` — Multi-panel event-centered whitened waveform, ASD, and SNR summary
