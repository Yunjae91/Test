# Test

## XPS curve fitting

`xps_fitting.py` automates baseline correction and pseudo-Voigt curve fitting for
XPS spectra. Usage example:

```bash
python xps_fitting.py spectrum.csv peaks.json results.csv \
  --baseline-lambda 2e5 --baseline-p 0.0005
```

- **Input data**: CSV/TSV with headers (`binding_energy`/`energy`, `intensity`/`counts`).
- **Peak guesses**: JSON list like `[{"position": 285.0, "amplitude": 1000, "fwhm": 1.2, "eta": 0.5}]`.
- **Output**: CSV with fitted peak parameters and a JSON summary printed to stdout.
