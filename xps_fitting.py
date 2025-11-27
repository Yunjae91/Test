"""Utilities for automating XPS curve fitting workflows.

This module offers a minimal command-line interface to read XPS data, apply
baseline correction via asymmetric least squares, fit pseudo-Voigt peaks, and
export the fitted parameters.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class PeakGuess:
    """Initial guess for a single pseudo-Voigt peak."""

    position: float
    amplitude: float
    fwhm: float
    eta: float = 0.5

    @classmethod
    def from_mapping(cls, data: Dict[str, float]) -> "PeakGuess":
        try:
            return cls(
                position=float(data["position"]),
                amplitude=float(data["amplitude"]),
                fwhm=float(data["fwhm"]),
                eta=float(data.get("eta", 0.5)),
            )
        except KeyError as exc:
            missing = ", ".join({"position", "amplitude", "fwhm"} - set(data))
            raise ValueError(f"Missing required peak keys: {missing}") from exc


def read_xps_data(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load XPS data from a text file with two numeric columns.

    The function expects a header row containing either ``binding_energy`` or
    ``energy`` for the first column and ``intensity`` or ``counts`` for the
    second column. Columns may be separated by commas, tabs, or spaces.
    """

    data = np.genfromtxt(path, names=True, delimiter=",")
    if data.dtype.names is None:
        data = np.genfromtxt(path, names=True)

    if data.dtype.names is None or len(data.dtype.names) < 2:
        raise ValueError(
            "Input file must contain at least two columns with a header line."
        )

    names = {name.lower(): name for name in data.dtype.names}
    energy_key = names.get("binding_energy") or names.get("energy")
    intensity_key = names.get("intensity") or names.get("counts")

    if not energy_key or not intensity_key:
        raise ValueError(
            "Could not find required columns (binding_energy/energy, intensity/counts)."
        )

    energy = np.asarray(data[energy_key], dtype=float)
    intensity = np.asarray(data[intensity_key], dtype=float)
    return energy, intensity


def asymmetric_least_squares(
    y: np.ndarray, lam: float = 1e5, p: float = 0.001, niter: int = 10
) -> np.ndarray:
    """Estimate a baseline using asymmetric least squares.

    Parameters follow Eilers & Boelens (2005). Higher ``lam`` produces a smoother
    baseline; ``p`` controls asymmetry between positive and negative residuals.
    """

    L = len(y)
    D = np.diff(np.eye(L), 2)
    w = np.ones(L)

    for _ in range(niter):
        W = np.diag(w)
        Z = W + lam * D.T @ D
        baseline = np.linalg.solve(Z, w * y)
        w = p * (y > baseline) + (1 - p) * (y < baseline)

    return baseline


def pseudo_voigt(x: np.ndarray, position: float, amplitude: float, fwhm: float, eta: float) -> np.ndarray:
    """Evaluate a normalized pseudo-Voigt line shape."""

    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gaussian = np.exp(-((x - position) ** 2) / (2 * sigma**2))
    lorentz = 1 / (1 + ((x - position) / (0.5 * fwhm)) ** 2)
    return amplitude * (eta * lorentz + (1 - eta) * gaussian)


def composite_model(x: np.ndarray, *params: float) -> np.ndarray:
    """Sum of pseudo-Voigt peaks. Parameters are grouped by peak."""

    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        position, amplitude, fwhm, eta = params[i : i + 4]
        y += pseudo_voigt(x, position, amplitude, fwhm, eta)
    return y


def fit_peaks(
    energy: np.ndarray,
    intensity: np.ndarray,
    guesses: Sequence[PeakGuess],
    baseline_lambda: float = 1e5,
    baseline_p: float = 0.001,
    baseline_iter: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit pseudo-Voigt peaks to baseline-corrected XPS spectra.

    Returns the baseline estimate, fitted peak-only signal, and the optimized
    parameters as a flat array ``[pos1, amp1, fwhm1, eta1, pos2, ...]``.
    """

    baseline = asymmetric_least_squares(intensity, lam=baseline_lambda, p=baseline_p, niter=baseline_iter)
    corrected = intensity - baseline

    initial_params: List[float] = []
    bounds_lower: List[float] = []
    bounds_upper: List[float] = []

    for g in guesses:
        initial_params.extend([g.position, g.amplitude, g.fwhm, g.eta])
        bounds_lower.extend([g.position - 1.0, 0.0, g.fwhm * 0.2, 0.0])
        bounds_upper.extend([g.position + 1.0, np.inf, g.fwhm * 5.0, 1.0])

    params_opt, _ = curve_fit(
        composite_model,
        energy,
        corrected,
        p0=initial_params,
        bounds=(bounds_lower, bounds_upper),
        maxfev=10000,
    )

    fitted_peaks = composite_model(energy, *params_opt)
    return baseline, fitted_peaks, params_opt


def save_parameters(path: Path, params: np.ndarray) -> None:
    """Save optimized peak parameters to a CSV file."""

    header = "peak,position,amplitude,fwhm,eta"
    rows = [header]
    for i in range(0, len(params), 4):
        peak_id = i // 4 + 1
        position, amplitude, fwhm, eta = params[i : i + 4]
        rows.append(f"{peak_id},{position:.5f},{amplitude:.5f},{fwhm:.5f},{eta:.5f}")

    path.write_text("\n".join(rows))


def parse_peak_file(path: Path) -> List[PeakGuess]:
    """Read peak guesses from a JSON file containing a list of objects."""

    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError("Peak definition file must contain a list of peaks.")
    return [PeakGuess.from_mapping(item) for item in data]


def run_cli(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Automate XPS pseudo-Voigt curve fitting.")
    parser.add_argument("data", type=Path, help="Path to the input spectrum file (CSV/TSV with headers).")
    parser.add_argument("peaks", type=Path, help="JSON file with initial peak guesses.")
    parser.add_argument("output", type=Path, help="Destination CSV file for fitted parameters.")
    parser.add_argument("--baseline-lambda", type=float, default=1e5, help="Smoothness for asymmetric least squares baseline.")
    parser.add_argument("--baseline-p", type=float, default=0.001, help="Asymmetry parameter for baseline estimation.")
    parser.add_argument("--baseline-iter", type=int, default=10, help="Number of iterations for baseline estimation.")

    args = parser.parse_args(argv)

    energy, intensity = read_xps_data(args.data)
    guesses = parse_peak_file(args.peaks)
    baseline, fitted_peaks, params = fit_peaks(
        energy,
        intensity,
        guesses,
        baseline_lambda=args.baseline_lambda,
        baseline_p=args.baseline_p,
        baseline_iter=args.baseline_iter,
    )

    save_parameters(args.output, params)

    report = {
        "baseline_lambda": args.baseline_lambda,
        "baseline_p": args.baseline_p,
        "baseline_iter": args.baseline_iter,
        "peak_count": len(guesses),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_cli()
