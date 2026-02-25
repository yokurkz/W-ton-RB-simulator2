"""Thermal model equations: D inverse calculation, ton inverse calculation."""

import numpy as np
from scipy.optimize import brentq

# Minimum denominator to avoid division by zero
MIN_DENOMINATOR = 1e-10


def compute_delta_T(D: float, a: float, Ttar: float, Tenv: float) -> float:
    """ΔT = D² × a² × 10⁻⁶ + Ttar - Tenv"""
    return D**2 * a**2 * 1e-6 + Ttar - Tenv


def compute_denominator(
    ton: float, Ca: float, Cb: float, u: float, Ch: float,
    vmin: float, vp: float,
) -> float:
    """denominator = ton × Cb + Ca × 10³ - (u × Ch × (vpmin - vmin)) / vp"""
    vpmin = max(vmin, vp)
    return ton * Cb + Ca * 1e3 - (u * Ch * (vpmin - vmin)) / vp


def compute_delta_T_from_model(
    ton: float, u: float, Whm: float, Ca: float, Cb: float,
    Ch: float, vmin: float, vp: float,
) -> float:
    """ΔT = (ton × u × Whm) / denominator"""
    denom = compute_denominator(ton, Ca, Cb, u, Ch, vmin, vp)
    if denom <= MIN_DENOMINATOR:
        return np.inf
    return (ton * u * Whm) / denom


def calc_D(
    ton: float, u: float, Whm: float, Tenv: float,
    Ca: float, Cb: float, Ttar: float, a: float,
    Ch: float = 0.0, vmin: float = 63.0, vp: float = 63.0,
) -> float:
    """
    Inverse calculation of D from the thermal model.
    D = sqrt((10⁶/a²) × (ΔT_model - Ttar + Tenv))
    """
    if abs(a) < 1e-15:
        return np.inf
    delta_T_model = compute_delta_T_from_model(ton, u, Whm, Ca, Cb, Ch, vmin, vp)
    if not np.isfinite(delta_T_model):
        return np.inf
    inner = (1e6 / a**2) * (delta_T_model - Ttar + Tenv)
    if inner < 0:
        return np.inf
    return np.sqrt(inner)


def calc_D_vectorized(
    ton: np.ndarray, u: float, Whm: np.ndarray, Tenv: np.ndarray,
    Ca: float, Cb: float, Ttar: float, a: float,
    Ch: float = 0.0, vmin: float = 63.0, vp: np.ndarray | float = 63.0,
) -> np.ndarray:
    """Vectorized D calculation for arrays of data points."""
    if abs(a) < 1e-15:
        return np.full_like(ton, np.inf, dtype=float)

    vp_arr = np.asarray(vp, dtype=float)
    vpmin = np.maximum(vmin, vp_arr)
    denom = ton * Cb + Ca * 1e3 - (u * Ch * (vpmin - vmin)) / vp_arr

    result = np.full_like(ton, np.inf, dtype=float)
    valid = denom > MIN_DENOMINATOR
    delta_T_model = np.where(valid, (ton * u * Whm) / np.where(valid, denom, 1.0), np.inf)
    inner = (1e6 / a**2) * (delta_T_model - Ttar + Tenv)
    inner_valid = valid & (inner >= 0)
    result[inner_valid] = np.sqrt(inner[inner_valid])
    return result


def solve_ton(
    D: float, Ca: float, Cb: float, Ttar: float, a: float,
    u: float, Ch: float, vmin: float, vp: float,
    Whm: float, Tenv: float,
    ton_lower: float = 1e-6, ton_upper: float = 1e6,
) -> float | None:
    """
    Solve the thermal model for ton numerically using Brent's method.
    Returns None if no solution exists.
    """
    delta_T_target = compute_delta_T(D, a, Ttar, Tenv)
    if delta_T_target <= 0:
        return None

    vpmin = max(vmin, vp)

    def equation(ton):
        denom = ton * Cb + Ca * 1e3 - (u * Ch * (vpmin - vmin)) / vp
        if denom <= MIN_DENOMINATOR:
            return 1e10
        return (ton * u * Whm) / denom - delta_T_target

    try:
        return brentq(equation, ton_lower, ton_upper)
    except ValueError:
        return None


def make_search_range(fitted_value: float, n_steps: int = 11, step_pct: float = 0.05) -> np.ndarray:
    """
    Create search range centered on fitted value.
    Range covers fitted_value ± n_steps * step_pct (same total width as before).
    Values are rounded to integers with duplicates removed.
    """
    lower = fitted_value * (1.0 - n_steps * step_pct)
    upper = fitted_value * (1.0 + n_steps * step_pct)
    lower_int = int(np.floor(lower))
    upper_int = int(np.ceil(upper))
    center_int = int(np.round(fitted_value))

    steps = np.arange(lower_int, upper_int + 1, dtype=float)

    # Ensure center is included
    if center_int not in steps:
        steps = np.sort(np.append(steps, float(center_int)))

    return steps
