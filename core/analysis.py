"""Analysis: Drtar computation, Dr2 peak analysis, X calculation."""

import logging

import numpy as np
from scipy.interpolate import UnivariateSpline

from core.model import calc_D_vectorized, solve_ton

logger = logging.getLogger(__name__)


def compute_drtar(
    typ_data: dict,
    fitted_params: dict,
    vp_filter: float,
    Whm_filter: float,
    multiplier: float = 1.0,
) -> dict:
    """
    Compute Drtar from TYP data filtered by vp and Whm.

    For each unique Tenv:
      1. Compute D2-D1 for each data point
      2. Find the point where D2-D1 is maximum
      3. Record D2 at that point
    Drtar = mean of D2 values across Tenv conditions.

    Returns dict with:
      - drtar: float (average D2 across Tenv conditions)
      - tenv_details: list of dicts with per-Tenv breakdown
    """
    logger.info("Computing Drtar (vp=%.1f, Whm=%.1f)", vp_filter, Whm_filter)

    ton = typ_data["ton"]
    Whm = typ_data["Whm"]
    Tenv = typ_data["Tenv"]
    vp = typ_data["vp"]

    # Filter by vp and Whm
    mask = (vp == vp_filter) & (Whm == Whm_filter)
    if mask.sum() == 0:
        logger.warning("No data for vp=%.1f, Whm=%.1f", vp_filter, Whm_filter)
        return {"drtar": None, "tenv_details": []}

    ton_f = ton[mask]
    Whm_f = Whm[mask]
    Tenv_f = Tenv[mask]
    vp_f = vp[mask]

    Ca = fitted_params["Ca"]
    Cb = fitted_params["Cb"]
    Ttar1 = fitted_params["Ttar1"]
    Ttar2 = fitted_params["Ttar2"]
    a = fitted_params["a"]
    Ch = fitted_params["Ch"]
    vmin = fitted_params["vmin"]
    u = fitted_params["u_typ"]

    D1 = calc_D_vectorized(ton_f, u, Whm_f, Tenv_f, Ca, Cb, Ttar1, a, Ch=Ch, vmin=vmin, vp=vp_f)
    D2 = calc_D_vectorized(ton_f, u, Whm_f, Tenv_f, Ca, Cb, Ttar2, a, Ch=Ch, vmin=vmin, vp=vp_f)

    D1 = np.where(np.isfinite(D1), D1, 0.0)
    D2 = np.where(np.isfinite(D2), D2, 0.0)
    Dr = D2 - D1

    # Apply multiplier (Db1/Dr1 in data already multiplied, but model outputs are in raw scale)
    # The model calc uses raw params, so D1/D2 are in raw scale
    # Drtar should be in the same scale as the model output

    unique_tenvs = sorted(np.unique(Tenv_f))
    tenv_details = []
    d2_at_max_dr = []

    for tenv_val in unique_tenvs:
        tenv_mask = Tenv_f == tenv_val
        if tenv_mask.sum() == 0:
            continue

        dr_tenv = Dr[tenv_mask]
        d2_tenv = D2[tenv_mask]
        ton_tenv = ton_f[tenv_mask]

        max_idx = np.argmax(dr_tenv)
        max_dr = dr_tenv[max_idx]
        max_d2 = d2_tenv[max_idx]
        max_ton = ton_tenv[max_idx]

        tenv_details.append({
            "Tenv": tenv_val,
            "max_Dr": max_dr,
            "D2_at_max": max_d2,
            "ton_at_max": max_ton,
        })
        d2_at_max_dr.append(max_d2)

    drtar = float(np.mean(d2_at_max_dr)) if d2_at_max_dr else None

    logger.info("Drtar = %s (from %d Tenv conditions)", drtar, len(unique_tenvs))
    return {"drtar": drtar, "tenv_details": tenv_details}


def find_dr2_peak(ton_data: np.ndarray, dr2_data: np.ndarray) -> dict:
    """
    Find the peak of ton vs Dr2 using spline smoothing.

    Returns dict with:
      - ton_peak: float (ton at Dr2 peak)
      - dr2_peak: float (Dr2 peak value)
      - ton_smooth: np.ndarray (smooth grid)
      - dr2_smooth: np.ndarray (smooth curve)
    """
    logger.info("Finding Dr2 peak (%d data points)", len(ton_data))

    if len(ton_data) < 4:
        # Not enough data for spline; use simple argmax
        idx = np.argmax(dr2_data)
        return {
            "ton_peak": float(ton_data[idx]),
            "dr2_peak": float(dr2_data[idx]),
            "ton_smooth": ton_data,
            "dr2_smooth": dr2_data,
        }

    # Sort by ton
    sort_idx = np.argsort(ton_data)
    ton_sorted = ton_data[sort_idx]
    dr2_sorted = dr2_data[sort_idx]

    # Remove duplicate ton values by averaging
    unique_tons, inv_idx = np.unique(ton_sorted, return_inverse=True)
    if len(unique_tons) < 4:
        idx = np.argmax(dr2_sorted)
        return {
            "ton_peak": float(ton_sorted[idx]),
            "dr2_peak": float(dr2_sorted[idx]),
            "ton_smooth": ton_sorted,
            "dr2_smooth": dr2_sorted,
        }

    dr2_avg = np.zeros(len(unique_tons))
    for i in range(len(unique_tons)):
        dr2_avg[i] = np.mean(dr2_sorted[inv_idx == i])

    # Fit smoothing spline
    try:
        s_factor = len(unique_tons) * np.var(dr2_avg) * 0.5
        spline = UnivariateSpline(unique_tons, dr2_avg, s=s_factor)
    except Exception:
        idx = np.argmax(dr2_avg)
        return {
            "ton_peak": float(unique_tons[idx]),
            "dr2_peak": float(dr2_avg[idx]),
            "ton_smooth": unique_tons,
            "dr2_smooth": dr2_avg,
        }

    # Evaluate on fine grid
    ton_min, ton_max = unique_tons[0], unique_tons[-1]
    ton_smooth = np.linspace(ton_min, ton_max, 500)
    dr2_smooth = spline(ton_smooth)

    peak_idx = np.argmax(dr2_smooth)
    ton_peak = float(ton_smooth[peak_idx])
    dr2_peak = float(dr2_smooth[peak_idx])

    return {
        "ton_peak": ton_peak,
        "dr2_peak": dr2_peak,
        "ton_smooth": ton_smooth,
        "dr2_smooth": dr2_smooth,
    }


def compute_x_per_tenv(
    typ_data: dict,
    fitted_params: dict,
    vp_filter: float,
    Whm_filter: float,
    dr2_col_data: np.ndarray,
    multiplier: float = 1.0,
) -> dict:
    """
    Compute X = ton_peak - ton_Drtar for each Tenv.

    Steps per Tenv:
      1. Drtar → solve_ton(Drtar, Ttar2, ...) → ton_Drtar
      2. Dr2 data → find_dr2_peak() → ton_peak
      3. X = ton_peak - ton_Drtar

    Returns dict with:
      - results: list of dicts per Tenv
      - drtar: the Drtar value used
    """
    logger.info("Computing X per Tenv (vp=%.1f, Whm=%.1f)", vp_filter, Whm_filter)

    # First compute Drtar
    drtar_result = compute_drtar(typ_data, fitted_params, vp_filter, Whm_filter, multiplier)
    drtar = drtar_result["drtar"]

    if drtar is None:
        return {"results": [], "drtar": None, "drtar_details": drtar_result["tenv_details"]}

    ton = typ_data["ton"]
    Whm = typ_data["Whm"]
    Tenv = typ_data["Tenv"]
    vp = typ_data["vp"]

    # Filter by vp and Whm
    mask = (vp == vp_filter) & (Whm == Whm_filter)
    ton_f = ton[mask]
    Tenv_f = Tenv[mask]
    vp_f = vp[mask]
    Whm_f = Whm[mask]
    dr2_f = dr2_col_data[mask]

    Ca = fitted_params["Ca"]
    Cb = fitted_params["Cb"]
    Ttar2 = fitted_params["Ttar2"]
    a = fitted_params["a"]
    Ch = fitted_params["Ch"]
    vmin = fitted_params["vmin"]
    u = fitted_params["u_typ"]

    unique_tenvs = sorted(np.unique(Tenv_f))
    results = []

    for tenv_val in unique_tenvs:
        tenv_mask = Tenv_f == tenv_val
        if tenv_mask.sum() < 2:
            continue

        ton_tenv = ton_f[tenv_mask]
        dr2_tenv = dr2_f[tenv_mask]
        whm_val = Whm_f[tenv_mask][0]

        # solve_ton for Drtar using Ttar2
        ton_drtar = solve_ton(
            D=drtar, Ca=Ca, Cb=Cb, Ttar=Ttar2, a=a,
            u=u, Ch=Ch, vmin=vmin, vp=vp_filter,
            Whm=whm_val, Tenv=tenv_val,
        )

        # Find Dr2 peak
        peak_result = find_dr2_peak(ton_tenv, dr2_tenv)
        ton_peak = peak_result["ton_peak"]

        x_val = (ton_peak - ton_drtar) if ton_drtar is not None else None

        results.append({
            "Tenv": tenv_val,
            "ton_Drtar": ton_drtar,
            "ton_peak": ton_peak,
            "dr2_peak": peak_result["dr2_peak"],
            "X": x_val,
            "ton_smooth": peak_result["ton_smooth"],
            "dr2_smooth": peak_result["dr2_smooth"],
            "ton_data": ton_tenv,
            "dr2_data": dr2_tenv,
        })

    return {
        "results": results,
        "drtar": drtar,
        "drtar_details": drtar_result["tenv_details"],
    }
