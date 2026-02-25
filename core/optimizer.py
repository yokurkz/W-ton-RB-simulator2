"""Dual-Ttar optimization: fit Db1 with D1 and Dr1 with (D2-D1) simultaneously."""

import logging
from itertools import product

import numpy as np
from scipy.optimize import minimize, differential_evolution

from core.model import calc_D_vectorized

logger = logging.getLogger(__name__)

_FALLBACK_BOUNDS = {
    "Ca": (1, 100),
    "Cb": (1, 10),
    "Ttar1": (1, 300),
    "Ttar2": (1, 300),
    "a": (1, 100),
    "u": (1, 10),
    "Ch": (1, 1000000),
    "vmin": (63, 1000),
}

INITIAL_GUESSES = [
    {"Ca": 1, "Cb": 1, "Ttar1": 5, "Ttar2": 10, "a": 10, "u": 1, "Ch": 100, "vmin": 63},
    {"Ca": 5, "Cb": 1, "Ttar1": 1, "Ttar2": 5, "a": 5, "u": 2, "Ch": 1000, "vmin": 100},
    {"Ca": 10, "Cb": 2, "Ttar1": 10, "Ttar2": 20, "a": 1, "u": 1, "Ch": 10000, "vmin": 200},
    {"Ca": 1, "Cb": 1, "Ttar1": 25, "Ttar2": 50, "a": 20, "u": 1, "Ch": 500, "vmin": 63},
    {"Ca": 2, "Cb": 1, "Ttar1": 1, "Ttar2": 3, "a": 50, "u": 1, "Ch": 5000, "vmin": 150},
    {"Ca": 20, "Cb": 5, "Ttar1": 50, "Ttar2": 100, "a": 1, "u": 5, "Ch": 50000, "vmin": 500},
]

N_RANDOM_STARTS = 10


def _compute_r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute R² statistic."""
    mask = np.isfinite(predicted) & np.isfinite(actual)
    if mask.sum() < 2:
        return -np.inf
    a = actual[mask]
    p = predicted[mask]
    ss_res = np.sum((a - p) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    if ss_tot < 1e-15:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _get_bounds(name: str, param_fix: dict) -> tuple[float, float]:
    """Get bounds for a parameter from param_fix, falling back to _FALLBACK_BOUNDS."""
    pf = param_fix.get(name, {})
    lo = pf.get("lower")
    hi = pf.get("upper")
    if lo is not None and hi is not None:
        return (float(lo), float(hi))
    return _FALLBACK_BOUNDS.get(name, (1, 1000))


def _bounds_penalty(x, bounds):
    """Quadratic penalty for out-of-bounds parameters (for Nelder-Mead)."""
    penalty = 0.0
    for val, (lo, hi) in zip(x, bounds):
        if val < lo:
            penalty += (lo - val) ** 2 * 1e8
        elif val > hi:
            penalty += (val - hi) ** 2 * 1e8
    return penalty


def _snap_to_integers(objective, x_continuous, bounds):
    """Exhaustively search integer neighbors of the continuous solution."""
    candidates_per_param = []
    for val, (lo, hi) in zip(x_continuous, bounds):
        center = int(np.round(val))
        lo_int = int(np.ceil(lo))
        hi_int = int(np.floor(hi))
        cands = sorted(set(
            max(lo_int, min(hi_int, c))
            for c in [center - 1, center, center + 1]
        ))
        candidates_per_param.append(cands)

    best_x, best_fun = None, np.inf
    for combo in product(*candidates_per_param):
        x = np.array(combo, dtype=float)
        fun = objective(x)
        if fun < best_fun:
            best_fun = fun
            best_x = x
    return best_x, best_fun


def _random_initial(bounds: list[tuple], rng: np.random.Generator) -> list[float]:
    """Generate random initial values within bounds."""
    x0 = []
    for lo, hi in bounds:
        if lo > 0:
            x0.append(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            x0.append(rng.uniform(lo, hi))
    return x0


def _multi_start_minimize(
    objective,
    opt_names: list[str],
    bounds: list[tuple],
    use_de: bool = True,
) -> object:
    """Multi-start optimization: fixed initial points + random + DE + L-BFGS-B polish."""
    best_result = None
    best_fun = np.inf

    def bounded_objective(x):
        return objective(x) + _bounds_penalty(x, bounds)

    # Fixed initial guesses
    for guess in INITIAL_GUESSES:
        x0 = [guess.get(name, (b[0] + b[1]) / 2)
               for name, b in zip(opt_names, bounds)]
        x0 = [max(b[0], min(b[1], v)) for v, b in zip(x0, bounds)]
        try:
            res = minimize(bounded_objective, x0, method="Nelder-Mead",
                           options={"maxiter": 30000, "xatol": 1e-12, "fatol": 1e-12})
            res.fun = objective(res.x)
            if res.fun < best_fun:
                best_fun = res.fun
                best_result = res
        except Exception:
            pass

    # Random restarts
    rng = np.random.default_rng(42)
    for _ in range(N_RANDOM_STARTS):
        x0 = _random_initial(bounds, rng)
        x0 = [max(b[0], min(b[1], v)) for v, b in zip(x0, bounds)]
        try:
            res = minimize(bounded_objective, x0, method="Nelder-Mead",
                           options={"maxiter": 30000, "xatol": 1e-12, "fatol": 1e-12})
            res.fun = objective(res.x)
            if res.fun < best_fun:
                best_fun = res.fun
                best_result = res
        except Exception:
            pass

    # Differential evolution
    if use_de:
        try:
            res_de = differential_evolution(
                objective, bounds,
                maxiter=1000, seed=42, tol=1e-12,
                mutation=(0.5, 1.5), recombination=0.9,
                popsize=20,
            )
            if res_de.fun < best_fun:
                best_fun = res_de.fun
                best_result = res_de
        except Exception:
            pass

    # Polish with L-BFGS-B
    if best_result is not None:
        try:
            res_polish = minimize(
                objective, best_result.x, method="L-BFGS-B",
                bounds=bounds, options={"maxiter": 50000},
            )
            if res_polish.fun < best_fun:
                best_result = res_polish
        except Exception:
            pass

    return best_result


def optimize_dual_ttar(
    mecha_data: dict[str, dict],
    param_fix: dict,
    multiplier: float = 1.0,
) -> dict:
    """
    Dual-Ttar optimization: shared Ca,Cb,a,Ch,vmin + Ttar1,Ttar2 + per-mecha u.

    mecha_data: {"TYP": data_dict, "ツブレ": data_dict, "カスレ": data_dict}
        Each data_dict has keys: ton, Whm, Tenv, Db1, Dr1, vp
    param_fix: parameter fix settings
    multiplier: quality multiplier for digit alignment

    Returns dict with all optimized params, R² values, and per-mecha arrays.
    """
    logger.info("Starting dual-Ttar optimization (%d mecha states)", len(mecha_data))

    mecha_names = list(mecha_data.keys())

    # Precompute per-mecha arrays with multiplier
    mecha_arrays = {}
    for mname, data in mecha_data.items():
        mecha_arrays[mname] = {
            "ton": data["ton"],
            "Whm": data["Whm"],
            "Tenv": data["Tenv"],
            "vp": data["vp"],
            "Db1": data["Db1"] * multiplier,
            "Dr1": data["Dr1"] * multiplier,
        }

    # Build optimization vector: shared + Ttar1 + Ttar2 + per-mecha u
    shared_names = ["Ca", "Cb", "a", "Ch", "vmin"]
    opt_names = []
    fixed_values = {}
    bounds = []

    for name in shared_names:
        pf = param_fix.get(name, {"mode": "optimize"})
        if pf["mode"] == "fixed" and pf.get("value") is not None:
            fixed_values[name] = pf["value"]
        else:
            opt_names.append(name)
            bounds.append(_get_bounds(name, param_fix))

    # Ttar1, Ttar2
    for ttar_name in ["Ttar1", "Ttar2"]:
        pf = param_fix.get(ttar_name, {"mode": "optimize"})
        if pf["mode"] == "fixed" and pf.get("value") is not None:
            fixed_values[ttar_name] = pf["value"]
        else:
            opt_names.append(ttar_name)
            bounds.append(_get_bounds(ttar_name, param_fix))

    # Per-mecha u
    u_pf = param_fix.get("u", {"mode": "optimize"})
    u_fixed = u_pf["mode"] == "fixed" and u_pf.get("value") is not None
    for mname in mecha_names:
        param_key = f"u:{mname}"
        if u_fixed:
            fixed_values[param_key] = u_pf["value"]
        else:
            opt_names.append(param_key)
            bounds.append(_get_bounds("u", param_fix))

    # Compute d_cap from Db1 and Dr1 values
    all_vals = []
    for m in mecha_arrays.values():
        all_vals.append(m["Db1"])
        all_vals.append(np.abs(m["Dr1"]))
    all_vals = np.concatenate(all_vals)
    val_max = np.max(all_vals[np.isfinite(all_vals)]) if np.any(np.isfinite(all_vals)) else 1e3
    d_cap = val_max * 10.0

    def objective(x):
        params = dict(zip(opt_names, x))
        params.update(fixed_values)
        Ca = params.get("Ca", 1)
        Cb = params.get("Cb", 1)
        Ttar1 = params.get("Ttar1", 1)
        Ttar2 = params.get("Ttar2", 1)
        a = params.get("a", 1)
        Ch = params.get("Ch", 0)
        vmin = params.get("vmin", 63)

        total = 0.0
        for mname in mecha_names:
            m = mecha_arrays[mname]
            u = params.get(f"u:{mname}", 1)
            n_pts = len(m["ton"])

            D1 = calc_D_vectorized(
                m["ton"], u, m["Whm"], m["Tenv"],
                Ca, Cb, Ttar1, a, Ch=Ch, vmin=vmin, vp=m["vp"],
            )
            D2 = calc_D_vectorized(
                m["ton"], u, m["Whm"], m["Tenv"],
                Ca, Cb, Ttar2, a, Ch=Ch, vmin=vmin, vp=m["vp"],
            )

            D1_clamped = np.where(np.isfinite(D1), np.minimum(D1, d_cap), d_cap)
            D2_clamped = np.where(np.isfinite(D2), np.minimum(D2, d_cap), d_cap)
            Dr_calc = D2_clamped - D1_clamped

            # Db1 fitting: D1 ≈ Db1
            err_b = np.sum((D1_clamped - m["Db1"]) ** 2) / n_pts
            # Dr1 fitting: (D2-D1) ≈ Dr1
            err_r = np.sum((Dr_calc - m["Dr1"]) ** 2) / n_pts

            # Penalty for infinite values
            inf1 = np.sum(~np.isfinite(D1))
            inf2 = np.sum(~np.isfinite(D2))
            total += err_b + err_r + (inf1 + inf2) * d_cap**2 / n_pts

        return total

    if not opt_names:
        # All params fixed
        int_params = dict(fixed_values)
    else:
        result_opt = _multi_start_minimize(objective, opt_names, bounds)

        if result_opt is None:
            logger.warning("Dual-Ttar optimization failed: all attempts returned None")
            fallback_x = [round((b[0] + b[1]) / 2) for b in bounds]
            int_x, _ = _snap_to_integers(objective, fallback_x, bounds)
        else:
            int_x, _ = _snap_to_integers(objective, result_opt.x, bounds)

        int_params = dict(zip(opt_names, int_x))
        int_params.update(fixed_values)

    # Enforce vmin >= 63
    if "vmin" in int_params:
        int_params["vmin"] = max(int(int_params["vmin"]), 63)

    # Extract final param values
    Ca = int(int_params.get("Ca", fixed_values.get("Ca", 1)))
    Cb = int(int_params.get("Cb", fixed_values.get("Cb", 1)))
    Ttar1 = int(int_params.get("Ttar1", fixed_values.get("Ttar1", 1)))
    Ttar2 = int(int_params.get("Ttar2", fixed_values.get("Ttar2", 1)))
    a = int(int_params.get("a", fixed_values.get("a", 1)))
    Ch = int(int_params.get("Ch", fixed_values.get("Ch", 0)))
    vmin = int(int_params.get("vmin", fixed_values.get("vmin", 63)))

    result = {
        "Ca": Ca, "Cb": Cb, "Ttar1": Ttar1, "Ttar2": Ttar2,
        "a": a, "Ch": Ch, "vmin": vmin,
    }

    # Per-mecha u and R²
    mecha_key_map = {"TYP": "u_typ", "ツブレ": "u_tsubure", "カスレ": "u_kasure"}
    r2_b_per = {}
    r2_r_per = {}
    D1_per = {}
    D2_per = {}
    Dr_calc_per = {}
    Db1_per = {}
    Dr1_per = {}
    all_b_actual, all_b_pred = [], []
    all_r_actual, all_r_pred = [], []

    for mname in mecha_names:
        m = mecha_arrays[mname]
        u_val = int(int_params.get(f"u:{mname}", fixed_values.get(f"u:{mname}", 1)))
        u_key = mecha_key_map.get(mname, f"u_{mname}")
        result[u_key] = u_val

        D1 = calc_D_vectorized(
            m["ton"], u_val, m["Whm"], m["Tenv"],
            Ca, Cb, Ttar1, a, Ch=Ch, vmin=vmin, vp=m["vp"],
        )
        D2 = calc_D_vectorized(
            m["ton"], u_val, m["Whm"], m["Tenv"],
            Ca, Cb, Ttar2, a, Ch=Ch, vmin=vmin, vp=m["vp"],
        )

        D1_clamped = np.where(np.isfinite(D1), D1, d_cap)
        D2_clamped = np.where(np.isfinite(D2), D2, d_cap)
        Dr_calc = D2_clamped - D1_clamped

        r2_b_per[mname] = _compute_r_squared(m["Db1"], D1_clamped)
        r2_r_per[mname] = _compute_r_squared(m["Dr1"], Dr_calc)

        D1_per[mname] = D1_clamped
        D2_per[mname] = D2_clamped
        Dr_calc_per[mname] = Dr_calc
        Db1_per[mname] = m["Db1"]
        Dr1_per[mname] = m["Dr1"]

        all_b_actual.append(m["Db1"])
        all_b_pred.append(D1_clamped)
        all_r_actual.append(m["Dr1"])
        all_r_pred.append(Dr_calc)

    result["r_squared_b"] = _compute_r_squared(
        np.concatenate(all_b_actual), np.concatenate(all_b_pred)
    )
    result["r_squared_r"] = _compute_r_squared(
        np.concatenate(all_r_actual), np.concatenate(all_r_pred)
    )
    result["r_squared_b_per_mecha"] = r2_b_per
    result["r_squared_r_per_mecha"] = r2_r_per
    result["D1_per_mecha"] = D1_per
    result["D2_per_mecha"] = D2_per
    result["Dr_calc_per_mecha"] = Dr_calc_per
    result["Db1_per_mecha"] = Db1_per
    result["Dr1_per_mecha"] = Dr1_per

    logger.info(
        "Dual-Ttar optimization complete: R²_b=%.6f, R²_r=%.6f, Ttar1=%d, Ttar2=%d",
        result["r_squared_b"], result["r_squared_r"], Ttar1, Ttar2,
    )
    return result
