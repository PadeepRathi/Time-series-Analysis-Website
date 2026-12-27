"""Stage 3: Hit-and-Trial Parameter Search, Model Comparison & Forecasting Engine."""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX


def _calc_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    if not mask.any():
        return {"mse": float("inf"), "rmse": float("inf"), "mae": float("inf"), "mape": float("inf")}
    err = a[mask] - p[mask]
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    nz = np.abs(a[mask]) > 1e-9
    mape = float(np.mean(np.abs(err[nz] / a[mask][nz])) * 100.0) if nz.any() else 0.0
    return {
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "mape": round(mape, 4),
    }


def _future_labels(last_label: str, freq_label: str, horizon: int, n_total: int) -> list[str]:
    """Generate clean future period labels for forecast horizon."""
    import pandas as pd
    import re

    out: list[str] = []
    # Quarter pattern YYYY-Qn or Yn-Qn
    mq = re.match(r"^(Y?)(\d+)-Q([1-4])$", last_label.strip(), re.I)
    if mq:
        prefix = mq.group(1)
        y, q = int(mq.group(2)), int(mq.group(3))
        for _ in range(horizon):
            q += 1
            if q > 4:
                q = 1
                y += 1
            out.append(f"{prefix}{y}-Q{q}")
        return out

    # Pure integer year or sequential index
    if re.match(r"^\d{4}$", last_label.strip()) and freq_label == "Annual":
        y0 = int(last_label.strip())
        return [str(y0 + i) for i in range(1, horizon + 1)]

    if re.match(r"^t=(\d+)$", last_label.strip()):
        t0 = int(last_label.strip()[2:])
        return [f"t={t0 + i}" for i in range(1, horizon + 1)]

    if re.match(r"^\d+$", last_label.strip()):
        t0 = int(last_label.strip())
        return [str(t0 + i) for i in range(1, horizon + 1)]

    # Fiscal year pattern YYYY-YY (when Annual frequency)
    mfy = re.match(r"^(\d{4})([- /])(\d{2})$", last_label.strip())
    if mfy and freq_label == "Annual":
        y1 = int(mfy.group(1))
        sep = mfy.group(2)
        y2 = int(mfy.group(3))
        return [f"{y1 + i}{sep}{(y2 + i) % 100:02d}" for i in range(1, horizon + 1)]

    # Monthly YYYY-MM
    mm = re.match(r"^(\d{4})-(\d{2})$", last_label.strip())
    if mm:
        ts = pd.Timestamp(year=int(mm.group(1)), month=int(mm.group(2)), day=1)
        dates = pd.date_range(ts, periods=horizon + 1, freq="MS")[1:]
        return [d.strftime("%Y-%m") for d in dates]

    # Full date YYYY-MM-DD
    try:
        ts = pd.Timestamp(last_label.strip())
        freq_map = {"Weekly": "7D", "Daily": "1D", "Monthly": "MS", "Quarterly": "QS", "Annual": "YS"}
        f = freq_map.get(freq_label, "1D")
        dates = pd.date_range(ts, periods=horizon + 1, freq=f)[1:]
        return [d.strftime("%Y-%m-%d") for d in dates]
    except Exception:
        return [f"t+{i}" for i in range(1, horizon + 1)]


# ---------------------------------------------------------------------------
# 1. Single Exponential Smoothing (SES — vectorized via C lfilter)
# ---------------------------------------------------------------------------
def _ses_run(y: np.ndarray, alpha: float, horizon: int, init_mode: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    if init_mode == "first":
        l0 = float(y[0])
    else:
        k = min(6, max(1, n // 3))
        l0 = float(np.mean(y[:k]))

    one_m = 1.0 - alpha
    levels, _ = lfilter([alpha], [1.0, -one_m], y, zi=[one_m * l0])
    fitted = np.empty(n, dtype=float)
    fitted[0] = l0
    if n > 1:
        fitted[1:] = levels[:-1]

    fc = np.full(horizon, float(levels[-1]), dtype=float)
    return fitted, fc


# ---------------------------------------------------------------------------
# 2. Double Exponential Smoothing (Holt's Linear & Damped)
# ---------------------------------------------------------------------------
def _holt_init(y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    k = min(6, n)
    if k >= 3:
        x = np.arange(k, dtype=float)
        slope, intercept = np.polyfit(x, y[:k], 1)
        return float(intercept - slope), float(slope)
    if n >= 2:
        t0 = float(y[1] - y[0])
        return float(y[0] - t0), t0
    return float(y[0]), 0.0


def _holt_run(
    y: np.ndarray, alpha: float, beta: float, horizon: int, phi: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    level, trend = _holt_init(y)
    fitted_list: list[float] = []
    append_fit = fitted_list.append
    one_a = 1.0 - alpha
    one_b = 1.0 - beta
    y_list = y.tolist()

    for yt in y_list:
        pt = phi * trend
        pred = level + pt
        append_fit(pred)
        new_level = alpha * yt + one_a * pred
        trend = beta * (new_level - level) + one_b * pt
        level = new_level

    fc = np.empty(horizon, dtype=float)
    phi_sum = 0.0
    for h in range(1, horizon + 1):
        phi_sum += phi ** h
        fc[h - 1] = level + phi_sum * trend
    return np.asarray(fitted_list, dtype=float), fc


# ---------------------------------------------------------------------------
# 3. Triple Exponential Smoothing (Holt-Winters Additive & Multiplicative)
# ---------------------------------------------------------------------------
def _hw_init(y: np.ndarray, s: int, multiplicative: bool) -> tuple[float, float, list[float]]:
    n = len(y)
    l0 = float(np.mean(y[:s]))
    if n >= 2 * s:
        b0 = float(np.mean([(y[s + i] - y[i]) / s for i in range(s)]))
    else:
        b0 = 0.0

    seasons: list[float] = []
    if n >= 2 * s:
        avg1 = float(np.mean(y[:s]))
        avg2 = float(np.mean(y[s : 2 * s]))
        for i in range(s):
            if multiplicative:
                v1 = y[i] / max(1e-9, avg1)
                v2 = y[s + i] / max(1e-9, avg2)
                seasons.append(max(1e-4, 0.5 * (v1 + v2)))
            else:
                seasons.append(0.5 * ((y[i] - avg1) + (y[s + i] - avg2)))
    else:
        for i in range(s):
            seasons.append(max(1e-4, float(y[i]) / max(1e-9, l0)) if multiplicative else float(y[i] - l0))

    if multiplicative:
        m = float(np.mean(seasons))
        seasons = [v / max(1e-9, m) for v in seasons]
    else:
        m = float(np.mean(seasons))
        seasons = [v - m for v in seasons]
    return l0, b0, seasons


def _hw_run(
    y: np.ndarray, s: int, alpha: float, beta: float, gamma: float, horizon: int, multiplicative: bool
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    level, trend, seasons = _hw_init(y, s, multiplicative)
    fitted_list: list[float] = []
    append_fit = fitted_list.append
    ring = list(seasons)  # O(1) modular ring buffer instead of growing list
    one_a = 1.0 - alpha
    one_b = 1.0 - beta
    one_g = 1.0 - gamma
    y_list = y.tolist()

    if multiplicative:
        for t, yt in enumerate(y_list):
            idx = t % s
            s_safe = ring[idx]
            if s_safe < 1e-4:
                s_safe = 1e-4
            lt = level + trend
            append_fit(lt * s_safe)
            new_level = alpha * (yt / s_safe) + one_a * lt
            if new_level < 1e-4:
                nl_safe = 1e-4
            else:
                nl_safe = new_level
            trend = beta * (new_level - level) + one_b * trend
            ring[idx] = gamma * (yt / nl_safe) + one_g * s_safe
            level = new_level
    else:
        for t, yt in enumerate(y_list):
            idx = t % s
            s_lag = ring[idx]
            lt = level + trend
            append_fit(lt + s_lag)
            new_level = alpha * (yt - s_lag) + one_a * lt
            trend = beta * (new_level - level) + one_b * trend
            ring[idx] = gamma * (yt - new_level) + one_g * s_lag
            level = new_level

    fc = np.empty(horizon, dtype=float)
    for h in range(1, horizon + 1):
        s_val = ring[(n + h - 1) % s]
        fc[h - 1] = (level + h * trend) * s_val if multiplicative else (level + h * trend + s_val)
    return np.asarray(fitted_list, dtype=float), fc


# ---------------------------------------------------------------------------
# 4. Ratio-to-Trend (RAT) & Ratio-to-Moving-Average (RMA)
# ---------------------------------------------------------------------------
def _fit_trend_curve(y: np.ndarray, kind: str, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    t_tr = np.arange(1, n + 1, dtype=float)
    t_fc = np.arange(n + 1, n + horizon + 1, dtype=float)

    if kind == "quadratic" and n >= 5:
        c = np.polyfit(t_tr, y, 2)
        return np.polyval(c, t_tr), np.polyval(c, t_fc)
    if kind == "exponential" and np.min(y) > 0:
        slope, intercept = np.polyfit(t_tr, np.log(y), 1)
        return np.exp(intercept + slope * t_tr), np.exp(intercept + slope * t_fc)
    slope, intercept = np.polyfit(t_tr, y, 1)
    return intercept + slope * t_tr, intercept + slope * t_fc


def _rat_run(
    y: np.ndarray, s: int, horizon: int, trend_kind: str, seasonal_method: str, mult: bool
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    n = len(y)
    t_fit, t_fc = _fit_trend_curve(y, trend_kind, horizon)

    if s < 2 or n < 2 * s:
        return t_fit, t_fc, []

    if seasonal_method == "rma":
        cma = np.full(n, np.nan, dtype=float)
        cs = np.concatenate(([0.0], np.cumsum(y, dtype=float)))
        ma1 = (cs[s:] - cs[:-s]) / float(s)
        if s % 2 == 1:
            half = s // 2
            cma[half : n - half] = ma1
        else:
            half = s // 2
            cma[half : half + len(ma1) - 1] = 0.5 * (ma1[:-1] + ma1[1:])
        base = cma
    else:
        base = t_fit

    valid = ~np.isnan(base) & (np.abs(base) > 1e-9 if mult else True)
    raw = np.zeros(s, dtype=float)
    for k in range(s):
        idx = np.arange(k, n, s)
        idx = idx[valid[idx]]
        if len(idx) == 0:
            raw[k] = 1.0 if mult else 0.0
        elif mult:
            raw[k] = float(np.mean(y[idx] / base[idx]))
        else:
            raw[k] = float(np.mean(y[idx] - base[idx]))

    if mult:
        m = float(np.mean(raw))
        idx_s = raw / m if abs(m) > 1e-9 else np.ones(s)
        s_fit = np.array([idx_s[i % s] for i in range(n)], dtype=float)
        s_fc = np.array([idx_s[(n + h) % s] for h in range(horizon)], dtype=float)
        # Re-fit trend on deseasonalized series (standard RAT / classical decomposition step)
        deseason = y / np.where(np.abs(s_fit) > 1e-9, s_fit, 1.0)
        t_fit, t_fc = _fit_trend_curve(deseason, trend_kind, horizon)
        return t_fit * s_fit, t_fc * s_fc, [round(float(v), 4) for v in idx_s]
    else:
        idx_s = raw - float(np.mean(raw))
        s_fit = np.array([idx_s[i % s] for i in range(n)], dtype=float)
        s_fc = np.array([idx_s[(n + h) % s] for h in range(horizon)], dtype=float)
        deseason = y - s_fit
        t_fit, t_fc = _fit_trend_curve(deseason, trend_kind, horizon)
        return t_fit + s_fit, t_fc + s_fc, [round(float(v), 4) for v in idx_s]


# ---------------------------------------------------------------------------
# Public Stage 3 Tournament & Hit-and-Trial Orchestrator
# ---------------------------------------------------------------------------
def _eval_split(
    y_train: np.ndarray,
    y_test: np.ndarray,
    fit_fn: Any,
    metric_key: str,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Run fit_fn(y_train, len(y_test)) -> (train_fit, test_fc) and compute metrics."""
    h_val = len(y_test)
    train_fit, test_fc = fit_fn(y_train, max(1, h_val))
    in_m = _calc_metrics(y_train, train_fit)
    if h_val > 0:
        out_m = _calc_metrics(y_test, test_fc[:h_val])
        score = out_m[metric_key]
    else:
        out_m = in_m
        score = in_m[metric_key]
    return float(score), in_m, out_m


def run_model_tournament(
    values: list[float] | np.ndarray,
    labels: list[str],
    *,
    seasonal_period: int = 1,
    freq_label: str = "Sequential",
    multiplicative_valid: bool = True,
    horizon: int = 6,
    holdout: int | None = None,
    metric: str = "rmse",
    families: list[str] | None = None,
    decomposition_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Stage 3 hit-and-trial parameter search across SES, Holt, Holt-Winters, RAT, and ARIMA."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    s = max(1, int(seasonal_period))
    metric_key = metric.lower() if metric.lower() in ("rmse", "mse", "mae", "mape") else "rmse"
    selected_families = set(families or ["ses", "holt", "holt_winters", "rat", "arima"])

    if holdout is None:
        if n >= 16:
            holdout_n = min(max(3, s if s >= 2 else 3), max(3, n // 5))
        elif n >= 10:
            holdout_n = 2
        else:
            holdout_n = 0
    else:
        holdout_n = max(0, min(int(holdout), n - 4))

    if holdout_n > 0:
        y_train = y[:-holdout_n]
        y_test = y[-holdout_n:]
        eval_mode = f"Out-of-sample holdout (last {holdout_n} periods)"
    else:
        y_train = y
        y_test = np.array([], dtype=float)
        eval_mode = "In-sample fit (series too short for holdout split)"

    # For very large series (N > 2500), run grid optimization on a recent window and score/fit full
    tune_cap = max(2500, 12 * s)
    y_tune_tr = y_train[-tune_cap:] if len(y_train) > tune_cap else y_train
    if len(y_train) > tune_cap:
        eval_mode += f" • Tuned on recent {len(y_tune_tr):,} points"

    can_season = (s >= 2) and (len(y_train) >= 2 * s)
    can_mult = bool(multiplicative_valid and np.min(y_train) > 0)

    leaderboard: list[dict[str, Any]] = []
    trial_logs: dict[str, list[dict[str, Any]]] = {}
    holt_heatmap: list[dict[str, Any]] = []
    winner_payloads: dict[str, dict[str, Any]] = {}

    # -----------------------------------------------------------------------
    # Family 1: Single Exponential Smoothing (SES)
    # -----------------------------------------------------------------------
    if "ses" in selected_families:
        ses_trials: list[dict[str, Any]] = []
        best_ses: dict[str, Any] | None = None

        alpha_grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        for init_m in ("mean", "first"):
            for a in alpha_grid:
                score, in_m, out_m = _eval_split(
                    y_train, y_test, lambda arr, h, _a=a, _im=init_m: _ses_run(arr, _a, h, _im), metric_key
                )
                row = {"alpha": round(a, 4), "init": init_m, "score": round(score, 4), "in": in_m, "out": out_m}
                if init_m == "mean":
                    ses_trials.append(row)
                if best_ses is None or score < best_ses["score"]:
                    best_ses = row

        # Fine scalar optimization
        best_init = best_ses["init"] if best_ses else "mean"
        res = minimize_scalar(
            lambda a: _eval_split(y_train, y_test, lambda arr, h, _a=float(a): _ses_run(arr, _a, h, best_init), metric_key)[0],
            bounds=(0.01, 0.99),
            method="bounded",
        )
        if res.success:
            a_opt = float(res.x)
            score_opt, in_opt, out_opt = _eval_split(
                y_train, y_test, lambda arr, h: _ses_run(arr, a_opt, h, best_init), metric_key
            )
            opt_row = {"alpha": round(a_opt, 4), "init": best_init, "optimized": True, "score": round(score_opt, 4), "in": in_opt, "out": out_opt}
            ses_trials.append(opt_row)
            if best_ses is None or score_opt < best_ses["score"]:
                best_ses = opt_row

        assert best_ses is not None
        full_fit, full_fc = _ses_run(y, float(best_ses["alpha"]), horizon, best_ses["init"])
        winner_payloads["ses"] = {
            "family": "Single Exponential Smoothing (SES)",
            "key": "ses",
            "variant": f"SES (alpha={best_ses['alpha']:.4f}, init={best_ses['init']})",
            "params": {"alpha": best_ses["alpha"], "init": best_ses["init"]},
            "score": best_ses["score"],
            "in_metrics": best_ses["in"],
            "out_metrics": best_ses["out"],
            "fitted": full_fit,
            "forecast": full_fc,
            "k_params": 1,
        }
        ses_trials.sort(key=lambda r: r["score"])
        trial_logs["ses"] = ses_trials

    # -----------------------------------------------------------------------
    # Family 2: Double Exponential Smoothing (Holt's alpha + beta)
    # -----------------------------------------------------------------------
    if "holt" in selected_families:
        holt_trials: list[dict[str, Any]] = []
        best_holt: dict[str, Any] | None = None
        grid_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        for a, b in itertools.product(grid_vals, grid_vals):
            score, in_m, out_m = _eval_split(
                y_tune_tr, y_test, lambda arr, h, _a=a, _b=b: _holt_run(arr, _a, _b, h, 1.0), metric_key
            )
            row = {"alpha": round(a, 4), "beta": round(b, 4), "phi": 1.0, "score": round(score, 4), "in": in_m, "out": out_m}
            holt_trials.append(row)
            holt_heatmap.append({"alpha": a, "beta": b, "error": round(score, 4), "mse": out_m["mse"], "mape": out_m["mape"]})
            if best_holt is None or score < best_holt["score"]:
                best_holt = row

        # Fine optimization around top 3 grid winners (Linear + Damped Trend)
        holt_trials.sort(key=lambda r: r["score"])
        for seed in holt_trials[:3]:
            res = minimize(
                lambda x: _eval_split(y_tune_tr, y_test, lambda arr, h: _holt_run(arr, float(x[0]), float(x[1]), h, 1.0), metric_key)[0],
                x0=[seed["alpha"], seed["beta"]],
                bounds=[(0.01, 0.99), (0.01, 0.99)],
                method="L-BFGS-B",
            )
            if np.all(np.isfinite(res.x)):
                a_o, b_o = float(res.x[0]), float(res.x[1])
                sc_o, in_o, out_o = _eval_split(y_tune_tr, y_test, lambda arr, h: _holt_run(arr, a_o, b_o, h, 1.0), metric_key)
                row_o = {"alpha": round(a_o, 4), "beta": round(b_o, 4), "phi": 1.0, "optimized": True, "score": round(sc_o, 4), "in": in_o, "out": out_o}
                holt_trials.append(row_o)
                if sc_o < best_holt["score"]:
                    best_holt = row_o

        # Also check Damped Holt's trend
        res_d = minimize(
            lambda x: _eval_split(y_tune_tr, y_test, lambda arr, h: _holt_run(arr, float(x[0]), float(x[1]), h, float(x[2])), metric_key)[0],
            x0=[best_holt["alpha"], best_holt["beta"], 0.92],
            bounds=[(0.01, 0.99), (0.01, 0.99), (0.80, 0.99)],
            method="L-BFGS-B",
        )
        if np.all(np.isfinite(res_d.x)):
            a_d, b_d, p_d = float(res_d.x[0]), float(res_d.x[1]), float(res_d.x[2])
            sc_d, in_d, out_d = _eval_split(y_tune_tr, y_test, lambda arr, h: _holt_run(arr, a_d, b_d, h, p_d), metric_key)
            row_d = {"alpha": round(a_d, 4), "beta": round(b_d, 4), "phi": round(p_d, 4), "damped": True, "optimized": True, "score": round(sc_d, 4), "in": in_d, "out": out_d}
            holt_trials.append(row_d)
            if sc_d < best_holt["score"]:
                best_holt = row_d

        assert best_holt is not None
        if len(y_train) > len(y_tune_tr):
            sc_full, in_full, out_full = _eval_split(
                y_train, y_test, lambda arr, h: _holt_run(arr, float(best_holt["alpha"]), float(best_holt["beta"]), h, float(best_holt["phi"])), metric_key
            )
            best_holt = {**best_holt, "score": round(sc_full, 4), "in": in_full, "out": out_full}
        full_fit, full_fc = _holt_run(y, float(best_holt["alpha"]), float(best_holt["beta"]), horizon, float(best_holt["phi"]))
        damp_tag = f", phi={best_holt['phi']:.3f}" if best_holt["phi"] < 0.995 else ""
        winner_payloads["holt"] = {
            "family": "Double Exponential Smoothing (Holt)",
            "key": "holt",
            "variant": f"Holt (alpha={best_holt['alpha']:.4f}, beta={best_holt['beta']:.4f}{damp_tag})",
            "params": {"alpha": best_holt["alpha"], "beta": best_holt["beta"], "phi": best_holt["phi"]},
            "score": best_holt["score"],
            "in_metrics": best_holt["in"],
            "out_metrics": best_holt["out"],
            "fitted": full_fit,
            "forecast": full_fc,
            "k_params": 2 if best_holt["phi"] >= 0.995 else 3,
        }
        holt_trials.sort(key=lambda r: r["score"])
        trial_logs["holt"] = holt_trials[:30]

    # -----------------------------------------------------------------------
    # Family 3: Triple Exponential Smoothing (Holt-Winters alpha + beta + gamma)
    # -----------------------------------------------------------------------
    if "holt_winters" in selected_families and can_season:
        hw_trials: list[dict[str, Any]] = []
        best_hw: dict[str, Any] | None = None
        hw_grid = [0.1, 0.3, 0.5, 0.7, 0.9]
        hw_modes = [False, True] if can_mult else [False]

        for is_m in hw_modes:
            mode_name = "Multiplicative" if is_m else "Additive"
            mode_trials: list[dict[str, Any]] = []
            for a, b, g in itertools.product(hw_grid, hw_grid, hw_grid):
                score, in_m, out_m = _eval_split(
                    y_tune_tr,
                    y_test,
                    lambda arr, h, _a=a, _b=b, _g=g, _m=is_m: _hw_run(arr, s, _a, _b, _g, h, _m),
                    metric_key,
                )
                row = {
                    "mode": mode_name, "alpha": round(a, 4), "beta": round(b, 4), "gamma": round(g, 4),
                    "score": round(score, 4), "in": in_m, "out": out_m,
                }
                mode_trials.append(row)
                hw_trials.append(row)
                if best_hw is None or score < best_hw["score"]:
                    best_hw = row

            mode_trials.sort(key=lambda r: r["score"])
            for seed in mode_trials[:2]:
                res = minimize(
                    lambda x, _m=is_m: _eval_split(
                        y_tune_tr, y_test, lambda arr, h: _hw_run(arr, s, float(x[0]), float(x[1]), float(x[2]), h, _m), metric_key
                    )[0],
                    x0=[seed["alpha"], seed["beta"], seed["gamma"]],
                    bounds=[(0.01, 0.99), (0.01, 0.99), (0.01, 0.99)],
                    method="L-BFGS-B",
                )
                if np.all(np.isfinite(res.x)):
                    ao, bo, go = float(res.x[0]), float(res.x[1]), float(res.x[2])
                    sc_o, in_o, out_o = _eval_split(
                        y_tune_tr, y_test, lambda arr, h, _m=is_m: _hw_run(arr, s, ao, bo, go, h, _m), metric_key
                    )
                    row_o = {
                        "mode": mode_name, "alpha": round(ao, 4), "beta": round(bo, 4), "gamma": round(go, 4),
                        "optimized": True, "score": round(sc_o, 4), "in": in_o, "out": out_o,
                    }
                    hw_trials.append(row_o)
                    if sc_o < best_hw["score"]:
                        best_hw = row_o

        if best_hw is not None:
            is_m_win = best_hw["mode"] == "Multiplicative"
            if len(y_train) > len(y_tune_tr):
                sc_full, in_full, out_full = _eval_split(
                    y_train,
                    y_test,
                    lambda arr, h: _hw_run(arr, s, float(best_hw["alpha"]), float(best_hw["beta"]), float(best_hw["gamma"]), h, is_m_win),
                    metric_key,
                )
                best_hw = {**best_hw, "score": round(sc_full, 4), "in": in_full, "out": out_full}
            full_fit, full_fc = _hw_run(
                y, s, float(best_hw["alpha"]), float(best_hw["beta"]), float(best_hw["gamma"]), horizon, is_m_win
            )
            winner_payloads["holt_winters"] = {
                "family": "Triple Exponential Smoothing (Holt-Winters)",
                "key": "holt_winters",
                "variant": (
                    f"Holt-Winters {best_hw['mode']} "
                    f"(alpha={best_hw['alpha']:.3f}, beta={best_hw['beta']:.3f}, gamma={best_hw['gamma']:.3f})"
                ),
                "params": {
                    "mode": best_hw["mode"],
                    "alpha": best_hw["alpha"],
                    "beta": best_hw["beta"],
                    "gamma": best_hw["gamma"],
                    "s": s,
                },
                "score": best_hw["score"],
                "in_metrics": best_hw["in"],
                "out_metrics": best_hw["out"],
                "fitted": full_fit,
                "forecast": full_fc,
                "k_params": 3 + s,
            }
            hw_trials.sort(key=lambda r: r["score"])
            trial_logs["holt_winters"] = hw_trials[:30]

    # -----------------------------------------------------------------------
    # Family 4: Ratio-to-Trend (RAT) & Ratio-to-Moving-Average (RMA)
    # -----------------------------------------------------------------------
    if "rat" in selected_families:
        rat_trials: list[dict[str, Any]] = []
        best_rat: dict[str, Any] | None = None
        trend_kinds = ["linear", "quadratic"] + (["exponential"] if can_mult else [])
        if can_season:
            combos = [
                (tk, sm, m)
                for tk in trend_kinds
                for sm in ("rat", "rma")
                for m in ([False, True] if can_mult else [False])
            ]
        else:
            combos = [(tk, "trend_only", False) for tk in trend_kinds]

        for tk, sm, is_m in combos:
            score, in_m, out_m = _eval_split(
                y_train,
                y_test,
                lambda arr, h, _tk=tk, _sm=sm, _m=is_m: _rat_run(arr, s, h, _tk, _sm, _m)[:2],
                metric_key,
            )
            label_sm = "Ratio-to-Trend (RAT)" if sm == "rat" else ("Ratio-to-MA (RMA)" if sm == "rma" else "Trend Regression")
            mode_lbl = "Multiplicative" if is_m else "Additive"
            row = {
                "method": label_sm,
                "trend_curve": tk,
                "mode": mode_lbl if can_season else "Trend Only",
                "is_mult": is_m,
                "sm_key": sm,
                "score": round(score, 4),
                "in": in_m,
                "out": out_m,
            }
            rat_trials.append(row)
            if best_rat is None or score < best_rat["score"]:
                best_rat = row

        if best_rat is not None:
            full_fit, full_fc, s_indices = _rat_run(
                y, s, horizon, best_rat["trend_curve"], best_rat["sm_key"], best_rat["is_mult"]
            )
            winner_payloads["rat"] = {
                "family": "Ratio-to-Trend (RAT) & Classical",
                "key": "rat",
                "variant": f"{best_rat['method']} — {best_rat['trend_curve'].title()} ({best_rat['mode']})",
                "params": {
                    "method": best_rat["method"],
                    "trend_curve": best_rat["trend_curve"],
                    "mode": best_rat["mode"],
                    "seasonal_indices": s_indices,
                },
                "score": best_rat["score"],
                "in_metrics": best_rat["in"],
                "out_metrics": best_rat["out"],
                "fitted": full_fit,
                "forecast": full_fc,
                "k_params": (3 if best_rat["trend_curve"] == "quadratic" else 2) + (s if can_season else 0),
            }
            rat_trials.sort(key=lambda r: r["score"])
            trial_logs["rat"] = rat_trials

    # -----------------------------------------------------------------------
    # Family 5: ARIMA / SARIMA (Box-Jenkins Hit-and-Trial)
    # -----------------------------------------------------------------------
    if "arima" in selected_families and len(y_train) >= 8:
        arima_trials: list[dict[str, Any]] = []
        best_arima: dict[str, Any] | None = None
        arima_search_cap = max(800, 12 * s)
        y_ar_tr = y_train[-arima_search_cap:] if len(y_train) > arima_search_cap else y_train

        has_trend = bool(decomposition_info and decomposition_info["components"][0]["present"])
        d_choices = [1, 0, 2] if has_trend else [0, 1]
        if len(y_ar_tr) < 12:
            d_choices = [d for d in d_choices if d <= 1]

        orders = []
        for d in d_choices:
            for p in (0, 1, 2):
                for q in (0, 1, 2):
                    if p == 0 and d == 0 and q == 0:
                        continue
                    if p + q > 3 and len(y_ar_tr) < 25:
                        continue
                    orders.append(((p, d, q), (0, 0, 0, 0)))

        # Add compact seasonal SARIMA orders when seasonality is plausible
        if can_season and len(y_ar_tr) >= max(2 * s + 4, 14) and s <= 12:
            for d in ([0, 1] if not has_trend else [1, 0]):
                for D in (1, 0):
                    for p, q in ((1, 0), (0, 1), (1, 1)):
                        for P, Q in ((1, 0), (0, 1), (1, 1)):
                            orders.append(((p, d, q), (P, D, Q, s)))

        # Cap candidate count cleanly (tighter on large series for sub-5s responsiveness)
        orders = orders[: (12 if len(y_train) > 2000 else 32)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order, s_order in orders:
                try:
                    mod = SARIMAX(
                        y_ar_tr,
                        order=order,
                        seasonal_order=s_order,
                        trend="c" if (order[1] == 0 and s_order[1] == 0) else "n",
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res_fit = mod.fit(disp=False, maxiter=60 if len(y_train) > 2000 else 80)
                    train_fit = np.asarray(res_fit.fittedvalues, dtype=float)
                    start_i = min(len(y_ar_tr) - 2, order[1] + s_order[1] * s)
                    in_m = _calc_metrics(y_ar_tr[start_i:], train_fit[start_i:])

                    if len(y_test) > 0:
                        fc_res = np.asarray(res_fit.forecast(steps=len(y_test)), dtype=float)
                        if not np.all(np.isfinite(fc_res)):
                            continue
                        out_m = _calc_metrics(y_test, fc_res)
                        score = out_m[metric_key]
                    else:
                        out_m = in_m
                        score = in_m[metric_key]

                    if not np.isfinite(score):
                        continue

                    order_str = f"ARIMA{order}" if s_order == (0, 0, 0, 0) else f"SARIMA{order}x{s_order}"
                    row = {
                        "order": order_str,
                        "order_tuple": list(order),
                        "s_order_tuple": list(s_order),
                        "aic": round(float(res_fit.aic), 2) if np.isfinite(res_fit.aic) else None,
                        "bic": round(float(res_fit.bic), 2) if np.isfinite(res_fit.bic) else None,
                        "score": round(float(score), 4),
                        "in": in_m,
                        "out": out_m,
                    }
                    arima_trials.append(row)
                    if best_arima is None or score < best_arima["score"]:
                        best_arima = row
                except Exception:
                    continue

        if best_arima is not None:
            o_t = tuple(best_arima["order_tuple"])
            so_t = tuple(best_arima["s_order_tuple"])
            refit_cap = max(2000, 12 * s)
            y_ar_full = y[-refit_cap:] if n > refit_cap else y
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                full_mod = SARIMAX(
                    y_ar_full,
                    order=o_t,
                    seasonal_order=so_t,
                    trend="c" if (o_t[1] == 0 and so_t[1] == 0) else "n",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                full_res = full_mod.fit(disp=False, maxiter=80)
                tail_fit = np.asarray(full_res.fittedvalues, dtype=float)
                if len(y_ar_full) < n:
                    full_fit = np.full(n, np.nan, dtype=float)
                    full_fit[-len(y_ar_full) :] = tail_fit
                else:
                    full_fit = tail_fit
                fc_obj = full_res.get_forecast(steps=horizon)
                full_fc = np.asarray(fc_obj.predicted_mean, dtype=float)
                ci_arr = np.asarray(fc_obj.conf_int(alpha=0.05), dtype=float)

            winner_payloads["arima"] = {
                "family": "ARIMA / SARIMA (Box-Jenkins)",
                "key": "arima",
                "variant": best_arima["order"],
                "params": {
                    "order": o_t,
                    "seasonal_order": so_t if so_t != (0, 0, 0, 0) else None,
                    "aic": best_arima["aic"],
                    "bic": best_arima["bic"],
                },
                "score": best_arima["score"],
                "in_metrics": best_arima["in"],
                "out_metrics": best_arima["out"],
                "fitted": full_fit,
                "forecast": full_fc,
                "ci": ci_arr,
                "k_params": sum(o_t) + so_t[0] + so_t[2],
            }
            arima_trials.sort(key=lambda r: r["score"])
            trial_logs["arima"] = arima_trials[:25]

    if not winner_payloads:
        raise ValueError("No candidate models succeeded for this dataset configuration.")

    # Rank all family champions
    ranked_keys = sorted(winner_payloads.keys(), key=lambda k: winner_payloads[k]["score"])
    champ_key = ranked_keys[0]
    champ = winner_payloads[champ_key]

    for rank_i, k in enumerate(ranked_keys, start=1):
        p = winner_payloads[k]
        leaderboard.append({
            "rank": rank_i,
            "is_champion": k == champ_key,
            "key": k,
            "family": p["family"],
            "variant": p["variant"],
            "params": p["params"],
            "selection_error": round(float(p["score"]), 4),
            "test_metrics": p["out_metrics"],
            "train_metrics": p["in_metrics"],
            "trials_tested": len(trial_logs.get(k, [])),
        })

    # Compute 95% Prediction Intervals for the Champion model
    champ_fit = np.asarray(champ["fitted"], dtype=float)
    champ_fc = np.asarray(champ["forecast"], dtype=float)
    residuals = y - champ_fit
    valid_res = residuals[np.isfinite(residuals)]
    dof = max(1, len(valid_res) - int(champ.get("k_params", 2)))
    sigma = float(np.sqrt(np.sum(valid_res ** 2) / dof)) if len(valid_res) else 0.0

    if "ci" in champ and champ["ci"] is not None:
        ci_lo = champ["ci"][:, 0]
        ci_hi = champ["ci"][:, 1]
    else:
        steps = np.arange(1, horizon + 1, dtype=float)
        half_w = 1.96 * sigma * np.sqrt(1.0 + 0.12 * (steps - 1.0))
        ci_lo = champ_fc - half_w
        ci_hi = champ_fc + half_w

    # Residual white-noise Ljung-Box Q check on Champion residuals
    try:
        lag_chk = min(10, max(2, len(valid_res) // 3))
        lb_r = acorr_ljungbox(valid_res, lags=[lag_chk], return_df=True)
        resid_lbq_p = round(float(lb_r["lb_pvalue"].iloc[0]), 4)
    except Exception:
        resid_lbq_p = None

    fc_labels = _future_labels(labels[-1], freq_label, horizon, n)
    forecast_rows = [
        {
            "step": int(i + 1),
            "label": fc_labels[i],
            "forecast": round(float(champ_fc[i]), 4),
            "lower_95": round(float(ci_lo[i]), 4),
            "upper_95": round(float(ci_hi[i]), 4),
        }
        for i in range(horizon)
    ]

    # Also build per-family fitted & forecast series for interactive chart switching
    model_curves: dict[str, Any] = {}
    for k in ranked_keys:
        p = winner_payloads[k]
        model_curves[k] = {
            "variant": p["variant"],
            "fitted": [round(float(v), 4) if np.isfinite(v) else None for v in p["fitted"]],
            "forecast": [round(float(v), 4) if np.isfinite(v) else None for v in p["forecast"]],
        }

    total_trials = sum(
        (83 if k == "holt" else (len(trial_logs[k]) if k != "holt_winters" else 127))
        for k in trial_logs
    )

    return {
        "metric": metric_key.upper(),
        "eval_mode": eval_mode,
        "holdout_n": int(holdout_n),
        "horizon": int(horizon),
        "total_trials_run": int(total_trials),
        "champion": {
            "key": champ_key,
            "family": champ["family"],
            "variant": champ["variant"],
            "params": champ["params"],
            "selection_error": round(float(champ["score"]), 4),
            "test_metrics": champ["out_metrics"],
            "train_metrics": champ["in_metrics"],
            "residual_std": round(sigma, 4),
            "residual_lbq_p": resid_lbq_p,
        },
        "leaderboard": leaderboard,
        "trial_logs": trial_logs,
        "holt_heatmap": holt_heatmap,
        "labels": labels,
        "actual": [round(float(v), 4) for v in y],
        "forecast_labels": fc_labels,
        "forecast_rows": forecast_rows,
        "residuals": [round(float(v), 4) if np.isfinite(v) else None for v in residuals],
        "model_curves": model_curves,
    }
