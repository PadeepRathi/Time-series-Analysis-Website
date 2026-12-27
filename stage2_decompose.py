"""Stage 2: 4-Component Time Series Decomposition, ACF/PACF/LBQ Diagnostics & Model Advisor."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf


def _centered_ma(y: np.ndarray, period: int) -> np.ndarray:
    """Compute classical centered moving average (2 x s MA for even periods) in O(N)."""
    n = len(y)
    cma = np.full(n, np.nan, dtype=float)
    if period <= 1 or n < period:
        return y.copy()

    cs = np.concatenate(([0.0], np.cumsum(y, dtype=float)))
    ma1 = (cs[period:] - cs[:-period]) / float(period)
    if period % 2 == 1:
        half = period // 2
        cma[half : n - half] = ma1
    else:
        half = period // 2
        cma[half : half + len(ma1) - 1] = 0.5 * (ma1[:-1] + ma1[1:])
    return cma


def _smooth_complete(x: np.ndarray, window: int) -> np.ndarray:
    """Smooth 1D array in O(N) without NaN edges using centered window truncated at boundaries."""
    n = len(x)
    w = max(3, window | 1)
    if n <= 3:
        return x.copy()
    half = min(w // 2, max(1, (n - 1) // 2))
    idx = np.arange(n)
    lo = np.maximum(0, idx - half)
    hi = np.minimum(n, idx + half + 1)
    cs = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    return (cs[hi] - cs[lo]) / (hi - lo)


def _compute_acf_pacf(y: np.ndarray) -> dict[str, Any]:
    """Compute ACF, PACF, Minitab-style T-stat, and Ljung-Box Q statistics."""
    n = len(y)
    max_lag = min(20, max(2, n // 2 - 1))
    if np.std(y) < 1e-12 or n < 5:
        return {"max_lag": 0, "crit_95": 0.0, "rows": [], "lbq_overall_p": 1.0, "adf_p": None, "adf_stationary": None}

    acf_vals = acf(y, nlags=max_lag, fft=True)
    pacf_lag = min(max_lag, max(1, n // 2 - 2))
    try:
        pacf_vals = pacf(y, nlags=pacf_lag, method="ywm")
    except Exception:
        pacf_vals = np.zeros(pacf_lag + 1)

    try:
        lb_df = acorr_ljungbox(y, lags=list(range(1, max_lag + 1)), return_df=True)
        lb_stat = lb_df["lb_stat"].to_numpy(dtype=float)
        lb_pval = lb_df["lb_pvalue"].to_numpy(dtype=float)
    except Exception:
        lb_stat = np.zeros(max_lag)
        lb_pval = np.ones(max_lag)

    rows: list[dict[str, Any]] = []
    # Bartlett standard error for lag k: sqrt((1 + 2 * sum_{j=1}^{k-1} r_j^2) / n)
    sum_sq = 0.0
    crit_95 = 1.96 / np.sqrt(n)
    for k in range(1, max_lag + 1):
        rk = float(acf_vals[k])
        se = np.sqrt((1.0 + 2.0 * sum_sq) / n)
        t_stat = rk / se if se > 1e-12 else 0.0
        sum_sq += rk * rk
        pk = float(pacf_vals[k]) if k < len(pacf_vals) else None
        rows.append({
            "lag": int(k),
            "acf": round(rk, 4),
            "pacf": round(pk, 4) if pk is not None else None,
            "pacf_significant": bool(pk is not None and abs(pk) > crit_95),
            "t_stat": round(float(t_stat), 3),
            "significant": bool(abs(t_stat) > 1.96),
            "lbq": round(float(lb_stat[k - 1]), 3),
            "lbq_p": round(float(lb_pval[k - 1]), 4),
        })

    adf_p = None
    adf_stationary = None
    if n >= 10:
        try:
            adf_maxlag = min(24, max(1, n // 3 - 1)) if n > 500 else None
            adf_res = adfuller(y, maxlag=adf_maxlag, autolag="AIC", result_object=True)
            adf_p = round(float(adf_res.pvalue), 4)
            adf_stationary = bool(adf_p < 0.05)
        except Exception:
            pass

    return {
        "max_lag": int(max_lag),
        "crit_95": round(float(crit_95), 4),
        "rows": rows,
        "lbq_overall_p": round(float(lb_pval[-1]), 4) if len(lb_pval) else 1.0,
        "adf_p": adf_p,
        "adf_stationary": adf_stationary,
    }


def decompose_time_series(
    values: list[float] | np.ndarray,
    labels: list[str],
    *,
    seasonal_period: int = 1,
    freq_label: str = "Sequential",
    mode: str = "auto",
    multiplicative_valid: bool = True,
) -> dict[str, Any]:
    """Perform 4-component decomposition (T, S, C, I), detect missing components, and suggest models."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    s = max(1, int(seasonal_period))
    t = np.arange(1, n + 1, dtype=float)

    acf_info = _compute_acf_pacf(y)
    acf_diff_info = _compute_acf_pacf(np.diff(y)) if n >= 7 else {"max_lag": 0, "crit_95": 0.0, "rows": [], "lbq_overall_p": 1.0, "adf_p": None, "adf_stationary": None}

    can_season = (s >= 2) and (n >= 2 * s)

    # Determine additive vs multiplicative mode
    chosen_mode = mode.lower()
    if chosen_mode not in ("additive", "multiplicative", "auto"):
        chosen_mode = "auto"

    if chosen_mode == "multiplicative" and not multiplicative_valid:
        chosen_mode = "additive"
        mode_note = "Requested multiplicative mode requires strictly positive values (> 0); fell back to additive."
    elif chosen_mode == "auto":
        if not multiplicative_valid or not can_season:
            chosen_mode = "additive"
            mode_note = "Auto-selected Additive decomposition."
        else:
            cma_probe = _centered_ma(y, s)
            valid_idx = ~np.isnan(cma_probe)
            if valid_idx.sum() >= s:
                amp_corr = float(np.corrcoef(cma_probe[valid_idx], np.abs(y[valid_idx] - cma_probe[valid_idx]))[0, 1])
                ratio_span = float(np.max(cma_probe[valid_idx]) / max(1e-9, np.min(cma_probe[valid_idx])))
                if not np.isnan(amp_corr) and amp_corr > 0.35 and ratio_span > 1.25:
                    chosen_mode = "multiplicative"
                    mode_note = (
                        f"Auto-selected Multiplicative decomposition (seasonal amplitude scales with level: "
                        f"r={amp_corr:.2f}, level ratio={ratio_span:.2f})."
                    )
                else:
                    chosen_mode = "additive"
                    mode_note = "Auto-selected Additive decomposition (roughly constant seasonal amplitude)."
            else:
                chosen_mode = "additive"
                mode_note = "Auto-selected Additive decomposition."
    else:
        mode_note = f"User-selected {chosen_mode.title()} decomposition."

    is_mult = chosen_mode == "multiplicative"

    # --- Step 1: Seasonal Component (S_t) ---
    seasonal_indices: list[float] = []
    if can_season:
        cma = _centered_ma(y, s)
        valid = ~np.isnan(cma) & (np.abs(cma) > 1e-12 if is_mult else True)
        detrended_for_s = np.full(n, np.nan)
        if is_mult:
            detrended_for_s[valid] = y[valid] / cma[valid]
        else:
            detrended_for_s[valid] = y[valid] - cma[valid]

        raw_s = np.zeros(s, dtype=float)
        for k in range(s):
            bucket = detrended_for_s[k::s]
            bucket = bucket[~np.isnan(bucket)]
            raw_s[k] = float(np.mean(bucket)) if len(bucket) else (1.0 if is_mult else 0.0)

        if is_mult:
            mean_s = float(np.mean(raw_s))
            norm_s = raw_s / mean_s if abs(mean_s) > 1e-12 else np.ones(s)
            S = np.array([norm_s[i % s] for i in range(n)], dtype=float)
            deseason = y / np.where(np.abs(S) > 1e-12, S, 1.0)
        else:
            norm_s = raw_s - float(np.mean(raw_s))
            S = np.array([norm_s[i % s] for i in range(n)], dtype=float)
            deseason = y - S
        seasonal_indices = [round(float(v), 4) for v in norm_s]
    else:
        S = np.ones(n, dtype=float) if is_mult else np.zeros(n, dtype=float)
        deseason = y.copy()

    # --- Step 2: Secular Trend Component (T_t) on Deseasonalized series ---
    lin_res = stats.linregress(t, deseason)
    T_lin = lin_res.intercept + lin_res.slope * t
    r2_lin = float(lin_res.rvalue ** 2) if not np.isnan(lin_res.rvalue) else 0.0
    p_trend = float(lin_res.pvalue) if not np.isnan(lin_res.pvalue) else 1.0

    # Check quadratic trend curvature
    T = T_lin.copy()
    trend_form = "Linear"
    r2_quad = r2_lin
    if n >= 6:
        coeffs_q = np.polyfit(t, deseason, 2)
        T_q = np.polyval(coeffs_q, t)
        ss_tot = float(np.sum((deseason - np.mean(deseason)) ** 2))
        ss_res_q = float(np.sum((deseason - T_q) ** 2))
        r2_quad = 1.0 - ss_res_q / ss_tot if ss_tot > 1e-12 else 0.0
        # Adjusted R2 gain threshold so we don't overfit noisy short series
        adj_lin = 1.0 - (1.0 - r2_lin) * (n - 1) / max(1, n - 2)
        adj_q = 1.0 - (1.0 - r2_quad) * (n - 1) / max(1, n - 3)
        if adj_q - adj_lin > 0.08 and (not is_mult or np.min(T_q) > 0):
            T = T_q
            trend_form = "Quadratic"

    if is_mult and np.min(T) <= 0:
        # Guard against non-positive linear trend values in multiplicative decomposition
        T = np.maximum(T, 1e-6)

    # --- Step 3: Cyclical (C_t) & Irregular (I_t) ---
    cycle_win = max(3, min(5, (n // 3) | 1))
    TC = _smooth_complete(deseason, cycle_win)
    if is_mult:
        TC = np.maximum(TC, 1e-6)
        C = TC / T
        I = deseason / TC
    else:
        C = TC - T
        I = deseason - TC

    # --- Step 4: Statistical Presence / Missing Diagnostics for Each Component ---
    # A. Trend verdict
    spearman_r, spearman_p = stats.spearmanr(t, deseason)
    if np.isnan(spearman_r):
        spearman_r, spearman_p = 0.0, 1.0
    acf_lags = acf_info["rows"]
    lag1_acf = acf_lags[0]["acf"] if acf_lags else 0.0
    lag1_sig = acf_lags[0]["significant"] if acf_lags else False

    trend_strength = max(0.0, 1.0 - float(np.var(deseason - T) / max(1e-12, np.var(deseason))))
    has_trend = bool(
        (p_trend < 0.05 and max(r2_lin, r2_quad) >= 0.18)
        or (abs(float(spearman_r)) >= 0.55 and float(spearman_p) < 0.05)
        or (trend_strength >= 0.30 and lag1_sig and lag1_acf > 0.55)
    )
    trend_dir = "Upward" if lin_res.slope > 0 else ("Downward" if lin_res.slope < 0 else "Flat")
    trend_diag = {
        "name": "Secular Trend (T)",
        "present": has_trend,
        "status": "Present" if has_trend else "Missing",
        "strength": round(float(trend_strength), 4),
        "direction": trend_dir if has_trend else "Flat / None",
        "form": trend_form,
        "slope_per_period": round(float(lin_res.slope), 4),
        "r2": round(float(max(r2_lin, r2_quad)), 4),
        "p_value": round(float(p_trend), 5),
        "message": (
            f"Present ({trend_dir}, {trend_form} R²={max(r2_lin, r2_quad):.3f}, slope={lin_res.slope:+.3g}/period, p={p_trend:.4f})."
            if has_trend
            else f"Missing — Series has no statistically significant long-term trend (R²={r2_lin:.3f}, p={p_trend:.4f})."
        ),
    }

    # B. Seasonal verdict
    if not can_season:
        seasonal_strength = 0.0
        seasonal_p = None
        has_seasonal = False
        if s <= 1:
            s_msg = f"Missing — {freq_label} series (seasonal period s={s}) has no intra-year seasonal cycle."
        else:
            s_msg = f"Missing / Untestable — Need at least 2 full seasons ({2 * s} rows), got {n}."
    else:
        if is_mult:
            var_i = float(np.var(np.log(np.maximum(I, 1e-6))))
            var_si = float(np.var(np.log(np.maximum(S * I, 1e-6))))
            seasonal_test_arr = np.log(np.maximum(y / T, 1e-6))
        else:
            var_i = float(np.var(I))
            var_si = float(np.var(S + I))
            seasonal_test_arr = y - T

        seasonal_strength = max(0.0, 1.0 - var_i / max(1e-12, var_si))
        groups = [seasonal_test_arr[k::s] for k in range(s) if len(seasonal_test_arr[k::s]) >= 2]
        if len(groups) >= 2:
            _, p_val_anova = stats.f_oneway(*groups)
            seasonal_p = 1.0 if np.isnan(p_val_anova) else float(p_val_anova)
        else:
            seasonal_p = 1.0

        acf_at_s = next((row for row in acf_lags if row["lag"] == s), None)
        sig_lag_s = bool(acf_at_s and acf_at_s["significant"] and acf_at_s["acf"] > 0.2)
        has_seasonal = bool(
            (seasonal_strength >= 0.22 and seasonal_p < 0.05)
            or (seasonal_strength >= 0.35)
            or (sig_lag_s and seasonal_strength >= 0.15)
        )

        peak_idx = int(np.argmax(seasonal_indices)) + 1
        trough_idx = int(np.argmin(seasonal_indices)) + 1
        if has_seasonal:
            s_msg = (
                f"Present (period s={s}, strength F_S={seasonal_strength:.2f}, ANOVA p={seasonal_p:.4f}; "
                f"peak season #{peak_idx} = {seasonal_indices[peak_idx - 1]:.3f}, "
                f"trough #{trough_idx} = {seasonal_indices[trough_idx - 1]:.3f})."
            )
        else:
            s_msg = (
                f"Missing — No consistent repeating pattern at period s={s} "
                f"(strength F_S={seasonal_strength:.2f}, ANOVA p={seasonal_p:.4f})."
            )

    seasonal_diag = {
        "name": "Seasonal Variation (S)",
        "present": has_seasonal,
        "status": "Present" if has_seasonal else "Missing",
        "period": int(s),
        "strength": round(float(seasonal_strength), 4),
        "p_value": round(float(seasonal_p), 5) if seasonal_p is not None else None,
        "indices": seasonal_indices,
        "message": s_msg,
    }

    # C. Cyclical verdict
    min_for_cycle = max(8, 2 * s if s > 1 else 8)
    if n < min_for_cycle:
        has_cycle = False
        cyc_strength = 0.0
        c_msg = f"Missing / Insufficient Data — Need at least {min_for_cycle} observations to separate multi-period cycles from noise (have {n})."
    else:
        if is_mult:
            c_dev = np.log(np.maximum(C, 1e-6))
            i_dev = np.log(np.maximum(I, 1e-6))
            ci_dev = c_dev + i_dev
        else:
            c_dev = C
            i_dev = I
            ci_dev = C + I

        cyc_strength = max(0.0, 1.0 - float(np.var(i_dev)) / max(1e-12, float(np.var(ci_dev))))
        # Check persistence of cyclical swings via lag-1 autocorrelation of C
        c_acf1 = float(np.corrcoef(c_dev[:-1], c_dev[1:])[0, 1]) if np.std(c_dev) > 1e-12 else 0.0
        if np.isnan(c_acf1):
            c_acf1 = 0.0
        # Amplitude relative to mean level
        rel_amp = float(np.std(C) / max(1e-9, abs(np.mean(y)))) if not is_mult else float(np.std(C))
        has_cycle = bool(cyc_strength >= 0.30 and c_acf1 >= 0.45 and rel_amp >= 0.015)
        if has_cycle:
            c_msg = (
                f"Present (multi-period wave around trend; cyclical variance share={cyc_strength:.2f}, "
                f"lag-1 persistence={c_acf1:.2f})."
            )
        else:
            c_msg = (
                f"Missing — Variations around the trend-seasonal baseline lack sustained multi-period cycles "
                f"(cyclical share={cyc_strength:.2f}, persistence={c_acf1:.2f})."
            )

    cyclical_diag = {
        "name": "Cyclical Variation (C)",
        "present": has_cycle,
        "status": "Present" if has_cycle else "Missing",
        "strength": round(float(cyc_strength), 4),
        "message": c_msg,
    }

    # D. Irregular / Random verdict
    if is_mult:
        irr_share = float(np.var(np.log(np.maximum(I, 1e-6))) / max(1e-12, np.var(np.log(np.maximum(y, 1e-6)))))
    else:
        irr_share = float(np.var(I) / max(1e-12, np.var(y)))
    try:
        lb_i = acorr_ljungbox(I, lags=[min(max(2, n // 3), 10)], return_df=True)
        irr_lbq_p = float(lb_i["lb_pvalue"].iloc[0])
    except Exception:
        irr_lbq_p = 1.0

    has_irregular = bool(irr_share >= 0.005)
    irr_white_noise = bool(irr_lbq_p >= 0.05)
    irr_diag = {
        "name": "Irregular / Random (I)",
        "present": has_irregular,
        "status": "Present" if has_irregular else "Negligible",
        "variance_share": round(float(min(1.0, irr_share)), 4),
        "white_noise_p": round(float(irr_lbq_p), 4),
        "is_white_noise": irr_white_noise,
        "message": (
            f"Present ({min(100.0, irr_share * 100):.1f}% of variance; "
            f"{'residuals behave like white noise' if irr_white_noise else 'leftover autocorrelation remains — ARIMA can exploit it'}, LBQ p={irr_lbq_p:.3f})."
        ),
    }

    # --- Step 5: Model Recommendations ---
    any_sig_acf = any(r["significant"] for r in acf_lags[: min(10, len(acf_lags))])
    missing_list = [d["name"] for d in (trend_diag, seasonal_diag, cyclical_diag) if not d["present"]]

    recommendations: list[dict[str, Any]] = []
    if not has_trend and not has_seasonal:
        if not any_sig_acf:
            primary_family = "Single Exponential Smoothing (SES)"
            primary_reason = (
                "Both Trend and Seasonality are missing, and ACF shows weak/white-noise dependence. "
                "Single Exponential Smoothing (alpha) with small alpha or simple ARMA is safest."
            )
        else:
            primary_family = "Single Exponential Smoothing (SES)"
            primary_reason = (
                "Trend and Seasonality are missing, while recent level shifts exist. "
                "Single Exponential Smoothing (alpha) and ARMA/ARIMA(p,0,q) are ideal."
            )
        ses_verdict, holt_verdict, hw_verdict, rat_verdict = "Recommended", "Alternative", "Not Suitable", "Not Suitable"
        arima_verdict = "Recommended" if any_sig_acf else "Alternative"
    elif has_trend and not has_seasonal:
        primary_family = "Double Exponential Smoothing (Holt)"
        primary_reason = (
            f"Trend is Present ({trend_dir}, R²={trend_diag['r2']:.2f}) while Seasonality is Missing. "
            "Double Exponential Smoothing (level alpha + trend beta) or ARIMA(p,d>=1,q) matches this pattern."
        )
        ses_verdict, holt_verdict, hw_verdict, rat_verdict = "Not Suitable", "Recommended", "Not Suitable", "Alternative"
        arima_verdict = "Recommended"
    elif has_trend and has_seasonal:
        primary_family = "Triple Exponential Smoothing (Holt-Winters)"
        primary_reason = (
            f"Both Trend ({trend_dir}) and Seasonality (s={s}) are Present. "
            "Triple Exponential Smoothing (Holt-Winters: alpha, beta, gamma), Ratio-to-Trend (RAT), and SARIMA are best suited."
        )
        ses_verdict, holt_verdict, hw_verdict, rat_verdict = "Not Suitable", "Alternative", "Recommended", "Recommended"
        arima_verdict = "Recommended"
    else:  # No trend, seasonal present
        primary_family = "Triple Exponential Smoothing (Holt-Winters)"
        primary_reason = (
            f"Seasonality (s={s}) is Present while long-term Trend is Missing. "
            "Holt-Winters (small beta), Ratio-to-Trend (RAT), and SARIMA fit seasonal oscillations cleanly."
        )
        ses_verdict, holt_verdict, hw_verdict, rat_verdict = "Not Suitable", "Not Suitable", "Recommended", "Recommended"
        arima_verdict = "Recommended"

    recommendations = [
        {
            "family": "Single Exponential Smoothing (SES)",
            "key": "ses",
            "params": "alpha (level)",
            "verdict": ses_verdict,
            "reason": "Tracks shifting level without trend or seasonality." if ses_verdict == "Recommended" else "Lags behind sustained trends or seasonal swings.",
        },
        {
            "family": "Double Exponential Smoothing (Holt)",
            "key": "holt",
            "params": "alpha (level), beta (trend)",
            "verdict": holt_verdict,
            "reason": "Captures level + trend cleanly with alpha and beta." if holt_verdict != "Not Suitable" else "Does not model repeating seasonal swings.",
        },
        {
            "family": "Triple Exponential Smoothing (Holt-Winters)",
            "key": "holt_winters",
            "params": "alpha (level), beta (trend), gamma (seasonal)",
            "verdict": hw_verdict,
            "reason": f"Models level, trend, and s={s} seasonality jointly." if can_season else f"Unavailable/unneeded because seasonality is missing (s={s}, n={n}).",
        },
        {
            "family": "Ratio-to-Trend (RAT) & Ratio-to-MA",
            "key": "rat",
            "params": "Trend curve (Linear/Quad/Exp) + Seasonal Indices",
            "verdict": rat_verdict,
            "reason": "Decomposes into Trend x Seasonal indices explicitly; works best when Trend and/or Seasonality are structured." if can_season else "Reduces to Regression Trend model without seasonal indices when s=1.",
        },
        {
            "family": "ARIMA / SARIMA (Box-Jenkins)",
            "key": "arima",
            "params": "(p, d, q)(P, D, Q)_s",
            "verdict": arima_verdict,
            "reason": "Exploits autocorrelation, differencing (d), and seasonal lags directly." if n >= 8 else "Works best with >= 10 observations.",
        },
    ]

    return {
        "mode": chosen_mode,
        "mode_note": mode_note,
        "n": int(n),
        "seasonal_period": int(s),
        "can_season": bool(can_season),
        "labels": labels,
        "series": {
            "actual": [round(float(v), 6) for v in y],
            "trend": [round(float(v), 6) for v in T],
            "seasonal": [round(float(v), 6) for v in S],
            "cyclical": [round(float(v), 6) for v in C],
            "irregular": [round(float(v), 6) for v in I],
            "deseasonalized": [round(float(v), 6) for v in deseason],
        },
        "components": [trend_diag, seasonal_diag, cyclical_diag, irr_diag],
        "missing_components": missing_list,
        "acf_pacf": acf_info,
        "acf_pacf_diff": acf_diff_info,
        "primary_recommendation": {
            "family": primary_family,
            "reason": primary_reason,
        },
        "model_guidance": recommendations,
    }
