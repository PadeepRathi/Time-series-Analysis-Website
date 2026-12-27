"""Stage 1: Time-series cleaning, standardization, gap filling, and outlier handling."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _coerce_numeric(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip currency/formatting artifacts and parse numeric values."""
    if pd.api.types.is_numeric_dtype(series):
        out = pd.to_numeric(series, errors="coerce")
        return out.astype(float), 0

    raw_str = series.astype(str).str.strip()
    has_artifact = raw_str.str.contains(r"[$€£₹,%]", regex=True, na=False)
    cleaned = (
        raw_str.str.replace(r"[,$€£₹%\s]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "-": np.nan})
    )
    out = pd.to_numeric(cleaned, errors="coerce").astype(float)
    artifact_count = int((has_artifact & out.notna()).sum())
    return out, artifact_count


def _fast_parse_datetime(raw_col: pd.Series) -> pd.Series:
    """Parse datetimes fast by trying a detected uniform format before format='mixed'."""
    if pd.api.types.is_datetime64_any_dtype(raw_col):
        return raw_col
    sample = raw_col.dropna().astype(str).str.strip().head(50)
    if len(sample) > 0:
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y", "%Y-%m", "%Y-%m-%d %H:%M:%S"):
            probe = pd.to_datetime(sample, format=fmt, errors="coerce")
            if probe.notna().mean() >= 0.9:
                full = pd.to_datetime(raw_col, format=fmt, errors="coerce")
                if full.notna().mean() >= 0.65:
                    return full
    return pd.to_datetime(raw_col, errors="coerce", format="mixed")


def _parse_subperiod(val: Any) -> tuple[str, int] | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    m = re.match(r"^Q([1-4])$", s, re.I)
    if m:
        return ("Q", int(m.group(1)))
    if s.lower() in _MONTH_MAP:
        return ("M", _MONTH_MAP[s.lower()])
    try:
        num = int(float(s))
        if 1 <= num <= 4:
            return ("Q_or_num", num)
        if 1 <= num <= 12:
            return ("M_or_num", num)
        return ("N", num)
    except ValueError:
        return None


def _build_time_index(
    df: pd.DataFrame,
    time_col: str,
    subperiod_col: str | None = None,
) -> tuple[pd.Series, pd.Series, str, int, list[dict[str, Any]]]:
    """Parse timestamps/periods into sortable keys, labels, inferred frequency & period s.

    Returns (sort_keys, labels, freq_label, default_s, log_items).
    """
    logs: list[dict[str, Any]] = []
    n = len(df)

    if not time_col or time_col == "__index__" or time_col not in df.columns:
        keys = pd.Series(np.arange(1, n + 1, dtype=int))
        labels = keys.map(lambda k: f"t={k}")
        logs.append({
            "step": "Time Index",
            "status": "info",
            "detail": f"No time column selected; assigned sequential index t = 1..{n}.",
            "count": n,
        })
        return keys, labels, "Sequential", 1, logs

    # Case 1: Year + Quarter/Month composite (forward-fills blank Year cells)
    if subperiod_col and subperiod_col in df.columns and subperiod_col != time_col:
        yr_raw = pd.to_numeric(df[time_col], errors="coerce")
        blank_years = int(yr_raw.isna().sum())
        yr_filled = yr_raw.ffill()
        if blank_years > 0 and yr_filled.notna().sum() == len(df):
            logs.append({
                "step": "Year Forward-Fill",
                "status": "cleaned",
                "detail": f"Forward-filled {blank_years} blank '{time_col}' cells paired with '{subperiod_col}'.",
                "count": blank_years,
            })

        parsed_subs = [_parse_subperiod(v) for v in df[subperiod_col]]
        kinds = {p[0] for p in parsed_subs if p is not None}
        max_sub = max((p[1] for p in parsed_subs if p is not None), default=1)
        is_quarterly = ("Q" in kinds or ("Q_or_num" in kinds and max_sub <= 4 and "quarter" in subperiod_col.lower())) or max_sub <= 4
        is_monthly = (not is_quarterly) and (max_sub <= 12)

        keys_list: list[Any] = []
        labels_list: list[str] = []
        valid_years = yr_filled.dropna()
        calendar_years = bool(len(valid_years) and (valid_years >= 100).all())
        for y, sp in zip(yr_filled, parsed_subs):
            if pd.isna(y) or sp is None:
                keys_list.append(pd.NaT if calendar_years else np.nan)
                labels_list.append("")
                continue
            yi = int(round(float(y)))
            si = sp[1]
            if is_quarterly and 1 <= si <= 4:
                if calendar_years:
                    keys_list.append(pd.Timestamp(year=yi, month=(si - 1) * 3 + 1, day=1))
                    labels_list.append(f"{yi}-Q{si}")
                else:
                    keys_list.append(float(yi * 4 + si))
                    labels_list.append(f"Y{yi}-Q{si}")
            elif is_monthly and 1 <= si <= 12:
                if calendar_years:
                    keys_list.append(pd.Timestamp(year=yi, month=si, day=1))
                    labels_list.append(f"{yi}-{si:02d}")
                else:
                    keys_list.append(float(yi * 12 + si))
                    labels_list.append(f"Y{yi}-M{si:02d}")
            else:
                keys_list.append(pd.NaT if calendar_years else np.nan)
                labels_list.append("")

        keys_ser = pd.Series(pd.to_datetime(keys_list, errors="coerce")) if calendar_years else pd.Series(keys_list, dtype=float)
        freq_label = "Quarterly" if is_quarterly else ("Monthly" if is_monthly else "Custom")
        default_s = 4 if is_quarterly else (12 if is_monthly else 1)
        return keys_ser, pd.Series(labels_list), freq_label, default_s, logs

    raw_col = df[time_col]

    # Case 2: Pure 4-digit Years
    yr_num = pd.to_numeric(raw_col, errors="coerce")
    if yr_num.notna().mean() >= 0.8 and ((yr_num.dropna() >= 1800) & (yr_num.dropna() <= 2200) & (yr_num.dropna() % 1 == 0)).mean() >= 0.85:
        keys = pd.to_datetime(yr_num.round().astype("Int64").astype(str) + "-01-01", errors="coerce")
        labels = yr_num.map(lambda v: str(int(round(v))) if pd.notna(v) else "")
        return keys, labels, "Annual", 1, logs

    # Case 2b: Fiscal / Academic Years like 1989-90, 1999-00, 2000-01 (check BEFORE to_datetime!)
    s_col = raw_col.astype(str).str.strip()
    fy_match = s_col.str.extract(r"^(\d{4})\s*[-/]\s*(\d{2,4})$")
    if fy_match[0].notna().mean() >= 0.7:
        # Confirm it looks like YYYY-YY fiscal spans (second part == (y1+1)%100 or > 12) rather than YYYY-MM
        y1_vals = pd.to_numeric(fy_match[0], errors="coerce")
        y2_raw = fy_match[1].dropna()
        looks_fiscal = bool(
            len(y2_raw) > 0
            and (
                y2_raw.astype(int).gt(12).any()
                or (
                    ((y1_vals.dropna().astype(int) + 1) % 100)
                    == pd.to_numeric(fy_match.loc[y1_vals.notna(), 1], errors="coerce").astype(int)
                ).mean()
                >= 0.7
            )
        )
        if looks_fiscal:
            keys = pd.to_datetime(y1_vals.round().astype("Int64").astype(str) + "-01-01", errors="coerce")
            labels = s_col.where(fy_match[0].notna(), "")
            return keys, labels, "Annual", 1, logs

    # Case 3: Pure Numeric Period Index (1, 2, 3, ... — check BEFORE pd.to_datetime so ints aren't parsed as nanoseconds!)
    if pd.api.types.is_numeric_dtype(raw_col) or yr_num.notna().mean() >= 0.8:
        keys = yr_num.astype(float)
        labels = yr_num.map(lambda v: f"{int(v)}" if pd.notna(v) and float(v).is_integer() else (f"{v}" if pd.notna(v) else ""))
        return keys, labels, "Numeric Period", 1, logs

    # Case 4: Quarter string like 2020Q1 / 2020-Q1
    q_match = s_col.str.extract(r"^(\d{4})\s*[-/]?\s*Q([1-4])$", flags=re.I)
    if q_match[0].notna().mean() >= 0.7:
        keys_list = []
        labels_list = []
        for y, q in zip(q_match[0], q_match[1]):
            if pd.isna(y) or pd.isna(q):
                keys_list.append(pd.NaT)
                labels_list.append("")
            else:
                keys_list.append(pd.Timestamp(year=int(y), month=(int(q) - 1) * 3 + 1, day=1))
                labels_list.append(f"{y}-Q{q}")
        return pd.Series(pd.to_datetime(keys_list)), pd.Series(labels_list), "Quarterly", 4, logs

    # Case 5: Standard Datetime strings
    dt = _fast_parse_datetime(raw_col)
    if dt.notna().mean() >= 0.65:
        diffs = dt.dropna().sort_values().diff().dropna().dt.days
        med_days = float(diffs.median()) if len(diffs) else 30.0
        if med_days >= 330:
            freq_label, default_s = "Annual", 1
            labels = dt.dt.strftime("%Y").fillna("")
        elif 80 <= med_days <= 105:
            freq_label, default_s = "Quarterly", 4
            labels = dt.dt.to_period("Q").astype(str)
        elif 26 <= med_days <= 35:
            freq_label, default_s = "Monthly", 12
            labels = dt.dt.strftime("%Y-%m").fillna("")
        elif 6 <= med_days <= 8:
            freq_label, default_s = "Weekly", 52
            labels = dt.dt.strftime("%Y-%m-%d").fillna("")
        elif med_days <= 2:
            freq_label, default_s = "Daily", 7
            labels = dt.dt.strftime("%Y-%m-%d").fillna("")
        else:
            freq_label, default_s = "Irregular Date", 1
            labels = dt.dt.strftime("%Y-%m-%d").fillna("")
        return dt, labels, freq_label, default_s, logs

    # Fallback sequential
    keys = pd.Series(np.arange(1, n + 1, dtype=int))
    labels = raw_col.astype(str)
    logs.append({
        "step": "Time Parse Fallback",
        "status": "warning",
        "detail": f"Could not parse '{time_col}' as calendar dates; preserved row order as sequential periods.",
        "count": n,
    })
    return keys, labels, "Sequential", 1, logs


def _format_grid_label(ts: pd.Timestamp, freq_label: str) -> str:
    if freq_label == "Annual":
        return ts.strftime("%Y")
    if freq_label == "Quarterly":
        return f"{ts.year}-Q{(ts.month - 1) // 3 + 1}"
    if freq_label == "Monthly":
        return ts.strftime("%Y-%m")
    return ts.strftime("%Y-%m-%d")


def clean_time_series(
    df: pd.DataFrame,
    *,
    time_col: str,
    value_col: str,
    subperiod_col: str | None = None,
    seasonal_period: int | None = None,
    duplicate_strategy: str = "mean",
    missing_strategy: str = "linear",
    outlier_strategy: str = "flag",
    fill_calendar_gaps: bool = True,
) -> dict[str, Any]:
    """Run Stage 1 cleaning and return cleaned records plus an exact audit log."""
    if value_col not in df.columns:
        raise ValueError(f"Value column '{value_col}' not found in dataset.")

    cleaning_log: list[dict[str, Any]] = []
    raw_row_count = int(len(df))

    keys, labels, freq_label, default_s, parse_logs = _build_time_index(df, time_col, subperiod_col)
    cleaning_log.extend(parse_logs)

    vals, artifact_count = _coerce_numeric(df[value_col])
    if artifact_count > 0:
        cleaning_log.append({
            "step": "Numeric Formatting Cleaned",
            "status": "cleaned",
            "detail": f"Stripped currency/comma/percent formatting from {artifact_count} value(s) in '{value_col}'.",
            "count": artifact_count,
        })

    work = pd.DataFrame({
        "key": keys,
        "label": labels,
        "raw_value": df[value_col].astype(object).where(pd.notna(df[value_col]), None),
        "value": vals,
    })

    # 1. Drop invalid/unparseable timestamps
    invalid_ts = int(work["key"].isna().sum())
    if invalid_ts > 0:
        cleaning_log.append({
            "step": "Invalid Timestamps Removed",
            "status": "cleaned",
            "detail": f"Removed {invalid_ts} row(s) with missing or unparseable timestamps.",
            "count": invalid_ts,
        })
        work = work[work["key"].notna()].reset_index(drop=True)

    if len(work) < 4:
        raise ValueError(f"At least 4 valid time-series points are required after timestamp parsing (found {len(work)}).")

    # 2. Sort chronologically
    is_sorted = bool(work["key"].is_monotonic_increasing)
    if not is_sorted:
        work = work.sort_values("key", kind="mergesort").reset_index(drop=True)
        cleaning_log.append({
            "step": "Chronological Sorting",
            "status": "cleaned",
            "detail": "Input rows were out of chronological order and have been sorted ascending.",
            "count": len(work),
        })
    else:
        cleaning_log.append({
            "step": "Chronological Order",
            "status": "ok",
            "detail": "Timestamps were already in chronological order.",
            "count": 0,
        })

    # 2b. Trim leading/trailing placeholder rows where target value is NaN (e.g. forecast row at bottom)
    last_valid_idx = work["value"].last_valid_index()
    first_valid_idx = work["value"].first_valid_index()
    if last_valid_idx is not None and last_valid_idx < len(work) - 1:
        trimmed_tail = int(len(work) - 1 - last_valid_idx)
        work = work.iloc[: last_valid_idx + 1].reset_index(drop=True)
        cleaning_log.append({
            "step": "Trailing Blank Targets Trimmed",
            "status": "cleaned",
            "detail": f"Removed {trimmed_tail} trailing row(s) with empty target values (e.g., forecast placeholder rows).",
            "count": trimmed_tail,
        })
    if first_valid_idx is not None and first_valid_idx > 0:
        trimmed_head = int(first_valid_idx)
        work = work.iloc[first_valid_idx:].reset_index(drop=True)
        cleaning_log.append({
            "step": "Leading Blank Targets Trimmed",
            "status": "cleaned",
            "detail": f"Removed {trimmed_head} leading row(s) with empty target values (e.g., initialization row).",
            "count": trimmed_head,
        })

    # 3. Duplicate timestamps
    dup_mask = work.duplicated(subset=["key"], keep=False)
    dup_groups = int(work.loc[dup_mask, "key"].nunique())
    dup_extra_rows = int(work.duplicated(subset=["key"], keep="first").sum())
    if dup_extra_rows > 0:
        agg_fn = duplicate_strategy if duplicate_strategy in ("mean", "sum", "first", "last") else "mean"
        work["was_duplicate"] = dup_mask
        grouped = (
            work.groupby("key", sort=True, as_index=False)
            .agg(
                label=("label", "first"),
                raw_value=("raw_value", "first"),
                value=("value", agg_fn),
                was_duplicate=("was_duplicate", "any"),
            )
        )
        work = grouped
        cleaning_log.append({
            "step": "Duplicate Timestamps Resolved",
            "status": "cleaned",
            "detail": f"Merged {dup_extra_rows} duplicate row(s) across {dup_groups} timestamp(s) using '{agg_fn}'.",
            "count": dup_extra_rows,
        })
    else:
        work["was_duplicate"] = False
        cleaning_log.append({
            "step": "Duplicate Check",
            "status": "ok",
            "detail": "No duplicate timestamps detected.",
            "count": 0,
        })

    # 4. Calendar gap completion (for regular datetime grids)
    work["was_gap_inserted"] = False
    is_dt = pd.api.types.is_datetime64_any_dtype(work["key"])
    freq_alias_map = {
        "Annual": "YS",
        "Quarterly": "QS",
        "Monthly": "MS",
        "Weekly": "W",
        "Daily": "D",
    }
    if fill_calendar_gaps and is_dt and freq_label in freq_alias_map and len(work) >= 3:
        alias = freq_alias_map[freq_label]
        try:
            full_grid = pd.date_range(work["key"].min(), work["key"].max(), freq=alias)
            if freq_label == "Weekly":
                # Keep original weekday anchor if regular weekly
                wd = work["key"].iloc[0].day_name()[:3].upper()
                full_grid = pd.date_range(work["key"].min(), work["key"].max(), freq=f"W-{wd}")
            if len(full_grid) > len(work) and len(full_grid) <= len(work) * 3 and set(work["key"]).issubset(set(full_grid)):
                grid_df = pd.DataFrame({"key": full_grid})
                merged = grid_df.merge(work, on="key", how="left")
                inserted = int(merged["label"].isna().sum())
                if inserted > 0:
                    merged["was_gap_inserted"] = merged["label"].isna()
                    merged["was_duplicate"] = merged["was_duplicate"].fillna(False)
                    merged["label"] = [
                        lbl if pd.notna(lbl) and lbl else _format_grid_label(ts, freq_label)
                        for lbl, ts in zip(merged["label"], merged["key"])
                    ]
                    work = merged
                    cleaning_log.append({
                        "step": "Missing Calendar Gaps Inserted",
                        "status": "cleaned",
                        "detail": f"Inserted {inserted} missing {freq_label.lower()} period(s) into the regular time grid.",
                        "count": inserted,
                    })
        except Exception:
            pass

    # 5. Missing values imputation
    work["was_missing_imputed"] = work["value"].isna()
    missing_count = int(work["value"].isna().sum())
    s_eff = int(seasonal_period) if seasonal_period and seasonal_period >= 1 else default_s

    if missing_count > 0:
        strat = missing_strategy
        if strat == "drop":
            work = work[work["value"].notna()].reset_index(drop=True)
            cleaning_log.append({
                "step": "Missing Values Dropped",
                "status": "cleaned",
                "detail": f"Dropped {missing_count} row(s) with missing target values.",
                "count": missing_count,
            })
        else:
            if strat == "seasonal_mean" and s_eff >= 2:
                vals_arr = work["value"].to_numpy(dtype=float)
                for idx in range(len(vals_arr)):
                    if np.isnan(vals_arr[idx]):
                        same_season = vals_arr[idx % s_eff :: s_eff]
                        valid = same_season[~np.isnan(same_season)]
                        if len(valid) > 0:
                            vals_arr[idx] = float(np.mean(valid))
                work["value"] = pd.Series(vals_arr).interpolate(method="linear").bfill().ffill()
            elif strat == "ffill":
                work["value"] = work["value"].ffill().bfill()
            elif strat == "bfill":
                work["value"] = work["value"].bfill().ffill()
            elif strat == "median":
                work["value"] = work["value"].fillna(float(work["value"].median()))
            else:
                work["value"] = work["value"].interpolate(method="linear").bfill().ffill()
            cleaning_log.append({
                "step": "Missing Values Imputed",
                "status": "cleaned",
                "detail": f"Filled {missing_count} missing value(s) using '{strat}' strategy.",
                "count": missing_count,
            })
    else:
        cleaning_log.append({
            "step": "Missing Values Check",
            "status": "ok",
            "detail": "Zero missing target values found.",
            "count": 0,
        })

    if len(work) < 4:
        raise ValueError(f"Only {len(work)} observations remain after cleaning; at least 4 are needed.")

    # 6. Outlier detection (IQR + Modified Z-score on detrended or first-differenced + raw series)
    y = work["value"].to_numpy(dtype=float)
    t_idx = np.arange(len(y), dtype=float)
    # Detrend linearly first so strong trends aren't falsely flagged as outliers!
    slope, intercept = np.polyfit(t_idx, y, 1)
    resid = y - (intercept + slope * t_idx)
    med_r = float(np.median(resid))
    mad_r = float(np.median(np.abs(resid - med_r)))
    scale_r = 1.4826 * mad_r if mad_r > 1e-12 else float(np.std(resid))

    q1, q3 = np.percentile(resid, [25, 75])
    iqr = q3 - q1
    if scale_r > 1e-12:
        mod_z = np.abs(resid - med_r) / scale_r
        outlier_mask = (mod_z > 3.5) & ((resid < q1 - 1.5 * iqr) | (resid > q3 + 1.5 * iqr) if iqr > 1e-12 else True)
    else:
        outlier_mask = np.zeros(len(y), dtype=bool)

    work["label"] = work["label"].fillna("").astype(str)
    work["is_outlier"] = outlier_mask
    work["was_outlier_adjusted"] = False
    outlier_count = int(outlier_mask.sum())

    if outlier_count > 0:
        out_labels = [str(x) for x in work.loc[outlier_mask, "label"].tolist()[:5]]
        if outlier_strategy == "winsorize":
            lo = (intercept + slope * t_idx) + (med_r - 3.0 * scale_r)
            hi = (intercept + slope * t_idx) + (med_r + 3.0 * scale_r)
            y_adj = np.where(outlier_mask, np.clip(y, lo, hi), y)
            work["value"] = y_adj
            work["was_outlier_adjusted"] = outlier_mask
            cleaning_log.append({
                "step": "Outliers Winsorized",
                "status": "cleaned",
                "detail": f"Capped {outlier_count} outlier(s) ({', '.join(out_labels)}) to 3.0 MAD bounds.",
                "count": outlier_count,
            })
        elif outlier_strategy == "interpolate":
            s_out = work["value"].mask(outlier_mask).interpolate(method="linear").bfill().ffill()
            work["value"] = s_out
            work["was_outlier_adjusted"] = outlier_mask
            cleaning_log.append({
                "step": "Outliers Replaced",
                "status": "cleaned",
                "detail": f"Interpolated {outlier_count} outlier(s) ({', '.join(out_labels)}).",
                "count": outlier_count,
            })
        else:
            cleaning_log.append({
                "step": "Outliers Flagged",
                "status": "warning",
                "detail": f"Flagged {outlier_count} statistical outlier(s) at {', '.join(out_labels)} (kept raw values; switch Outlier Policy if you want auto-smoothing).",
                "count": outlier_count,
            })
    else:
        cleaning_log.append({
            "step": "Outlier Check",
            "status": "ok",
            "detail": "No extreme detrended outliers detected (Modified Z > 3.5).",
            "count": 0,
        })

    final_vals = work["value"].to_numpy(dtype=float)
    min_val = float(np.min(final_vals))
    max_val = float(np.max(final_vals))
    mean_val = float(np.mean(final_vals))
    std_val = float(np.std(final_vals, ddof=1)) if len(final_vals) > 1 else 0.0
    mult_valid = bool(min_val > 0.0)

    if not mult_valid:
        cleaning_log.append({
            "step": "Positivity Check",
            "status": "warning",
            "detail": f"Minimum cleaned value is {min_val:.4g} (<= 0). Multiplicative decomposition & Holt-Winters Multiplicative will be skipped; Additive models will be used.",
            "count": int((final_vals <= 0).sum()),
        })

    lbl_list = work["label"].tolist()
    raw_list = work["raw_value"].tolist()
    val_list = np.round(final_vals, 6).tolist()
    dup_list = work["was_duplicate"].astype(bool).tolist()
    gap_list = work["was_gap_inserted"].astype(bool).tolist()
    imp_list = work["was_missing_imputed"].astype(bool).tolist()
    oadj_list = work["was_outlier_adjusted"].astype(bool).tolist()
    oflg_list = work["is_outlier"].astype(bool).tolist()

    cleaned_records: list[dict[str, Any]] = []
    for i, (lbl, rv, v, d, g, imp, oa, of) in enumerate(
        zip(lbl_list, raw_list, val_list, dup_list, gap_list, imp_list, oadj_list, oflg_list)
    ):
        flags = []
        if d:
            flags.append("merged_duplicate")
        if g:
            flags.append("gap_inserted")
        if imp:
            flags.append("imputed")
        if oa:
            flags.append("outlier_adjusted")
        elif of:
            flags.append("outlier_flagged")
        cleaned_records.append({
            "t": i + 1,
            "label": str(lbl),
            "raw_value": None if rv is None else str(rv),
            "value": float(v),
            "flags": flags,
        })

    return {
        "raw_row_count": raw_row_count,
        "cleaned_count": len(cleaned_records),
        "freq_label": freq_label,
        "seasonal_period": s_eff,
        "multiplicative_valid": mult_valid,
        "summary": {
            "min": round(min_val, 4),
            "max": round(max_val, 4),
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "duplicates_resolved": dup_extra_rows,
            "missing_imputed": missing_count if missing_strategy != "drop" else 0,
            "gaps_inserted": int(work["was_gap_inserted"].sum()),
            "outliers_detected": outlier_count,
        },
        "cleaning_log": cleaning_log,
        "labels": [r["label"] for r in cleaned_records],
        "values": [float(r["value"]) for r in cleaned_records],
        "records": cleaned_records,
    }
