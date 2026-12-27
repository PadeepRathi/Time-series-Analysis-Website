"""Input/output helpers and built-in sample datasets for Time Series Studio."""

from __future__ import annotations

import io
import os
import re
from typing import Any

import numpy as np
import pandas as pd


SAMPLE_DATASETS: dict[str, dict[str, Any]] = {
    "messy_retail": {
        "name": "Messy Monthly Retail Sales (Needs Cleaning + Trend & Seasonality)",
        "description": (
            "36 months with missing values, duplicate date rows, unsorted dates, "
            "a formatting artifact ($1,240), and a single spike outlier — demonstrates Stage 1-3."
        ),
        "recommended_scenario": "All 3 Stages (Cleaning -> Decomposition -> HW / RAT / SARIMA)",
    },
    "oil_production": {
        "name": "Annual Oil Production (Stationary / Level Shift -> Single Exp. Smoothing)",
        "description": "12 annual observations with shifting level and no trend or seasonality.",
        "recommended_scenario": "No Trend & No Seasonality -> Single Exponential Smoothing (alpha)",
    },
    "watch_manufacturing": {
        "name": "Annual Watch Production (Strong Trend, No Seasonality -> Double Exp. Smoothing)",
        "description": "30 annual observations with clear upward trend and no seasonal cycle.",
        "recommended_scenario": "Trend Only -> Double Exponential Smoothing (alpha, beta)",
    },
    "quarterly_saws": {
        "name": "Quarterly Tool Sales (Trend + Seasonality -> Triple Exp. Smoothing / RAT)",
        "description": "28 quarterly observations (7 years) with strong Q1/Q4 peaks and growth trend.",
        "recommended_scenario": "Trend + Seasonality -> Holt-Winters (alpha, beta, gamma) / RAT",
    },
    "cyclic_demand": {
        "name": "Monthly Cyclic Demand (Trend + Seasonality + Business Cycle)",
        "description": "60 monthly observations with trend, 12-month seasonality, and a 2.5-year cycle.",
        "recommended_scenario": "All 4 Components -> Holt-Winters / Ratio-to-Trend / SARIMA",
    },
}


def get_sample_dataframe(sample_id: str) -> pd.DataFrame:
    """Return a clean or intentionally messy sample DataFrame by ID."""
    if sample_id == "oil_production":
        years = list(range(1996, 2008))
        vals = [446.7, 454.5, 455.7, 423.6, 456.3, 440.6, 425.3, 485.1, 506.0, 526.8, 514.3, 494.2]
        return pd.DataFrame({"Year": years, "Oil_Production_Mbbl": vals})

    if sample_id == "watch_manufacturing":
        years = list(range(1968, 1998))
        vals = [
            8178, 8844, 9251, 10006, 10991, 12306, 13101, 13639, 17224, 17946,
            17514, 25195, 27357, 30020, 35883, 38828, 40715, 44282, 50251, 53794,
            55972, 57242, 52345, 50838, 54559, 49800, 52100, 55400, 58900, 62300,
        ]
        return pd.DataFrame({"Year": years, "Units_Produced": vals})

    if sample_id == "quarterly_saws":
        rows = []
        raw = [
            (1996, 1, 500), (1996, 2, 350), (1996, 3, 250), (1996, 4, 400),
            (1997, 1, 450), (1997, 2, 350), (1997, 3, 200), (1997, 4, 300),
            (1998, 1, 350), (1998, 2, 200), (1998, 3, 150), (1998, 4, 400),
            (1999, 1, 550), (1999, 2, 350), (1999, 3, 250), (1999, 4, 550),
            (2000, 1, 550), (2000, 2, 400), (2000, 3, 350), (2000, 4, 600),
            (2001, 1, 750), (2001, 2, 500), (2001, 3, 400), (2001, 4, 650),
            (2002, 1, 850), (2002, 2, 600), (2002, 3, 450), (2002, 4, 700),
        ]
        for y, q, v in raw:
            rows.append({"Year": y, "Quarter": q, "Sales": v})
        return pd.DataFrame(rows)

    if sample_id == "cyclic_demand":
        rng = np.random.default_rng(42)
        dates = pd.date_range("2021-01-01", periods=60, freq="MS")
        t = np.arange(60, dtype=float)
        trend = 120.0 + 3.2 * t
        seasonal = 1.0 + 0.22 * np.sin(2 * np.pi * t / 12.0) + 0.08 * np.cos(4 * np.pi * t / 12.0)
        cycle = 1.0 + 0.14 * np.sin(2 * np.pi * t / 30.0)
        noise = 1.0 + rng.normal(0.0, 0.025, size=60)
        vals = np.round(trend * seasonal * cycle * noise, 2)
        return pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Demand": vals})

    # Default: messy_retail
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-01", periods=36, freq="MS")
    t = np.arange(36, dtype=float)
    base = (200.0 + 4.5 * t) * (1.0 + 0.18 * np.sin(2 * np.pi * t / 12.0)) + rng.normal(0, 6, 36)
    records: list[dict[str, Any]] = []
    for i, (dt, val) in enumerate(zip(dates, base)):
        ds = dt.strftime("%Y-%m-%d")
        v_out: Any = round(float(val), 2)
        if i == 7:
            v_out = None  # missing value
        elif i == 14:
            v_out = "N/A"  # dirty text missing value
        elif i == 19:
            v_out = f"${val:,.2f}"  # currency formatting
        elif i == 25:
            v_out = round(float(val) * 3.1, 2)  # outlier spike
        records.append({"Date": ds, "Revenue": v_out})
        if i == 10:
            # Duplicate timestamp
            records.append({"Date": ds, "Revenue": round(float(val) + 4.0, 2)})
    # Drop one row to create a missing calendar gap (2024-10-01) and swap two rows out of order
    records = [r for r in records if r["Date"] != "2024-10-01"]
    records[4], records[5] = records[5], records[4]
    return pd.DataFrame(records)


def _normalize_col_name(col: Any, idx: int) -> str:
    s = str(col).strip()
    if not s or s.lower().startswith("unnamed:"):
        return f"Column_{idx + 1}"
    return s


def read_tabular_input(
    *,
    file_bytes: bytes | None = None,
    filename: str = "",
    raw_text: str | None = None,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, list[str], str]:
    """Load CSV/TSV/Excel/pasted text into a DataFrame.

    Returns (dataframe, available_sheets, active_sheet).
    """
    sheets: list[str] = []
    active_sheet = ""

    if raw_text is not None and raw_text.strip():
        text = raw_text.strip()
        sep = "\t" if "\t" in text.splitlines()[0] else ","
        df = pd.read_csv(io.StringIO(text), sep=sep)
    elif file_bytes is not None:
        ext = os.path.splitext(filename.lower())[1]
        bio = io.BytesIO(file_bytes)
        if ext in (".xlsx", ".xlsm", ".xls"):
            engine = "openpyxl" if ext in (".xlsx", ".xlsm") else "xlrd"
            xl = pd.ExcelFile(bio, engine=engine)
            sheets = list(xl.sheet_names)
            if sheet_name and sheet_name in sheets:
                active_sheet = sheet_name
            else:
                active_sheet = sheets[0]
                for candidate in sheets:
                    probe = xl.parse(candidate, nrows=10)
                    if probe.shape[0] >= 2 and probe.shape[1] >= 1:
                        active_sheet = candidate
                        break
            df = xl.parse(active_sheet)
        elif ext == ".tsv":
            df = pd.read_csv(bio, sep="\t")
        else:
            # Auto-detect CSV vs semicolon/tab
            sample = file_bytes[:4096].decode("utf-8", errors="replace")
            sep = "\t" if "\t" in sample.splitlines()[0] else (";" if ";" in sample.splitlines()[0] and "," not in sample.splitlines()[0] else ",")
            df = pd.read_csv(io.BytesIO(file_bytes), sep=sep)
    else:
        raise ValueError("Provide either an uploaded file, pasted CSV/TSV text, or a sample dataset.")

    # Drop completely empty rows/columns
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    # Deduplicate column names cleanly
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for i, c in enumerate(df.columns):
        base = _normalize_col_name(c, i)
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 1
            new_cols.append(base)
    df.columns = new_cols
    return df, sheets, active_sheet


def _numeric_coercible_ratio(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    cleaned = (
        series.astype(str)
        .str.replace(r"[,$€£₹%\s]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan})
    )
    vals = pd.to_numeric(cleaned, errors="coerce")
    return float(vals.notna().mean())


def _datetime_coercible_ratio(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    if pd.api.types.is_datetime64_any_dtype(series):
        return float(series.notna().mean())
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if len(non_null) == 0:
            return 0.0
        # Pure small integers like 1..4 or sales aren't timestamps unless 4-digit years
        if ((non_null >= 1800) & (non_null <= 2200) & (non_null % 1 == 0)).mean() > 0.8:
            return 0.9
        return 0.0
    s = series.dropna().astype(str).str.strip()
    if len(s) == 0:
        return 0.0
    # Reject numeric series (except 4-digit integer years) before calling pd.to_datetime
    s_num = pd.to_numeric(s.str.replace(r"[,$€£₹%\s]", "", regex=True), errors="coerce")
    if s_num.notna().mean() >= 0.5:
        valid_nums = s_num.dropna()
        if ((valid_nums >= 1800) & (valid_nums <= 2200) & (valid_nums % 1 == 0)).mean() > 0.8:
            return 0.9
        return 0.0
    # Quarter strings like 2020Q1 / 2020-Q1
    if s.str.match(r"^\d{4}\s*[-/]?\s*Q[1-4]$", case=False).mean() > 0.6:
        return 0.95
    parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect columns and recommend time, optional subperiod, and target value columns."""
    cols_info: list[dict[str, Any]] = []
    time_candidates: list[tuple[float, str]] = []
    sub_candidates: list[tuple[float, str]] = []
    val_candidates: list[tuple[float, str]] = []

    for col in df.columns:
        low = col.lower().replace("_", " ").replace("-", " ")
        num_ratio = _numeric_coercible_ratio(df[col])
        dt_ratio = _datetime_coercible_ratio(df[col])
        non_null = int(df[col].notna().sum())
        completeness = non_null / max(1, len(df))

        is_subperiod_name = bool(re.search(r"\b(quarter|qtr|month|week|period|season)\b", low))
        is_year_name = bool(re.search(r"\b(year|yr|yyyy)\b", low))
        is_date_name = bool(re.search(r"\b(date|time|timestamp|day|dt|year|period|month|week|t)\b", low)) or ("week no" in low) or ("time period" in low)
        is_derived_col = bool(re.search(r"\b(sma|wma|dma|ema|mma|3mma|forecast|mmforecast|fit|fitted|residual|residuals|error|level|trend|seasonal|mad|mse|msd|mape|alpha)\b", low)) or ("wma" in low) or ("mma" in low) or ("residual" in low) or ("forecast" in low) or ("level" in low)
        is_target_hint = bool(re.search(r"\b(observed|actual|sales|demand|production|revenue|units|rented|price|income|output|value|yt)\b", low))

        if is_subperiod_name and not is_year_name and not is_date_name:
            sub_candidates.append((2.0 + num_ratio, col))

        if not is_derived_col and (dt_ratio >= 0.6 or is_year_name or is_date_name):
            score = dt_ratio + (0.6 if is_date_name else 0.0) + (0.4 if is_year_name else 0.0) + (0.2 if completeness > 0.9 else 0.0)
            if not (is_subperiod_name and not is_date_name and num_ratio > 0.8 and df[col].dropna().astype(str).str.len().max() <= 3):
                time_candidates.append((score, col))

        if num_ratio >= 0.45 and not is_year_name and not (is_subperiod_name and not is_target_hint) and not is_date_name:
            v_score = (
                num_ratio * 0.6
                + completeness * 0.8
                + (0.9 if is_target_hint else 0.0)
                - (1.2 if is_derived_col else 0.0)
            )
            val_candidates.append((v_score, col))

        cols_info.append({
            "name": col,
            "non_null": non_null,
            "missing": int(len(df) - non_null),
            "numeric_ratio": round(num_ratio, 3),
            "date_ratio": round(dt_ratio, 3),
        })

    # Fallback value column: rightmost numeric column
    if not val_candidates:
        for col in reversed(list(df.columns)):
            if _numeric_coercible_ratio(df[col]) >= 0.4:
                val_candidates.append((0.5, col))
                break

    suggested_time = max(time_candidates, key=lambda x: x[0])[1] if time_candidates else "__index__"
    suggested_sub = ""
    if suggested_time != "__index__" and "year" in suggested_time.lower() and sub_candidates:
        suggested_sub = max(sub_candidates, key=lambda x: x[0])[1]

    # Avoid picking time/sub column as target value
    filtered_vals = [v for v in val_candidates if v[1] not in (suggested_time, suggested_sub)]
    suggested_value = max(filtered_vals, key=lambda x: x[0])[1] if filtered_vals else (df.columns[-1] if len(df.columns) else "")

    preview_df = df.head(15).copy()
    preview_rows = preview_df.astype(object).where(pd.notna(preview_df), None).to_dict(orient="records")

    return {
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "columns": cols_info,
        "suggested_time_col": suggested_time,
        "suggested_subperiod_col": suggested_sub,
        "suggested_value_col": suggested_value,
        "preview_rows": preview_rows,
    }
