"""End-to-end verification tests for Time Series Studio Stages 1-3."""

import base64
import json
import os
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import _export_excel_bytes, _run_pipeline
from ts_io import SAMPLE_DATASETS


def test_all_samples() -> None:
    print("=== Testing All 5 Built-in Sample Datasets ===")
    for sid in SAMPLE_DATASETS:
        t0 = time.perf_counter()
        res = _run_pipeline({"sample_id": sid, "horizon": 6})
        dt = time.perf_counter() - t0
        s1, s2, s3 = res["stage1"], res["stage2"], res["stage3"]
        comps = {c["name"]: c["status"] for c in s2["components"]}
        print(
            f"[{sid}] {dt:.2f}s | n={s1['cleaned_count']} ({s1['freq_label']}, s={s1['seasonal_period']}) | "
            f"Missing={s2['missing_components']} | Rec={s2['primary_recommendation']['family']} | "
            f"Champion={s3['champion']['variant']} (RMSE={s3['champion']['test_metrics']['rmse']}, trials={s3['total_trials_run']})"
        )
        assert s1["cleaned_count"] >= 4
        assert len(s2["components"]) == 4
        assert len(s3["forecast_rows"]) == 6
        assert len(s3["leaderboard"]) >= 3

        # Verify mathematical identity T + S + C + I == Y (or * for mult)
        ser = s2["series"]
        y = np.array(ser["actual"])
        T, S, C, I = map(np.array, (ser["trend"], ser["seasonal"], ser["cyclical"], ser["irregular"]))
        recon = (T * S * C * I) if s2["mode"] == "multiplicative" else (T + S + C + I)
        max_err = float(np.max(np.abs(y - recon)))
        assert max_err < 1e-3, f"Decomposition identity error {max_err} for {sid}"

        if sid == "messy_retail":
            assert s1["summary"]["duplicates_resolved"] == 1
            assert s1["summary"]["missing_imputed"] >= 2
            assert s1["summary"]["gaps_inserted"] == 1
            assert s1["summary"]["outliers_detected"] >= 1
        elif sid == "oil_production":
            assert "Seasonal Variation (S)" in s2["missing_components"]
        elif sid == "watch_manufacturing":
            assert comps["Secular Trend (T)"] == "Present"
            assert comps["Seasonal Variation (S)"] == "Missing"
            assert "Double Exponential Smoothing" in s2["primary_recommendation"]["family"]
        elif sid == "quarterly_saws":
            assert comps["Secular Trend (T)"] == "Present"
            assert comps["Seasonal Variation (S)"] == "Present"
            assert "holt_winters" in s3["trial_logs"] and "rat" in s3["trial_logs"]
        elif sid == "cyclic_demand":
            assert comps["Secular Trend (T)"] == "Present"
            assert comps["Seasonal Variation (S)"] == "Present"
            assert comps["Cyclical Variation (C)"] == "Present"

        # Verify Excel export builds valid .xlsx bytes
        xlsx = _export_excel_bytes(res)
        assert xlsx[:2] == b"PK", "Invalid .xlsx ZIP header"
    print("PASS: All 5 sample datasets + Excel exports verified!\n")


def test_real_excel_datasets() -> None:
    print("=== Testing Real Course Excel Datasets ===")
    candidates = [
        r"D:\Semester 3\Business Forecasting with Time (BST4449)\Example 1A.xls",
        r"D:\Semester 3\Business Forecasting with Time (BST4449)\Movie Video Store.xlsx",
        r"D:\Semester 3\Business Forecasting with Time (BST4449)\9_17_2026\Oil Production.xls",
    ]
    for path in candidates:
        if not os.path.isfile(path):
            print(f"SKIP (not found): {path}")
            continue
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        res = _run_pipeline({
            "file_b64": b64,
            "filename": os.path.basename(path),
            "horizon": 4,
        })
        s1, s2, s3 = res["stage1"], res["stage2"], res["stage3"]
        print(
            f"[{os.path.basename(path)}] cols=({res['input_meta']['time_col']}, {res['input_meta']['subperiod_col']}, {res['input_meta']['value_col']}) "
            f"-> n={s1['cleaned_count']} ({s1['freq_label']}, s={s1['seasonal_period']}) | "
            f"Rec={s2['primary_recommendation']['family']} | Winner={s3['champion']['variant']}"
        )
        assert s1["cleaned_count"] >= 10
        assert len(s3["forecast_rows"]) == 4
    print("PASS: Real .xls / .xlsx datasets verified!\n")


if __name__ == "__main__":
    test_all_samples()
    test_real_excel_datasets()
