"""Local HTTP API server for Time Series Studio (Multi-Page UI + Stages 1-3)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pandas as pd

from auth import (
    COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    get_authenticated_user,
    is_rate_limited,
    record_login_attempt,
    verify_credentials,
)
from docx_report import REPORT_TEMPLATES, build_management_docx
from stage1_clean import clean_time_series
from stage2_decompose import decompose_time_series
from stage3_models import run_model_tournament
from ts_io import SAMPLE_DATASETS, get_sample_dataframe, inspect_dataframe, read_tabular_input


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT_DIR, "static")

# Optional in-memory encrypted asset map populated by the protected launcher
ASSET_OVERRIDES: dict[str, bytes] = {}

# Lightweight server-side session cache so multi-page navigation shares uploaded files & results cleanly
SESSIONS: dict[str, dict[str, Any]] = {}
SESSION_LOCK = threading.Lock()

PAGE_ROUTES = {
    "/": "index.html",
    "": "index.html",
    "/setup": "index.html",
    "/stage1": "stage1.html",
    "/stage2": "stage2.html",
    "/stage3": "stage3.html",
}

PUBLIC_ROUTES = {"/login", "/api/login", "/api/health"}


def _load_input_df(payload: dict[str, Any]) -> tuple[pd.DataFrame, list[str], str]:
    sample_id = payload.get("sample_id")
    if sample_id:
        df = get_sample_dataframe(str(sample_id))
        return df, [], ""

    raw_text = payload.get("raw_text")
    file_b64 = payload.get("file_b64")
    filename = str(payload.get("filename") or "data.csv")
    sheet_name = payload.get("sheet_name") or None

    file_bytes = None
    if file_b64:
        if "," in file_b64 and file_b64.startswith("data:"):
            file_b64 = file_b64.split(",", 1)[1]
        file_bytes = base64.b64decode(file_b64)

    return read_tabular_input(
        file_bytes=file_bytes,
        filename=filename,
        raw_text=raw_text,
        sheet_name=sheet_name,
    )


def _run_pipeline(payload: dict[str, Any]) -> dict[str, Any]:
    df, sheets, active_sheet = _load_input_df(payload)
    meta = inspect_dataframe(df)

    time_col = payload.get("time_col") or meta["suggested_time_col"]
    sub_col = payload.get("subperiod_col")
    if sub_col is None:
        sub_col = meta["suggested_subperiod_col"]
    value_col = payload.get("value_col") or meta["suggested_value_col"]

    s_override = payload.get("seasonal_period")
    s_val = int(s_override) if s_override not in (None, "", 0, "auto") else None

    stage1 = clean_time_series(
        df,
        time_col=str(time_col),
        value_col=str(value_col),
        subperiod_col=str(sub_col) if sub_col else None,
        seasonal_period=s_val,
        duplicate_strategy=str(payload.get("duplicate_strategy") or "mean"),
        missing_strategy=str(payload.get("missing_strategy") or "linear"),
        outlier_strategy=str(payload.get("outlier_strategy") or "flag"),
        fill_calendar_gaps=bool(payload.get("fill_calendar_gaps", True)),
    )

    stage2 = decompose_time_series(
        stage1["values"],
        stage1["labels"],
        seasonal_period=stage1["seasonal_period"],
        freq_label=stage1["freq_label"],
        mode=str(payload.get("decomp_mode") or "auto"),
        multiplicative_valid=stage1["multiplicative_valid"],
    )

    horizon = max(1, min(60, int(payload.get("horizon") or max(4, stage1["seasonal_period"]))))
    holdout_raw = payload.get("holdout")
    holdout_val = int(holdout_raw) if holdout_raw not in (None, "", "auto") else None

    families = payload.get("families")
    if not isinstance(families, list) or not families:
        families = ["ses", "holt", "holt_winters", "rat", "arima"]

    stage3 = run_model_tournament(
        stage1["values"],
        stage1["labels"],
        seasonal_period=stage1["seasonal_period"],
        freq_label=stage1["freq_label"],
        multiplicative_valid=stage1["multiplicative_valid"],
        horizon=horizon,
        holdout=holdout_val,
        metric=str(payload.get("metric") or "rmse"),
        families=families,
        decomposition_info=stage2,
    )

    source_label = (
        SAMPLE_DATASETS[str(payload["sample_id"])]["name"]
        if payload.get("sample_id") and str(payload["sample_id"]) in SAMPLE_DATASETS
        else (str(payload.get("filename")) if payload.get("filename") else "Pasted Data")
    )

    return {
        "input_meta": {
            "source_label": source_label,
            "sheets": sheets,
            "active_sheet": active_sheet,
            "time_col": time_col,
            "subperiod_col": sub_col or "",
            "value_col": value_col,
            "columns": meta["columns"],
        },
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
    }


def _export_excel_bytes(result: dict[str, Any]) -> bytes:
    s1 = result["stage1"]
    s2 = result["stage2"]
    s3 = result["stage3"]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_clean = pd.DataFrame(s1["records"])
        df_clean["flags"] = df_clean["flags"].map(lambda fs: ", ".join(fs) if fs else "")
        df_clean.to_excel(writer, sheet_name="Stage1_Cleaned_Data", index=False)

        pd.DataFrame(s1["cleaning_log"]).to_excel(writer, sheet_name="Stage1_Cleaning_Log", index=False)

        ser = s2["series"]
        df_decomp = pd.DataFrame({
            "Period": s2["labels"],
            "Actual_Y": ser["actual"],
            "Trend_T": ser["trend"],
            "Seasonal_S": ser["seasonal"],
            "Cyclical_C": ser["cyclical"],
            "Irregular_I": ser["irregular"],
            "Deseasonalized": ser["deseasonalized"],
        })
        df_decomp.to_excel(writer, sheet_name="Stage2_Decomposition", index=False)

        comp_rows = [
            {"Component": c["name"], "Status": c["status"], "Summary": c["message"]}
            for c in s2["components"]
        ]
        pd.DataFrame(comp_rows).to_excel(writer, sheet_name="Stage2_Diagnostics", index=False)

        lb_rows = []
        for row in s3["leaderboard"]:
            lb_rows.append({
                "Rank": row["rank"],
                "Champion": "YES" if row["is_champion"] else "",
                "Family": row["family"],
                "Best_Variant": row["variant"],
                f"Selection_{s3['metric']}": row["selection_error"],
                "Test_RMSE": row["test_metrics"]["rmse"],
                "Test_MSE": row["test_metrics"]["mse"],
                "Test_MAE": row["test_metrics"]["mae"],
                "Test_MAPE_%": row["test_metrics"]["mape"],
                "Train_RMSE": row["train_metrics"]["rmse"],
                "Trials_Run": row["trials_tested"],
            })
        pd.DataFrame(lb_rows).to_excel(writer, sheet_name="Stage3_Leaderboard", index=False)
        pd.DataFrame(s3["forecast_rows"]).to_excel(writer, sheet_name="Stage3_Forecasts", index=False)

        ht_rows = []
        for fam, trials in s3["trial_logs"].items():
            for tr in trials[:20]:
                ht_rows.append({
                    "Family": fam,
                    "Alpha": tr.get("alpha", ""),
                    "Beta": tr.get("beta", ""),
                    "Gamma": tr.get("gamma", ""),
                    "Order_or_Method": tr.get("order") or tr.get("method") or tr.get("mode") or "",
                    "Trend_Curve": tr.get("trend_curve", ""),
                    f"Score_{s3['metric']}": tr.get("score"),
                    "MSE": tr["out"]["mse"],
                    "MAE": tr["out"]["mae"],
                    "MAPE_%": tr["out"]["mape"],
                })
        pd.DataFrame(ht_rows).to_excel(writer, sheet_name="Stage3_Hit_And_Trial", index=False)

    return buf.getvalue()


def _safe_settings_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Return lightweight payload metadata without large base64/raw blobs."""
    return {
        k: v
        for k, v in payload.items()
        if k not in ("file_b64", "raw_text")
    }


class TimeSeriesHandler(BaseHTTPRequestHandler):
    server_version = "TimeSeriesStudio/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        content: bytes,
        content_type: str,
        filename: str | None = None,
        extra_headers: list[tuple[str, str]] | None = None,
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        for k, v in (extra_headers or []):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(content)

    def _redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _read_static_asset(self, rel: str) -> bytes | None:
        clean_rel = rel.replace("\\", "/").lstrip("/")
        if clean_rel in ASSET_OVERRIDES:
            return ASSET_OVERRIDES[clean_rel]
        target = os.path.normpath(os.path.join(STATIC_DIR, clean_rel))
        if not target.startswith(STATIC_DIR) or not os.path.isfile(target):
            return None
        with open(target, "rb") as f:
            return f.read()

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _get_sid(self, query_params: dict[str, list[str]], body: dict[str, Any] | None = None) -> str:
        if body and body.get("sid"):
            return str(body["sid"])
        if query_params.get("sid"):
            return str(query_params["sid"][0])
        return "default"

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        sid = self._get_sid(qs)

        if path == "/api/health":
            self._send_json({"status": "ok", "service": "Time Series Studio"})
            return

        if path == "/logo.png":
            data = self._read_static_asset("logo.png")
            if data is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Logo missing")
                return
            self._send_bytes(data, "image/png")
            return

        user = get_authenticated_user(self.headers.get("Cookie"))

        if path == "/login":
            if user:
                self._redirect("/")
                return
            data = self._read_static_asset("login.html")
            if data is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Login page missing")
                return
            self._send_bytes(data, "text/html; charset=utf-8")
            return

        # Require authentication for all other pages and APIs
        if not user:
            if path.startswith("/api/"):
                self._send_json({"error": "Authentication required."}, status=401)
            else:
                nxt = urllib.parse.quote(self.path if self.path.startswith("/") else "/", safe="/?=&")
                self._redirect(f"/login?next={nxt}")
            return

        if path == "/api/samples":
            self._send_json({"samples": SAMPLE_DATASETS})
            return
        if path == "/api/report-templates":
            self._send_json({"templates": REPORT_TEMPLATES})
            return
        if path == "/api/state":
            with SESSION_LOCK:
                entry = SESSIONS.get(sid)
            if not entry:
                self._send_json({"has_result": False, "user": user, "settings": {}, "result": None})
            else:
                self._send_json({
                    "has_result": entry.get("result") is not None,
                    "user": user,
                    "settings": _safe_settings_view(entry.get("payload", {})),
                    "result": entry.get("result"),
                })
            return

        if path in PAGE_ROUTES:
            rel = PAGE_ROUTES[path]
        else:
            rel = path.lstrip("/")

        data = self._read_static_asset(rel)
        if data is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        ctype, _ = mimetypes.guess_type(rel)
        self._send_bytes(data, ctype or "application/octet-stream")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            payload = self._read_json_body()
            sid = self._get_sid(qs, payload)

            if path == "/api/login":
                client_ip = self.client_address[0]
                if is_rate_limited(client_ip):
                    self._send_json({"ok": False, "error": "Too many failed attempts. Wait 60 seconds and try again."}, status=429)
                    return
                uname = str(payload.get("username") or "")
                pwd = str(payload.get("password") or "")
                if verify_credentials(uname, pwd):
                    record_login_attempt(client_ip, True)
                    token = create_session_token(uname.strip())
                    body = json.dumps({"ok": True, "user": uname.strip()}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header(
                        "Set-Cookie",
                        f"{COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={SESSION_TTL_SECONDS}",
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    record_login_attempt(client_ip, False)
                    self._send_json({"ok": False, "error": "Invalid username or password."}, status=401)
                return

            if path == "/api/logout":
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Set-Cookie", f"{COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if not get_authenticated_user(self.headers.get("Cookie")):
                self._send_json({"error": "Authentication required."}, status=401)
                return

            if path == "/api/inspect":
                df, sheets, active_sheet = _load_input_df(payload)
                meta = inspect_dataframe(df)
                meta["sheets"] = sheets
                meta["active_sheet"] = active_sheet
                with SESSION_LOCK:
                    prev = SESSIONS.get(sid, {})
                    prev["payload"] = payload
                    SESSIONS[sid] = prev
                self._send_json(meta)
                return

            if path == "/api/analyze":
                res = _run_pipeline(payload)
                with SESSION_LOCK:
                    SESSIONS[sid] = {"payload": payload, "result": res}
                self._send_json(res)
                return

            if path == "/api/reanalyze":
                with SESSION_LOCK:
                    entry = SESSIONS.get(sid)
                if not entry or not entry.get("payload"):
                    raise ValueError("No active dataset in session. Please load data on the Setup page first.")
                merged = dict(entry["payload"])
                for k, v in payload.items():
                    if k != "sid":
                        merged[k] = v
                res = _run_pipeline(merged)
                with SESSION_LOCK:
                    SESSIONS[sid] = {"payload": merged, "result": res}
                self._send_json({"settings": _safe_settings_view(merged), "result": res})
                return

            if path == "/api/export-excel":
                res = payload.get("analysis_result")
                if not res:
                    with SESSION_LOCK:
                        entry = SESSIONS.get(sid)
                        res = entry.get("result") if entry else None
                if not res:
                    res = _run_pipeline(payload)
                xlsx = _export_excel_bytes(res)
                self._send_bytes(
                    xlsx,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    "timeseries_analysis_report.xlsx",
                )
                return

            if path == "/api/export-docx":
                res = payload.get("analysis_result")
                if not res:
                    with SESSION_LOCK:
                        entry = SESSIONS.get(sid)
                        res = entry.get("result") if entry else None
                if not res:
                    res = _run_pipeline(payload)
                template_id = str(payload.get("template_id") or "executive")
                docx_bytes = build_management_docx(
                    res,
                    template_id=template_id,
                    report_title=str(payload.get("report_title") or ""),
                    prepared_by=str(payload.get("prepared_by") or ""),
                    organization=str(payload.get("organization") or ""),
                )
                fname = f"management_report_{template_id}.docx"
                self._send_bytes(
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    fname,
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def main() -> None:
    env_port = os.environ.get("PORT")
    default_host = os.environ.get("HOST") or ("0.0.0.0" if env_port else "127.0.0.1")
    default_port = int(env_port) if env_port else 8775

    parser = argparse.ArgumentParser(description="Time Series Studio server")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--no-browser", action="store_true", default=bool(env_port))
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), TimeSeriesHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Time Series Studio listening on {url}", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
