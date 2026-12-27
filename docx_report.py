"""Microsoft Word (.docx) Management Report Generator with 3 Templates & Embedded Charts."""

from __future__ import annotations

import datetime as dt
import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


REPORT_TEMPLATES: dict[str, dict[str, str]] = {
    "executive": {
        "id": "executive",
        "name": "Executive Decision Brief (What & Why)",
        "description": (
            "Concise board-ready report focusing on predictive figures, clear 'Why' drivers, "
            "95% confidence scenario bounds, champion model justification, and management actions."
        ),
    },
    "comprehensive": {
        "id": "comprehensive",
        "name": "Comprehensive Management & Technical Report (Full Data + Models)",
        "description": (
            "Complete audit-grade document with Stage 1 cleaning & full dataset, Stage 2 decomposition "
            "& ACF/PACF correlograms, Stage 3 hit-and-trial logs, leaderboard, and forecasts."
        ),
    },
    "operational": {
        "id": "operational",
        "name": "Operational Planning & Budget Pack",
        "description": (
            "Designed for supply-chain, sales, and finance teams: cumulative horizon totals, "
            "Conservative/Base/Upside bounds, seasonal calendar indices, and error tolerances."
        ),
    },
}

_NAVY = RGBColor(0x1E, 0x3A, 0x5F)
_ACCENT = RGBColor(0xC2, 0x41, 0x0C)
_MUTED = RGBColor(0x52, 0x60, 0x75)
_DARK = RGBColor(0x15, 0x1B, 0x26)


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    try:
        num = float(v)
        if not np.isfinite(num):
            return "—"
        if abs(num) >= 1000:
            return f"{num:,.{digits}f}"
        if abs(num) >= 10:
            return f"{num:.{digits}f}"
        return f"{num:.4f}".rstrip("0").rstrip(".") if "." in f"{num:.4f}" else f"{num:.4f}"
    except Exception:
        return str(v)


def _set_cell_bg(cell: Any, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[Any]], highlight_row_idx: int | None = None) -> Any:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        _set_cell_bg(hdr_cells[j], "1E3A5F")
        _set_cell_margins(hdr_cells[j], 90, 90, 100, 100)
        p = hdr_cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h))
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Repeat header across pages
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for i, row_vals in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = "FFF1E6" if (highlight_row_idx is not None and i == highlight_row_idx) else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row_vals):
            _set_cell_bg(cells[j], bg)
            _set_cell_margins(cells[j], 65, 65, 100, 100)
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(9)
            if highlight_row_idx is not None and i == highlight_row_idx:
                r.bold = True
            r.font.color.rgb = _DARK

    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14 if level == 1 else 11.5)
    r.font.color.rgb = _NAVY if level == 1 else _ACCENT
    if level == 1:
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1E3A5F"/></w:pBdr>')
        pPr.append(pBdr)


def _add_callout(doc: Document, title: str, body_lines: list[str], fill_hex: str = "F1F5F9", border_hex: str = "1E3A5F") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    _set_cell_bg(cell, fill_hex)
    _set_cell_margins(cell, 120, 120, 160, 160)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(4)
    rt = p0.add_run(title)
    rt.bold = True
    rt.font.size = Pt(11)
    rt.font.color.rgb = _NAVY

    for idx, line in enumerate(body_lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3 if idx < len(body_lines) - 1 else 0)
        r = p.add_run(line)
        r.font.size = Pt(9.8)
        r.font.color.rgb = _DARK

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def _add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        r.font.size = Pt(10)
        r.font.color.rgb = _DARK


# ---------------------------------------------------------------------------
# High-Res Matplotlib Charts for Word Embedding
# ---------------------------------------------------------------------------
def _fig_to_png(fig: Any) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _plot_forecast_png(result: dict[str, Any]) -> io.BytesIO:
    s3 = result["stage3"]
    ch = s3["champion"]
    hist_labels = s3["labels"]
    fc_labels = s3["forecast_labels"]
    all_labels = hist_labels + fc_labels
    n_h = len(hist_labels)
    x_hist = np.arange(n_h)
    x_fc = np.arange(n_h, n_h + len(fc_labels))

    champ_curve = s3["model_curves"][ch["key"]]
    fitted = np.array([np.nan if v is None else float(v) for v in champ_curve["fitted"]])
    fc_vals = np.array([float(r["forecast"]) for r in s3["forecast_rows"]])
    lo_vals = np.array([float(r["lower_95"]) for r in s3["forecast_rows"]])
    hi_vals = np.array([float(r["upper_95"]) for r in s3["forecast_rows"]])

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    m_hist = "o" if n_h <= 120 else None
    ax.plot(x_hist, s3["actual"], color="#1e293b", lw=2.0 if n_h <= 500 else 1.2, marker=m_hist, ms=3.5, label="Actual Data")
    ax.plot(x_hist, fitted, color="#2563eb", lw=1.6 if n_h <= 500 else 1.1, ls="--", label=f"Champion Fit ({ch['variant']})")

    # Connect forecast seamlessly from last fitted/actual
    ax.plot(np.concatenate(([n_h - 1], x_fc)), np.concatenate(([s3["actual"][-1]], fc_vals)),
            color="#e85d04", lw=2.4, marker="s", ms=4.5, label="Future Forecast")
    ax.fill_between(x_fc, lo_vals, hi_vals, color="#e85d04", alpha=0.18, label="95% Prediction Interval")
    ax.axvline(n_h - 0.5, color="#64748b", ls=":", lw=1.3)

    step = max(1, len(all_labels) // 10)
    ticks = list(range(0, len(all_labels), step))
    if (len(all_labels) - 1) not in ticks:
        ticks.append(len(all_labels) - 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([all_labels[i] for i in ticks], rotation=25, ha="right", fontsize=8.5)
    ax.set_title(f"Actual vs. Model Fit & Forecast Horizon ({ch['variant']})", fontsize=11, fontweight="bold", color="#1e3a5f")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    return _fig_to_png(fig)


def _plot_decomposition_png(result: dict[str, Any]) -> io.BytesIO:
    s2 = result["stage2"]
    ser = s2["series"]
    labels = s2["labels"]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.8), sharex=True)
    panels = [
        (axes[0, 0], "Actual (Y_t) & Trend (T_t)", [(ser["actual"], "#1e293b", "-"), (ser["trend"], "#e85d04", "--")]),
        (axes[0, 1], "Seasonal Component (S_t)", [(ser["seasonal"], "#16a34a", "-")]),
        (axes[1, 0], "Cyclical Component (C_t)", [(ser["cyclical"], "#9333ea", "-")]),
        (axes[1, 1], "Irregular / Residual (I_t)", [(ser["irregular"], "#e11d48", "-")]),
    ]
    step = max(1, len(labels) // 6)
    ticks = list(range(0, len(labels), step))
    for ax, title, lines in panels:
        for arr, col, ls in lines:
            ax.plot(x, arr, color=col, lw=1.7, ls=ls)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1e3a5f")
        ax.grid(True, ls="--", alpha=0.3)
        ax.set_xticks(ticks)
        ax.set_xticklabels([labels[i] for i in ticks], rotation=20, ha="right", fontsize=7.5)
    fig.suptitle(f"4-Component Decomposition ({s2['mode'].title()}, s={s2['seasonal_period']})", fontsize=11, fontweight="bold", color="#1e3a5f")
    fig.tight_layout()
    return _fig_to_png(fig)


def _plot_correlograms_png(result: dict[str, Any]) -> io.BytesIO:
    acf_info = result["stage2"]["acf_pacf"]
    rows = acf_info.get("rows", [])
    crit = float(acf_info.get("crit_95", 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.0))
    if rows:
        lags = [r["lag"] for r in rows]
        acfs = [r["acf"] for r in rows]
        cols1 = ["#e85d04" if r["significant"] else "#2563eb" for r in rows]
        ax1.bar(lags, acfs, color=cols1, width=0.55)
        ax1.axhline(0, color="#334155", lw=1)
        if 0 < crit < 1:
            ax1.axhline(crit, color="#dc2626", ls="--", lw=1.1)
            ax1.axhline(-crit, color="#dc2626", ls="--", lw=1.1)
        ax1.set_ylim(-1.05, 1.05)
        ax1.set_title("ACF Correlogram", fontsize=10, fontweight="bold", color="#1e3a5f")
        ax1.set_xlabel("Lag", fontsize=8.5)
        ax1.grid(True, ls="--", alpha=0.3)

        p_rows = [r for r in rows if r.get("pacf") is not None]
        if p_rows:
            plags = [r["lag"] for r in p_rows]
            pacfs = [r["pacf"] for r in p_rows]
            cols2 = ["#e85d04" if r.get("pacf_significant") else "#2563eb" for r in p_rows]
            ax2.bar(plags, pacfs, color=cols2, width=0.55)
            ax2.axhline(0, color="#334155", lw=1)
            if 0 < crit < 1:
                ax2.axhline(crit, color="#dc2626", ls="--", lw=1.1)
                ax2.axhline(-crit, color="#dc2626", ls="--", lw=1.1)
            ax2.set_ylim(-1.05, 1.05)
        ax2.set_title("PACF Correlogram", fontsize=10, fontweight="bold", color="#1e3a5f")
        ax2.set_xlabel("Lag", fontsize=8.5)
        ax2.grid(True, ls="--", alpha=0.3)
    fig.tight_layout()
    return _fig_to_png(fig)


# ---------------------------------------------------------------------------
# Data-Driven Management Narrative ("WHAT" & "WHY")
# ---------------------------------------------------------------------------
def _build_management_narrative(result: dict[str, Any]) -> dict[str, Any]:
    s1, s2, s3 = result["stage1"], result["stage2"], result["stage3"]
    meta = result["input_meta"]
    ch = s3["champion"]
    fc_rows = s3["forecast_rows"]
    actuals = s1["values"]

    last_actual = float(actuals[-1])
    last_label = s1["labels"][-1]
    hist_mean = float(np.mean(actuals))

    fc_vals = [float(r["forecast"]) for r in fc_rows]
    lo_vals = [float(r["lower_95"]) for r in fc_rows]
    hi_vals = [float(r["upper_95"]) for r in fc_rows]

    first_fc = fc_vals[0]
    end_fc = fc_vals[-1]
    total_fc = float(np.sum(fc_vals))
    avg_fc = float(np.mean(fc_vals))
    pct_vs_last_1 = ((first_fc - last_actual) / abs(last_actual) * 100.0) if abs(last_actual) > 1e-9 else 0.0
    pct_vs_last_end = ((end_fc - last_actual) / abs(last_actual) * 100.0) if abs(last_actual) > 1e-9 else 0.0
    pct_vs_hist_avg = ((avg_fc - hist_mean) / abs(hist_mean) * 100.0) if abs(hist_mean) > 1e-9 else 0.0

    peak_idx = int(np.argmax(fc_vals))
    trough_idx = int(np.argmin(fc_vals))
    peak_fc = fc_rows[peak_idx]
    trough_fc = fc_rows[trough_idx]

    comps = {c["name"]: c for c in s2["components"]}
    t_comp = comps["Secular Trend (T)"]
    s_comp = comps["Seasonal Variation (S)"]
    c_comp = comps["Cyclical Variation (C)"]
    i_comp = comps["Irregular / Random (I)"]

    # Build clear "WHAT" summary
    direction_word = "growth" if end_fc > last_actual else ("decline" if end_fc < last_actual else "stability")
    what_summary = (
        f"Across the next {len(fc_rows)} forecast periods ({fc_rows[0]['label']} to {fc_rows[-1]['label']}), "
        f"{meta['value_col']} is projected to move from the latest observed value of {_fmt(last_actual)} ({last_label}) "
        f"to {_fmt(first_fc)} in {fc_rows[0]['label']} ({pct_vs_last_1:+.1f}%) and reach {_fmt(end_fc)} by {fc_rows[-1]['label']} "
        f"({pct_vs_last_end:+.1f}% vs. latest actual). Cumulative projected volume is {_fmt(total_fc)} "
        f"(averaging {_fmt(avg_fc)} per period, which is {pct_vs_hist_avg:+.1f}% compared to the historical average of {_fmt(hist_mean)}). "
        f"The forecast peaks in {peak_fc['label']} ({_fmt(peak_fc['forecast'])}) and reaches its lowest point in "
        f"{trough_fc['label']} ({_fmt(trough_fc['forecast'])})."
    )

    # Build detailed "WHY" driver explanations
    why_drivers: list[str] = []
    if t_comp["present"]:
        why_drivers.append(
            f"1. Underlying Secular Trend (Present — {t_comp['direction']}): {t_comp['message']} "
            f"Because a persistent structural drift of {t_comp['slope_per_period']:+.3g} units per period is statistically verified, "
            f"the model projects forward continuation rather than reverting flatly to the historical mean."
        )
    else:
        why_drivers.append(
            f"1. Underlying Secular Trend (Missing / Flat): {t_comp['message']} "
            f"Without a persistent long-term drift, future predictions remain anchored near the smoothed recent level."
        )

    if s_comp["present"]:
        idx_list = s_comp.get("indices", [])
        if idx_list:
            p_i = int(np.argmax(idx_list)) + 1
            tr_i = int(np.argmin(idx_list)) + 1
            why_drivers.append(
                f"2. Seasonal Pattern (Present — Period s={s_comp['period']}): {s_comp['message']} "
                f"Consequently, forecast values rise around Season #{p_i} (index {idx_list[p_i-1]:.3f}) and soften around "
                f"Season #{tr_i} (index {idx_list[tr_i-1]:.3f})."
            )
        else:
            why_drivers.append(f"2. Seasonal Pattern (Present): {s_comp['message']}")
    else:
        why_drivers.append(
            f"2. Seasonal Pattern (Missing): {s_comp['message']} "
            f"Therefore, predictive figures do not inject artificial intra-year peaks or troughs."
        )

    if c_comp["present"]:
        why_drivers.append(
            f"3. Cyclical Momentum (Present): {c_comp['message']} "
            f"Recent multi-period momentum above or below the straight trend line pulls short-term forecasts dynamically."
        )
    else:
        why_drivers.append(f"3. Cyclical Component (Missing): {c_comp['message']}")

    why_drivers.append(
        f"4. Random Volatility & Confidence Bands (Irregular Component): {i_comp['message']} "
        f"The 95% Prediction Interval (+/- {_fmt(1.96 * ch['residual_std'])} at step +1, widening over horizon) quantifies "
        f"expected natural fluctuation around the point forecast."
    )

    # Explain WHY this specific Champion model and parameters won
    lb = s3["leaderboard"]
    runner_up = lb[1] if len(lb) > 1 else None
    margin_note = ""
    if runner_up and runner_up["selection_error"] > 0:
        gain = (runner_up["selection_error"] - ch["selection_error"]) / runner_up["selection_error"] * 100.0
        margin_note = (
            f" It outperformed the runner-up ({runner_up['variant']}, {s3['metric']}={_fmt(runner_up['selection_error'])}) "
            f"by {gain:.1f}% lower {s3['metric']}."
        )

    param_explain = _explain_params_text(ch)
    why_model = (
        f"Stage 3 evaluated {s3['total_trials_run']} hit-and-trial configurations across {len(lb)} model families using "
        f"'{s3['eval_mode']}' minimizing {s3['metric']}. The champion model is '{ch['variant']}' "
        f"(Test RMSE={_fmt(ch['test_metrics']['rmse'])}, MSE={_fmt(ch['test_metrics']['mse'])}, "
        f"MAE={_fmt(ch['test_metrics']['mae'])}, MAPE={_fmt(ch['test_metrics']['mape'])}%).{margin_note} "
        f"{param_explain}"
    )

    # Management recommendations
    actions: list[str] = []
    if direction_word == "growth":
        actions.append(
            f"Plan capacity, inventory, and working capital for projected expansion toward {_fmt(end_fc)} by {fc_rows[-1]['label']} "
            f"({pct_vs_last_end:+.1f}% vs. {last_label})."
        )
    elif direction_word == "decline":
        actions.append(
            f"Tighten discretionary commitments and review demand drivers: the model projects contraction to {_fmt(end_fc)} "
            f"by {fc_rows[-1]['label']} ({pct_vs_last_end:+.1f}%)."
        )
    else:
        actions.append(f"Maintain steady operational run-rate near {_fmt(avg_fc)} per period.")

    actions.append(
        f"Use the 95% Prediction Interval for risk budgeting: commit base resources to {_fmt(total_fc)} total, keep contingency "
        f"flexibility down to {_fmt(sum(lo_vals))} (conservative floor) and up to {_fmt(sum(hi_vals))} (upside stretch)."
    )

    if s_comp["present"]:
        actions.append(
            f"Align staffing, promotions, and procurement to the {s_comp['period']}-period seasonal rhythm rather than flat monthly averages."
        )
    if s1["summary"]["outliers_detected"] > 0:
        actions.append(
            f"Review the {s1['summary']['outliers_detected']} flagged statistical outlier(s) in Stage 1 to verify whether they represent "
            f"one-off shocks or structural shifts requiring manual management overrides."
        )
    if ch["test_metrics"]["mape"] > 15:
        actions.append(
            f"Note that validation MAPE is {ch['test_metrics']['mape']:.1f}% — re-run forecasts with updated actuals after each period closes."
        )
    else:
        actions.append(
            f"Validation MAPE of {ch['test_metrics']['mape']:.1f}% indicates strong historical accuracy; re-calibrate quarterly or upon market shocks."
        )

    return {
        "last_actual": last_actual,
        "last_label": last_label,
        "hist_mean": hist_mean,
        "first_fc": first_fc,
        "end_fc": end_fc,
        "total_fc": total_fc,
        "avg_fc": avg_fc,
        "total_lo": float(sum(lo_vals)),
        "total_hi": float(sum(hi_vals)),
        "pct_vs_last_1": pct_vs_last_1,
        "pct_vs_last_end": pct_vs_last_end,
        "peak_fc": peak_fc,
        "trough_fc": trough_fc,
        "what_summary": what_summary,
        "why_drivers": why_drivers,
        "why_model": why_model,
        "actions": actions,
    }


def _explain_params_text(ch: dict[str, Any]) -> str:
    k = ch["key"]
    p = ch["params"]
    if k == "ses":
        a = p.get("alpha", 0.5)
        react = "rapidly adapts to the newest observation" if a >= 0.6 else ("heavily smooths random noise across past periods" if a <= 0.25 else "balances stability and recency")
        return f"Its optimal smoothing constant alpha={a} {react}."
    if k == "holt":
        a, b = p.get("alpha", 0.5), p.get("beta", 0.5)
        return (
            f"Double Exponential Smoothing uses optimal level weight alpha={a} and trend weight beta={b}: "
            f"alpha controls how fast the baseline level updates, while beta adjusts the slope when growth accelerates or slows."
        )
    if k == "holt_winters":
        return (
            f"Triple Exponential Smoothing ({p.get('mode', '')}) jointly optimizes alpha={p.get('alpha')} (level), "
            f"beta={p.get('beta')} (trend), and gamma={p.get('gamma')} (seasonal factor over s={p.get('s')} periods)."
        )
    if k == "rat":
        return (
            f"The {p.get('method', 'Ratio-to-Trend')} model fits a {p.get('trend_curve', 'linear')} secular curve "
            f"({p.get('mode', '')}) which captures the underlying growth trajectory without overreacting to short-term noise."
        )
    return f"The Box-Jenkins specification {ch['variant']} captures serial correlation dynamics directly from past lags and shocks."


def _select_representative_indices(records: list[dict[str, Any]], max_rows: int = 180) -> list[int]:
    """Select representative indices (head + flagged anomalies + recent tail) for large datasets."""
    n = len(records)
    if n <= max_rows:
        return list(range(n))
    picked: set[int] = set(range(40))
    flagged = [i for i, r in enumerate(records) if r.get("flags")]
    picked.update(flagged[:40])
    picked.update(range(max(0, n - 100), n))
    return sorted(picked)


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------
def build_management_docx(
    result: dict[str, Any],
    *,
    template_id: str = "executive",
    report_title: str = "",
    prepared_by: str = "",
    organization: str = "",
) -> bytes:
    """Build a polished Microsoft Word (.docx) management report in the requested template."""
    tpl = template_id if template_id in REPORT_TEMPLATES else "executive"
    s1, s2, s3 = result["stage1"], result["stage2"], result["stage3"]
    meta = result["input_meta"]
    ch = s3["champion"]
    narr = _build_management_narrative(result)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        # Running header / footer
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run(f"{REPORT_TEMPLATES[tpl]['name']}  |  {meta['source_label']}")
        hr.font.size = Pt(8)
        hr.font.color.rgb = _MUTED

        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = ftr.add_run(f"Generated by Time Series Studio on {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}")
        fr.font.size = Pt(8)
        fr.font.color.rgb = _MUTED

    # Cover Header Banner
    title_str = report_title.strip() or f"Time Series Forecasting & Management Report — {meta['value_col']}"
    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_after = Pt(2)
    rt = p_tag.add_run(REPORT_TEMPLATES[tpl]["name"].upper())
    rt.bold = True
    rt.font.size = Pt(9.5)
    rt.font.color.rgb = _ACCENT

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(4)
    r_ti = p_title.add_run(title_str)
    r_ti.bold = True
    r_ti.font.size = Pt(20)
    r_ti.font.color.rgb = _NAVY

    sub_parts = [
        f"Dataset: {meta['source_label']} ({s1['cleaned_count']} {s1['freq_label']} observations, s={s1['seasonal_period']})",
        f"Selected Model: {ch['variant']}",
    ]
    if organization.strip():
        sub_parts.append(f"Organization: {organization.strip()}")
    if prepared_by.strip():
        sub_parts.append(f"Prepared by: {prepared_by.strip()}")
    sub_parts.append(f"Date: {dt.datetime.now().strftime('%B %d, %Y')}")

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run("  |  ".join(sub_parts))
    r_sub.font.size = Pt(9.5)
    r_sub.font.color.rgb = _MUTED

    # Charts generated once on demand
    forecast_png = _plot_forecast_png(result)
    decomp_png = _plot_decomposition_png(result) if tpl == "comprehensive" else None
    corr_png = _plot_correlograms_png(result) if tpl == "comprehensive" else None

    # -----------------------------------------------------------------------
    # Shared Executive "WHAT & WHY" Section (all 3 templates start crisp!)
    # -----------------------------------------------------------------------
    _add_heading(doc, "1. Executive Summary: Predictive Figures (What & Why)")
    _add_callout(
        doc,
        f"WHAT IS PREDICTED ({s3['forecast_rows'][0]['label']} – {s3['forecast_rows'][-1]['label']})",
        [narr["what_summary"]],
        fill_hex="FFF7ED",
        border_hex="C2410C",
    )

    if tpl == "operational":
        _add_styled_table(
            doc,
            ["Planning Metric", "Projected Value", "Benchmark / Context"],
            [
                ["Latest Historical Actual", f"{_fmt(narr['last_actual'])} ({narr['last_label']})", f"Historical Mean: {_fmt(narr['hist_mean'])}"],
                ["Next-Period Forecast (+1)", f"{_fmt(narr['first_fc'])} ({s3['forecast_rows'][0]['label']})", f"{narr['pct_vs_last_1']:+.1f}% vs. {narr['last_label']}"],
                ["End-of-Horizon Forecast", f"{_fmt(narr['end_fc'])} ({s3['forecast_rows'][-1]['label']})", f"{narr['pct_vs_last_end']:+.1f}% vs. {narr['last_label']}"],
                [f"Cumulative {len(s3['forecast_rows'])}-Period Base Total", _fmt(narr["total_fc"]), f"Avg Run-Rate: {_fmt(narr['avg_fc'])} / period"],
                ["Conservative Planning Total (Lower 95%)", _fmt(narr["total_lo"]), "Downside 95% confidence floor"],
                ["Upside Planning Total (Upper 95%)", _fmt(narr["total_hi"]), "Stretch capacity ceiling"],
            ],
        )

    _add_callout(
        doc,
        "WHY THESE PREDICTIVE FIGURES & WHY THIS MODEL WAS SELECTED",
        [narr["why_model"], "", *narr["why_drivers"]],
        fill_hex="F1F5F9",
        border_hex="1E3A5F",
    )

    # Predictive Forecast Chart
    _add_heading(doc, "2. Forecast Trajectory & 95% Confidence Intervals")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(forecast_png, width=Inches(6.8))

    # Predictive Figures Table (with % change vs last actual)
    fc_table_rows = []
    for r in s3["forecast_rows"]:
        chg = ((float(r["forecast"]) - narr["last_actual"]) / abs(narr["last_actual"]) * 100.0) if abs(narr["last_actual"]) > 1e-9 else 0.0
        half_band = 0.5 * (float(r["upper_95"]) - float(r["lower_95"]))
        fc_table_rows.append([
            f"+{r['step']}",
            r["label"],
            _fmt(r["forecast"]),
            f"{chg:+.1f}%",
            _fmt(r["lower_95"]),
            _fmt(r["upper_95"]),
            f"±{_fmt(half_band)}",
        ])
    _add_styled_table(
        doc,
        ["Step", "Future Period", "Point Forecast", f"vs. {narr['last_label']}", "Lower 95% PI", "Upper 95% PI", "Margin (±)"],
        fc_table_rows,
    )

    # -----------------------------------------------------------------------
    # Template-Specific Deep Sections
    # -----------------------------------------------------------------------
    if tpl in ("executive", "operational"):
        _add_heading(doc, "3. Structural Component Audit & Model Benchmarking")
        comp_rows = [[c["name"], c["status"], c["message"]] for c in s2["components"]]
        _add_styled_table(doc, ["Component", "Status", "Statistical Finding & Impact on Forecast"], comp_rows)

        lb_rows = [
            [
                f"#{r['rank']}" + (" ★" if r["is_champion"] else ""),
                r["family"],
                r["variant"],
                _fmt(r["test_metrics"]["rmse"]),
                _fmt(r["test_metrics"]["mse"]),
                _fmt(r["test_metrics"]["mae"]),
                f"{_fmt(r['test_metrics']['mape'])}%",
            ]
            for r in s3["leaderboard"]
        ]
        champ_idx = next((i for i, r in enumerate(s3["leaderboard"]) if r["is_champion"]), 0)
        _add_styled_table(
            doc,
            ["Rank", "Model Family", "Best Fitted Parameters", "RMSE", "MSE (MSD)", "MAE (MAD)", "MAPE"],
            lb_rows,
            highlight_row_idx=champ_idx,
        )

        if tpl == "operational" and s2["components"][1].get("indices"):
            _add_heading(doc, "4. Seasonal Planning Calendar Indices", level=2)
            idxs = s2["components"][1]["indices"]
            cal_rows = [[f"Season {i+1}", f"{val:.4f}", f"{(val - 1.0)*100:+.1f}%" if s2["mode"] == "multiplicative" else _fmt(val)] for i, val in enumerate(idxs)]
            _add_styled_table(doc, ["Season Slot", "Seasonal Index", "Variance vs. Baseline"], cal_rows)

        if tpl == "operational":
            _add_heading(doc, "5. Historical Baseline Data (Cleaned Input)")
            rep_idx = _select_representative_indices(s1["records"], max_rows=180)
            if len(rep_idx) < len(s1["records"]):
                p_note = doc.add_paragraph()
                p_note.add_run(
                    f"Note: Dataset contains {len(s1['records']):,} observations. Showing {len(rep_idx)} representative rows "
                    f"(earliest 40, flagged anomalies, and most recent 100); export Excel/CSV for all rows."
                ).font.size = Pt(9)
            hist_rows = [[s1["records"][i]["t"], s1["records"][i]["label"], s1["records"][i]["raw_value"] or "—", _fmt(s1["records"][i]["value"]), ", ".join(s1["records"][i]["flags"]) or "Clean"] for i in rep_idx]
            _add_styled_table(doc, ["t", "Period", "Raw Input", "Cleaned Y_t", "Quality Flag"], hist_rows)

        _add_heading(doc, "Management Recommendations & Risk Controls")
        _add_bullets(doc, narr["actions"])

    else:
        # COMPREHENSIVE TEMPLATE: All Stages 1, 2, 3, Charts, Trials & Full Data
        _add_heading(doc, "3. Stage 1 — Data Cleaning, Quality & Full Cleaned Dataset")
        p_s1 = doc.add_paragraph()
        p_s1.add_run(
            f"Raw rows: {s1['raw_row_count']} → Cleaned rows: {s1['cleaned_count']} "
            f"({s1['freq_label']}, seasonal period s={s1['seasonal_period']}). "
            f"Duplicates merged: {s1['summary']['duplicates_resolved']}, Missing imputed: {s1['summary']['missing_imputed']}, "
            f"Gaps inserted: {s1['summary']['gaps_inserted']}, Outliers detected: {s1['summary']['outliers_detected']}."
        ).font.size = Pt(10)

        log_rows = [[item["step"], item["status"].upper(), item["detail"]] for item in s1["cleaning_log"]]
        _add_styled_table(doc, ["Cleaning Step", "Status", "Audit Detail"], log_rows)

        _add_heading(doc, "4. Stage 2 — Component Decomposition & Correlogram Diagnostics")
        p_dec = doc.add_paragraph()
        p_dec.add_run(
            f"Mode: {s2['mode'].upper()} ({s2['mode_note']}). "
            f"Missing components: {', '.join(s2['missing_components']) if s2['missing_components'] else 'None (all 4 present)'}. "
            f"Stage 2 Model Advisor Recommendation: {s2['primary_recommendation']['family']} — {s2['primary_recommendation']['reason']}"
        ).font.size = Pt(10)

        comp_rows = [[c["name"], c["status"], c["message"]] for c in s2["components"]]
        _add_styled_table(doc, ["Time Series Component", "Status", "Diagnostic Evidence"], comp_rows)

        if decomp_png:
            p_dimg = doc.add_paragraph()
            p_dimg.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_dimg.add_run().add_picture(decomp_png, width=Inches(6.8))

        if corr_png:
            p_cimg = doc.add_paragraph()
            p_cimg.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cimg.add_run().add_picture(corr_png, width=Inches(6.8))

        acf_rows = [
            [
                r["lag"], r["acf"], "Yes" if r["significant"] else "No",
                r["pacf"] if r["pacf"] is not None else "—",
                "Yes" if r.get("pacf_significant") else ("No" if r["pacf"] is not None else "—"),
                r["t_stat"], r["lbq"], r["lbq_p"],
            ]
            for r in s2["acf_pacf"].get("rows", [])
        ]
        if acf_rows:
            _add_styled_table(doc, ["Lag", "ACF", "ACF Sig.", "PACF", "PACF Sig.", "T-Stat", "LBQ", "LBQ p-val"], acf_rows)

        _add_heading(doc, "5. Stage 3 — Hit-and-Trial Parameter Optimization & Model Leaderboard")
        lb_rows = [
            [
                f"#{r['rank']}" + (" ★" if r["is_champion"] else ""),
                r["family"],
                r["variant"],
                _fmt(r["selection_error"]),
                _fmt(r["test_metrics"]["rmse"]),
                _fmt(r["test_metrics"]["mse"]),
                _fmt(r["test_metrics"]["mae"]),
                f"{_fmt(r['test_metrics']['mape'])}%",
                r["trials_tested"],
            ]
            for r in s3["leaderboard"]
        ]
        champ_idx = next((i for i, r in enumerate(s3["leaderboard"]) if r["is_champion"]), 0)
        _add_styled_table(
            doc,
            ["Rank", "Family", "Best Variant & Parameters", f"Select ({s3['metric']})", "Test RMSE", "Test MSE", "Test MAE", "Test MAPE", "Trials"],
            lb_rows,
            highlight_row_idx=champ_idx,
        )

        # Top Hit-and-Trial Trials across tested families
        trial_summary_rows = []
        for fam, trials in s3["trial_logs"].items():
            for rank_t, tr in enumerate(trials[:5], start=1):
                param_str = ", ".join(
                    f"{k}={tr[k]}" for k in ("alpha", "beta", "gamma", "phi", "order", "method", "trend_curve", "mode") if k in tr and tr[k] not in (None, "")
                )
                trial_summary_rows.append([
                    fam.upper(), f"#{rank_t}", param_str, _fmt(tr.get("score")),
                    _fmt(tr["out"]["mse"]), _fmt(tr["out"]["mae"]), f"{_fmt(tr['out']['mape'])}%",
                ])
        if trial_summary_rows:
            _add_heading(doc, "Top Hit-and-Trial Parameter Candidates Per Model Family", level=2)
            _add_styled_table(
                doc,
                ["Family", "Trial Rank", "Tested Parameters", f"Score ({s3['metric']})", "MSE", "MAE", "MAPE"],
                trial_summary_rows,
            )

        _add_heading(doc, "6. Complete Historical Data, Decomposition & Model Fit Schedule")
        ser = s2["series"]
        champ_fit = s3["model_curves"][ch["key"]]["fitted"]
        rep_idx = _select_representative_indices(s1["records"], max_rows=180)
        if len(rep_idx) < len(s1["records"]):
            p_note = doc.add_paragraph()
            p_note.add_run(
                f"Note: Dataset contains {len(s1['records']):,} observations. Showing {len(rep_idx)} representative rows "
                f"(earliest 40, flagged anomalies, and most recent 100); export Excel/CSV for all rows."
            ).font.size = Pt(9)
        full_data_rows = []
        for i in rep_idx:
            r = s1["records"][i]
            fv = champ_fit[i]
            err = (float(r["value"]) - float(fv)) if fv is not None else None
            full_data_rows.append([
                r["t"], r["label"], _fmt(r["value"]),
                _fmt(ser["trend"][i]), _fmt(ser["seasonal"][i]), _fmt(ser["cyclical"][i]),
                _fmt(fv), _fmt(err) if err is not None else "—", ", ".join(r["flags"]) or "Clean",
            ])
        _add_styled_table(
            doc,
            ["t", "Period", "Cleaned Y_t", "Trend T_t", "Seasonal S_t", "Cyclical C_t", "Champion Fit", "Residual", "Flags"],
            full_data_rows,
        )

        _add_heading(doc, "7. Management Action Plan & Risk Considerations")
        _add_bullets(doc, narr["actions"])

    out_buf = io.BytesIO()
    doc.save(out_buf)
    return out_buf.getvalue()
