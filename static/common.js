/* Shared navigation, theme, session state, and SVG charting for Time Series Studio */

window.TS = (() => {
  const FAMILY_COLORS = {
    ses: "#0ea5e9",
    holt: "#f97316",
    holt_winters: "#10b981",
    rat: "#eab308",
    arima: "#a855f7",
  };

  function getSid() {
    let sid = localStorage.getItem("ts_sid");
    if (!sid) {
      sid = "default";
      localStorage.setItem("ts_sid", sid);
    }
    return sid;
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (m) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[m]));
  }

  function fmtNum(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    const n = Number(v);
    if (Math.abs(n) >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 2 });
    if (Math.abs(n) >= 10) return n.toFixed(2);
    return n.toFixed(4);
  }

  function applyTheme(t) {
    const mode = t === "dark" ? "dark" : "day";
    localStorage.setItem("ts_theme", mode);
    document.documentElement.setAttribute("data-theme", mode === "dark" ? "dark" : "light");
    const btn = document.getElementById("themeBtn");
    if (btn) btn.textContent = mode === "dark" ? "Theme: Night" : "Theme: Day";
  }

  function initChrome(activePage) {
    applyTheme(localStorage.getItem("ts_theme") || "day");
    const hdr = document.getElementById("appHeader");
    if (!hdr) return;

    const links = [
      { id: "setup", href: "/", num: "0", label: "Data & Setup" },
      { id: "stage1", href: "/stage1", num: "1", label: "Stage 1: Clean" },
      { id: "stage2", href: "/stage2", num: "2", label: "Stage 2: Decompose" },
      { id: "stage3", href: "/stage3", num: "3", label: "Stage 3: Optimize & Forecast" },
    ];

    hdr.innerHTML = `
      <a class="brand" href="/">
        <img src="/logo.png" alt="Time Series Studio Logo" class="logo-img" />
        <div>
          <h1>Time Series Studio</h1>
          <p id="hdrSourceLabel">Loading active session...</p>
        </div>
      </a>
      <nav class="page-nav">
        ${links.map((l) => `
          <a class="nav-link ${l.id === activePage ? "active" : ""}" href="${l.href}">
            <span class="nav-badge">${l.num}</span>${l.label}
          </a>
        `).join("")}
      </nav>
      <div class="hdr-actions">
        <button id="exportDocxTopBtn" class="hidden primary">Word Report (.docx)</button>
        <button id="exportExcelBtn" class="hidden">Excel (.xlsx)</button>
        <button id="exportCsvBtn" class="hidden">CSV</button>
        <button id="themeBtn">Theme: Day</button>
        <button id="logoutBtn" title="Sign out">Sign Out</button>
      </div>
    `;
    applyTheme(localStorage.getItem("ts_theme") || "day");
    document.getElementById("themeBtn").onclick = () => {
      const cur = localStorage.getItem("ts_theme") || "day";
      applyTheme(cur === "dark" ? "day" : "dark");
    };
    document.getElementById("logoutBtn").onclick = async () => {
      await fetch("/api/logout", { method: "POST" }).catch(() => {});
      window.location.href = "/login";
    };

    if (!document.getElementById("tooltip")) {
      const tt = document.createElement("div");
      tt.id = "tooltip";
      tt.className = "tooltip";
      document.body.appendChild(tt);
    }
  }

  function showTooltip(evt, html) {
    const tt = document.getElementById("tooltip");
    if (!tt) return;
    tt.innerHTML = html;
    tt.style.display = "block";
    tt.style.left = Math.min(window.innerWidth - 230, evt.clientX + 12) + "px";
    tt.style.top = Math.max(10, evt.clientY - 28) + "px";
  }
  function hideTooltip() {
    const tt = document.getElementById("tooltip");
    if (tt) tt.style.display = "none";
  }

  async function apiJson(url, body = null) {
    const opts = body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, sid: getSid() }) }
      : {};
    const r = await fetch(url, opts);
    if (r.status === 401) {
      window.location.href = "/login";
      throw new Error("Authentication required.");
    }
    const data = await r.json();
    if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  async function loadStateOrRedirect(allowEmpty = false) {
    const st = await apiJson(`/api/state?sid=${encodeURIComponent(getSid())}`);
    const lbl = document.getElementById("hdrSourceLabel");
    if (st.has_result && st.result) {
      const meta = st.result.input_meta;
      const s1 = st.result.stage1;
      if (lbl) lbl.textContent = `${meta.source_label} • ${s1.cleaned_count} rows (${s1.freq_label}, s=${s1.seasonal_period})`;
      enableExports(st.result);
      return st;
    }
    if (lbl) lbl.textContent = "No dataset analyzed yet";
    if (!allowEmpty) {
      // Auto-run default sample so opening /stage1 directly still shows a rich experience, or redirect cleanly
      const emptyEl = document.getElementById("emptyStateBanner");
      if (emptyEl) emptyEl.classList.remove("hidden");
    }
    return st;
  }

  async function downloadWordReport(result, opts = {}) {
    const tpl = opts.template_id || "comprehensive";
    const r = await fetch("/api/export-docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sid: getSid(),
        analysis_result: result,
        template_id: tpl,
        report_title: opts.report_title || "",
        prepared_by: opts.prepared_by || "",
        organization: opts.organization || "",
      }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${r.status}`);
    }
    const blob = await r.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `management_report_${tpl}.docx`;
    a.click();
  }

  function enableExports(result) {
    const docxBtn = document.getElementById("exportDocxTopBtn");
    const exBtn = document.getElementById("exportExcelBtn");
    const csvBtn = document.getElementById("exportCsvBtn");
    if (!exBtn || !csvBtn) return;
    if (docxBtn) {
      docxBtn.classList.remove("hidden");
      docxBtn.onclick = () => downloadWordReport(result, {});
    }
    exBtn.classList.remove("hidden");
    csvBtn.classList.remove("hidden");
    exBtn.onclick = async () => {
      const r = await fetch("/api/export-excel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sid: getSid(), analysis_result: result }),
      });
      const blob = await r.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "timeseries_analysis_report.xlsx";
      a.click();
    };
    csvBtn.onclick = () => {
      const s2 = result.stage2;
      const s3 = result.stage3;
      const lines = ["Period,Type,Actual_Y,Trend_T,Seasonal_S,Cyclical_C,Irregular_I,Champion_Fit_or_Forecast,Lower_95,Upper_95"];
      const champCurve = s3.model_curves[s3.champion.key];
      s2.labels.forEach((lbl, i) => {
        lines.push([lbl, "Historical", s2.series.actual[i], s2.series.trend[i], s2.series.seasonal[i], s2.series.cyclical[i], s2.series.irregular[i], champCurve.fitted[i] ?? "", "", ""].join(","));
      });
      s3.forecast_rows.forEach((r) => {
        lines.push([r.label, "Forecast", "", "", "", "", "", r.forecast, r.lower_95, r.upper_95].join(","));
      });
      const blob = new Blob([lines.join("\n")], { type: "text/csv" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "timeseries_forecast.csv";
      a.click();
    };
  }

  function _downsampleIndices(data, maxPts = 650) {
    const n = data.length;
    if (n <= maxPts) return Array.from({ length: n }, (_, i) => i);
    const buckets = Math.floor(maxPts / 2);
    const size = n / buckets;
    const out = [0];
    for (let b = 0; b < buckets; b++) {
      const start = Math.floor(b * size);
      const end = Math.min(n, Math.floor((b + 1) * size));
      let minI = -1, maxI = -1, minV = Infinity, maxV = -Infinity;
      for (let i = start; i < end; i++) {
        const v = data[i];
        if (v === null || v === undefined || !Number.isFinite(v)) continue;
        if (v < minV) { minV = v; minI = i; }
        if (v > maxV) { maxV = v; maxI = i; }
      }
      if (minI >= 0 && maxI >= 0) {
        if (minI < maxI) { out.push(minI, maxI); }
        else if (maxI < minI) { out.push(maxI, minI); }
        else { out.push(minI); }
      }
    }
    if (out[out.length - 1] !== n - 1) out.push(n - 1);
    return out;
  }

  function drawLineChart(svgEl, { labels, seriesList, height = 280, zeroLine = false, band = null, markers = null }) {
    const W = 1000, H = height;
    const pad = { l: 64, r: 24, t: 18, b: 36 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const allVals = [];
    seriesList.forEach((s) => {
      for (let i = 0; i < s.data.length; i++) {
        const v = s.data[i];
        if (v !== null && v !== undefined && Number.isFinite(v)) allVals.push(v);
      }
    });
    if (band) {
      band.lo.forEach((v) => { if (Number.isFinite(v)) allVals.push(v); });
      band.hi.forEach((v) => { if (Number.isFinite(v)) allVals.push(v); });
    }
    if (zeroLine) allVals.push(0);
    if (!allVals.length) { svgEl.innerHTML = ""; return; }

    let yMin = allVals[0], yMax = allVals[0];
    for (let i = 1; i < allVals.length; i++) {
      if (allVals[i] < yMin) yMin = allVals[i];
      if (allVals[i] > yMax) yMax = allVals[i];
    }
    if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
    const margin = (yMax - yMin) * 0.08;
    yMin -= margin; yMax += margin;

    const n = Math.max(2, labels.length);
    const xOf = (i) => pad.l + (i / (n - 1)) * pw;
    const yOf = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

    let html = "";
    for (let k = 0; k <= 4; k++) {
      const val = yMin + (k / 4) * (yMax - yMin);
      const yy = yOf(val);
      html += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="var(--border)" stroke-dasharray="3,3" />`;
      html += `<text x="${pad.l - 8}" y="${yy + 4}" text-anchor="end" font-size="11.5" fill="var(--muted)">${fmtNum(val)}</text>`;
    }
    if (zeroLine && yMin < 0 && yMax > 0) {
      const zy = yOf(0);
      html += `<line x1="${pad.l}" y1="${zy}" x2="${W - pad.r}" y2="${zy}" stroke="var(--muted)" stroke-width="1" />`;
    }

    const step = Math.max(1, Math.ceil(labels.length / 11));
    for (let i = 0; i < labels.length; i++) {
      if (i % step === 0 || i === labels.length - 1) {
        html += `<text x="${xOf(i)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="var(--muted)">${esc(labels[i])}</text>`;
      }
    }

    if (band && band.startIdx > 0) {
      const dx = xOf(band.startIdx - 0.5);
      html += `<line x1="${dx}" y1="${pad.t}" x2="${dx}" y2="${H - pad.b}" stroke="var(--muted)" stroke-dasharray="5,4" />`;
      const ptsTop = band.hi.map((v, idx) => `${xOf(band.startIdx + idx)},${yOf(v)}`).join(" ");
      const ptsBot = [...band.lo].reverse().map((v, idx) => `${xOf(band.startIdx + (band.lo.length - 1 - idx))},${yOf(v)}`).join(" ");
      html += `<polygon points="${ptsTop} ${ptsBot}" fill="var(--accent)" fill-opacity="0.16" />`;
    }

    seriesList.forEach((s) => {
      const idxs = _downsampleIndices(s.data, 700);
      let d = "";
      let started = false;
      for (let j = 0; j < idxs.length; j++) {
        const i = idxs[j];
        const v = s.data[i];
        if (v === null || v === undefined || !Number.isFinite(v)) { started = false; continue; }
        d += `${started ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)} `;
        started = true;
      }
      const dash = s.dashed ? ' stroke-dasharray="6,4"' : "";
      html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.3}"${dash} />`;
    });

    // Only draw visible flagged markers (capped at 150 to keep DOM light)
    if (markers) {
      let drawn = 0;
      for (let i = 0; i < labels.length && drawn < 150; i++) {
        if (!markers[i]?.length) continue;
        const primary = seriesList[0]?.data[i];
        if (primary === null || primary === undefined || !Number.isFinite(primary)) continue;
        const fill = markers[i].some((f) => f.includes("outlier")) ? "#be123c" : "#f59e0b";
        html += `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(primary).toFixed(1)}" r="5" fill="${fill}" stroke="#fff" stroke-width="1.4" />`;
        drawn++;
      }
    }

    // Single crosshair + transparent overlay rect for O(1) DOM hover across 100k+ points
    html += `<line class="crosshair" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="var(--muted)" stroke-dasharray="3,3" style="display:none" />`;
    html += `<rect class="hover-pad" x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair" />`;

    svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svgEl.innerHTML = html;

    const ch = svgEl.querySelector(".crosshair");
    const hp = svgEl.querySelector(".hover-pad");
    if (hp && ch) {
      hp.addEventListener("mousemove", (e) => {
        const rect = svgEl.getBoundingClientRect();
        const svgX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
        const ratio = Math.max(0, Math.min(1, (svgX - pad.l) / pw));
        const idx = Math.round(ratio * (labels.length - 1));
        const cx = xOf(idx);
        ch.setAttribute("x1", cx);
        ch.setAttribute("x2", cx);
        ch.style.display = "block";
        const tipLines = seriesList
          .map((s) => {
            const vv = s.data[idx];
            return vv !== null && vv !== undefined && Number.isFinite(vv) ? `${esc(s.name)}: <b>${fmtNum(vv)}</b>` : null;
          })
          .filter(Boolean)
          .join("<br/>");
        const flagTxt = markers?.[idx]?.length ? `<br/>Flags: ${markers[idx].join(", ")}` : "";
        showTooltip(e, `<b>${esc(labels[idx])}</b><br/>${tipLines}${flagTxt}`);
      });
      hp.addEventListener("mouseleave", () => {
        ch.style.display = "none";
        hideTooltip();
      });
    }
  }

  function drawCorrelogram(svgEl, acfInfo, kind = "acf") {
    const isPacf = kind === "pacf";
    const rawRows = acfInfo.rows || [];
    const rows = isPacf ? rawRows.filter((r) => r.pacf !== null && r.pacf !== undefined) : rawRows;
    const W = 560, H = 250, pad = { l: 48, r: 16, t: 18, b: 34 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    if (!rows.length) {
      svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svgEl.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" font-size="12.5" fill="var(--muted)">Not enough lags for ${isPacf ? "PACF" : "ACF"}</text>`;
      return;
    }

    const yOf = (v) => pad.t + (1 - (Math.max(-1, Math.min(1, v)) + 1) / 2) * ph;
    const zeroY = yOf(0);
    const crit = Number(acfInfo.crit_95 || 0);
    const cTop = yOf(crit);
    const cBot = yOf(-crit);

    let html = "";
    [-1, -0.5, 0, 0.5, 1].forEach((t) => {
      const yy = yOf(t);
      html += `<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="var(--border)" stroke-width="${t === 0 ? 1.4 : 1}" stroke-dasharray="${t === 0 ? "none" : "3,3"}" />`;
      html += `<text x="${pad.l - 7}" y="${yy + 4}" text-anchor="end" font-size="11" fill="var(--muted)">${t.toFixed(1)}</text>`;
    });

    if (crit > 0 && crit < 1) {
      html += `<line x1="${pad.l}" y1="${cTop}" x2="${W - pad.r}" y2="${cTop}" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="5,4" />`;
      html += `<line x1="${pad.l}" y1="${cBot}" x2="${W - pad.r}" y2="${cBot}" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="5,4" />`;
      html += `<text x="${W - pad.r - 2}" y="${cTop - 4}" text-anchor="end" font-size="10" fill="#ef4444">+/-${crit.toFixed(2)} (95%)</text>`;
    }

    const slot = pw / rows.length;
    const bw = Math.max(4, Math.min(18, slot * 0.52));
    rows.forEach((r, idx) => {
      const cx = pad.l + (idx + 0.5) * slot;
      const val = Number(isPacf ? r.pacf : r.acf);
      const isSig = isPacf ? Boolean(r.pacf_significant) : Boolean(r.significant);
      const valY = yOf(val);
      const top = Math.min(zeroY, valY);
      const h = Math.max(2, Math.abs(zeroY - valY));
      const col = isSig ? "var(--accent)" : "var(--accent-2)";
      const tip = isPacf
        ? `Lag ${r.lag}<br/>PACF: <b>${val}</b><br/>95% limit: &plusmn;${crit.toFixed(3)}<br/>${isSig ? "<b>Significant spike</b>" : "Within 95% bounds"}`
        : `Lag ${r.lag}<br/>ACF: <b>${val}</b><br/>T: ${r.t_stat} | LBQ: ${r.lbq} (p=${r.lbq_p})`;
      html += `<rect x="${cx - bw / 2}" y="${top}" width="${bw}" height="${h}" rx="2" fill="${col}" class="pt-hover" data-tip="${tip}" />`;
      html += `<circle cx="${cx}" cy="${valY}" r="${Math.min(4.2, bw * 0.45)}" fill="${col}" class="pt-hover" data-tip="${tip}" />`;
      if (rows.length <= 15 || idx % 2 === 0 || idx === rows.length - 1) {
        html += `<text x="${cx}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="var(--muted)">${r.lag}</text>`;
      }
    });

    svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svgEl.innerHTML = html;
    svgEl.querySelectorAll(".pt-hover").forEach((el) => {
      el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  function drawAcfChart(svgEl, acfInfo) {
    drawCorrelogram(svgEl, acfInfo, "acf");
  }

  return {
    FAMILY_COLORS,
    esc,
    fmtNum,
    initChrome,
    apiJson,
    loadStateOrRedirect,
    enableExports,
    downloadWordReport,
    drawLineChart,
    drawCorrelogram,
    drawAcfChart,
  };
})();
