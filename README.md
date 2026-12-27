<div align="center">
  <img src="static/logo.png" alt="Time Series Studio Logo" width="110" />
  <h1>Time Series Studio</h1>
  <p>
    <strong>An End-to-End, 3-Stage Time Series Cleaning, Decomposition, Hit-and-Trial Optimization &amp; Executive Word Reporting Platform</strong>
  </p>
  <p>
    Clean messy spreadsheets &bull; Diagnose missing components &bull; Inspect ACF/PACF correlograms &bull; Optimize SES, Holt, Holt-Winters, Ratio-to-Trend &amp; ARIMA/SARIMA &bull; Export board-ready Word (<code>.docx</code>) &amp; Excel (<code>.xlsx</code>) reports
  </p>
</div>

> **Time Series Studio** is a self-contained, password-protected forecasting application that guides analysts and managers through a clean 3-stage pipeline: **(1) cleaning messy CSV/Excel data**, **(2) decomposing Trend, Seasonal, Cyclical, and Irregular components while flagging missing patterns**, and **(3) running transparent hit-and-trial optimization** across Exponential Smoothing (Single, Double, Triple), Ratio-to-Trend, and ARIMA/SARIMA models—complete with interactive ACF/PACF correlograms and one-click Microsoft Word (`.docx`) management reports explaining *what* is predicted and *why*.

---

## What We Offer

**Time Series Studio** turns raw, messy business time-series files into audited forecasts and executive-ready management reports across **4 dedicated, uncluttered web pages**:

### Stage 0 — Smart Data Ingestion & Schema Detection (`/`)
- Upload **CSV, TSV, Excel (`.xlsx`, `.xls`)**, paste tabular data, or explore **5 built-in sample datasets**.
- Automatically recognizes standard dates, **Fiscal Years** (`1989-90` – `2006-07`), paired **Year + Quarter/Month** columns (forward-filling blank Year cells), and numeric period indices.
- Intelligently selects the true observed target series (`Sales`, `Production`, `Observed yt`) instead of derived columns (`3MMA`, `Forecast`, `Residual`).

### Stage 1 — Automated Data Cleaning & Audit (`/stage1`)
- Strips currency/formatting artifacts (`$1,240.50`), removes summary footer rows (`MEAN`, `SD`) and trailing blank `FORECAST` placeholder rows, sorts chronologically, and merges duplicate timestamps (`mean`, `sum`, `first`, `last`).
- Inserts missing calendar grid gaps, imputes missing values (`linear`, `seasonal_mean`, `ffill`, `bfill`, `median`, or `drop`), and flags/adjusts detrended MAD + IQR outliers.
- Tracks every change in a **Cleaning Audit Log** and a paginated **Cleaned Observations** table (built to scale smoothly from `12` rows to `100,000+` rows).

### Stage 2 — 4-Component Decomposition, Correlograms & Model Advisor (`/stage2`)
- Decomposes the cleaned series into **Secular Trend ($T_t$)**, **Seasonal Variation ($S_t$)**, **Cyclical Variation ($C_t$)**, and **Irregular / Random ($I_t$)** in Additive or Multiplicative form.
- Explicitly tells you **which components are Present vs. Missing** with statistical proof (OLS trend slope/$R^2$/$p$-value, Spearman $\rho$, seasonal ANOVA & strength $F_S$, cyclical persistence, ADF stationarity test, and Ljung-Box `LBQ`).
- **Model Recommendation Engine** suggests the right model family based on detected patterns.
- Interactive side-by-side **ACF & PACF Correlograms** with $\pm 1.96/\sqrt{N}$ 95% confidence limits and **Original ($Y_t$) vs. 1st Differenced ($\Delta Y_t$)** toggling.

### Stage 3 — Hit-and-Trial Parameter Tuning, Forecasting & Management Reports (`/stage3`)
- Runs transparent hit-and-trial grid searches plus `L-BFGS-B` optimization to minimize your chosen metric (**RMSE**, **MSE/MSD**, **MAE/MAD**, or **MAPE**) across 5 model families:
  1. **Single Exponential Smoothing (SES)** ($\alpha$)
  2. **Double Exponential Smoothing (Holt)** ($\alpha, \beta$, plus damped $\phi$ and an interactive $9 \times 9$ error heatmap)
  3. **Triple Exponential Smoothing (Holt-Winters)** ($\alpha, \beta, \gamma$ Additive & Multiplicative)
  4. **Ratio-to-Trend (`RAT`) & Ratio-to-Moving-Average (`RMA`)** (Linear, Quadratic, Exponential curves)
  5. **ARIMA / SARIMA** $(p, d, q)(P, D, Q)_s$
- Generates $h$-step forecasts with **95% Prediction Intervals**, interactive multi-model overlay charts, multi-sheet **Excel (`.xlsx`)** exports, CSV exports, and **3 Microsoft Word (`.docx`) Management Report Templates** with embedded high-DPI charts and detailed **"What & Why"** narratives:
  - **Executive Decision Brief** — C-suite summary of predicted figures, drivers, scenario bounds, and management actions.
  - **Comprehensive Management & Technical Report** — Full audit trail across Stages 1–3, decomposition & correlogram plots, trial logs, and data schedules.
  - **Operational Planning & Budget Pack** — Cumulative horizon totals, Conservative/Base/Upside targets, seasonal planning indices, and historical baseline.

### Built-In Security & Protection
- **Authentication Gate (`/login`)**: Salted **PBKDF2-HMAC-SHA256** (`200,000` iterations) login screen with per-process HMAC-SHA256 signed `HttpOnly` cookies and login rate limiting.
- **Tamper-Evident Encrypted Build (`protect_app.py`)**: Packages compiled Python bytecode and static UI assets into a **Fernet (AES-128-CBC + HMAC-SHA256)** encrypted bundle (`bundle.enc`) verified by SHA-256 before launch.

---

## Why Time Series Studio Is Unique

| Capability | Typical Forecasting Scripts / Spreadsheets | Time Series Studio |
|---|---|---|
| **Workflow Structure** | Dense single-page notebooks or manual Excel tabs | **4 clean, full-width dedicated pages** guiding you step-by-step from raw data to board report |
| **Component Clarity** | Plots lines without stating what is missing | **Explicitly flags Present vs. Missing** ($T, S, C, I$) with ANOVA, $R^2$, ADF, and `LBQ` tests + recommends the right model |
| **Parameter Tuning** | Black-box `auto_fit` hiding tried values | **Transparent Hit-and-Trial Log** + interactive **Double Smoothing ($\alpha \times \beta$) Error Heatmap** |
| **Real Business Data** | Breaks on fiscal years, merged year cells, or footer rows | **Auto-handles `1989-90` fiscal spans, blank Year cells, currency symbols, and `MEAN`/`SD` footer rows** |
| **Executive Storytelling** | Outputs only numbers or CSVs | **Downloads formatted Word (`.docx`) reports** with embedded charts explaining **WHAT** is predicted and **WHY** in business language |
| **Privacy & Scale** | Cloud API dependencies or browser freezes on big data | **100% self-contained Python/SVG** (zero external CDNs) scaling cleanly up to **100,000+ rows** |

---

## How to Use

### Step-by-Step Workflow
1. **Sign In (`/login`)**: Enter your configured username and password on the Sign-In screen.
2. **Data & Setup (`/`)**: Drop a `.csv`, `.xlsx`, `.xls`, `.tsv` file, paste tabular data, or pick a built-in sample. Confirm the auto-detected Time, optional Quarter/Month, and Target columns, then click **Run 3-Stage Analysis & Open Stage 1**.
3. **Stage 1 — Clean (`/stage1`)**: Review the Cleaning Audit Log, inspect flagged outliers or imputed gaps, adjust Missing/Duplicate/Outlier rules if needed, and click **Re-Apply Cleaning**.
4. **Stage 2 — Decompose (`/stage2`)**: Check which components ($T, S, C, I$) are Present vs. Missing, read the **Suggested Primary Model**, inspect the 2×2 component plots, and toggle Original vs. 1st Differenced **ACF & PACF Correlograms**.
5. **Stage 3 — Optimize & Export (`/stage3`)**:
   - Inspect the **Champion Model**, **Model Comparison Leaderboard**, and **Hit-and-Trial Parameter Explorer** (including the $(\alpha, \beta)$ heatmap).
   - Toggle model overlays on the forecast chart and inspect the **95% Prediction Interval** schedule.
   - Choose one of the **3 Word Management Report templates** (optionally add Title, Organization, and Prepared By) and click **Download Word Report (.docx)**, or export **Excel (`.xlsx`)** / **CSV**.

---

## Running Locally

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 2. Run the server
python app.py --port 8775
```
Open `http://127.0.0.1:8775` in your browser. On Windows, you can also run `launch.bat` or double-click `Time Series Studio.lnk`.

To build the encrypted local bundle in `dist_protected/`:
```bash
python protect_app.py
```

---

## Deploying Live Directly on GitHub Pages (`docs/`)

This repository includes a **100% browser-based static edition** in [`docs/index.html`](docs/index.html) that runs directly on **GitHub Pages** with zero backend server required:

1. Upload this repository (including the `docs/` folder) to **GitHub**.
2. Open your repository on GitHub → **Settings** → **Pages**.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select branch **`main`** and folder **`/docs`**, then click **Save**.
4. GitHub will publish your live link at `https://<your-username>.github.io/<your-repo>/` within ~1 minute.

> **Security Note:** GitHub Pages serves static HTML/JavaScript publicly; use the Python backend option below if you need true server-side code protection and server-side authentication.

---

## Deploying the Python Backend Live from GitHub

To run the full Python engine (`python-docx`, `statsmodels`, and Fernet-protected authentication) in the cloud, push to a **Private GitHub repository** and connect it to:

- **Render (`Procfile` + `requirements.txt`):**
  1. Push this repository to a **Private** GitHub repo.
  2. On [Render](https://render.com), choose **New + → Web Service** and connect your repo.
  3. Build Command: `pip install -r requirements.txt` | Start Command: `python app.py --host 0.0.0.0 --port $PORT --no-browser`.
- **Railway / Fly.io / Hugging Face Spaces (`Dockerfile`):**
  - Connect your GitHub repository; `Dockerfile` configures Python 3.12, installs `requirements.txt`, and starts `app.py` automatically.
