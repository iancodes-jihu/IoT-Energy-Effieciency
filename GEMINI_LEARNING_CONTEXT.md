# GEMINI_LEARNING_CONTEXT — IoT Energy Efficiency Predictor

> **Purpose:** Complete, self-contained technical ground truth for the **IoT Energy Efficiency Predictor** (Kelompok 6, Sistem Cerdas, Teknik Komputer, Universitas Borneo Tarakan).
> **Verification Rule:** All architecture, parameters, formulas, metrics, and code references in this document are verified directly from the repository source files and serialized artifacts (`dataset/beban_listrik_asli.csv`, `lstm_inference.npz`). Any feature requested in external prompts that is absent from the actual code is explicitly marked **UNVERIFIED / NOT PRESENT IN SOURCE CODE**.

---

## 1. Project Identity & Terminology Glossary

- **Project Name:** IoT Energy Efficiency Predictor (`Kelompok 6 — Prediksi Beban Listrik (LSTM)`)
- **Problem Type:** Univariate daily electrical load time-series forecasting (`7` past days $\rightarrow$ `1` next day).
- **Key Terms:**
  - **Active Power (`kW`):** Instantaneous rate of electrical energy transfer. A daily average active power of $1.0\text{ kW}$ equals $24\text{ kWh}$ of energy consumed in that 24-hour day.
  - **Energy (`kWh`):** Power accumulated over time ($\text{Energy} = \text{Power} \times \text{Hours}$).
  - **Time Step / Sliding Window (`time_steps = 7`):** Number of consecutive historical rows fed into the LSTM to predict the next single row.
  - **Univariate Time Series:** Forecasting using only one variable (past daily electric load), with no weather, holiday, or calendar covariates.
  - **Min-Max Scaling:** Affine normalization mapping training values into $[0, 1]$: $x_{\text{scaled}} = x \cdot \text{scale} + \text{offset}$.
  - **1-Step-Ahead (Teacher-Forced) Evaluation:** Predicting each test day using *actual* prior 7 observed days.
  - **Autoregressive / Recursive Forecasting:** Multi-day future forecasting where each predicted value is shifted into the 7-day window to predict the subsequent day.
  - **BPTT (Backpropagation Through Time):** Gradient computation during training across the unrolled 7-step recurrent graph.

---

## 2. Complete Application Architecture

### 2.1 High-Level Design
The system decouples **offline training** (TensorFlow/Keras in Google Colab or local Python) from **online inference** (lightweight NumPy + Streamlit dashboard):

```mermaid
flowchart TB
    UCI["UCI Dataset ZIP\n(1-min household power, kW)"] --> Prep["prepare_public_dataset.py\nChunked CSV parse, 95% coverage filter,\ndaily mean load_kw"]
    Prep --> CSV["dataset/beban_listrik_asli.csv\n(1,417 rows, 2006-12-17 to 2010-11-25)"]
    CSV --> Colab["colab_train_lstm.py\n80/20 split, MinMaxScaler on train,\nLSTM(50, tanh) + Dense(1), Adam + MSE"]
    Colab --> NPZ["lstm_inference.npz\n(40,635 bytes: weights + scaler + time_steps=7)"]
    CSV --> Loader["src/predictor.py:\nload_load_series()"]
    NPZ --> Forecaster["src/predictor.py:\nLSTMLoadForecaster._load_numpy_model()"]
    Loader --> App["streamlit_app.py\nDashboard & Session State"]
    Forecaster --> App
    App --> Eval["forecaster.evaluate()\n20% Holdout (284 days)\nRMSE=0.236 kW, MAE=0.175 kW"]
    App --> Seq["forecaster.forecast()\nSequential Horizon (1..30 days)"]
    App --> Multi["forecaster.forecast_date_ranges()\nCustom Non-Contiguous Ranges (<=30 days)"]
```

### 2.2 File Responsibilities

| File | Role & Key Symbols |
| :--- | :--- |
| `prepare_public_dataset.py` | Downloads UCI ZIP (`DATASET_URL`), parses 100k chunks, drops `"?"`, enforces `count >= 1368` (`95%` of `1440`), computes `load_kw = sum / count`, writes `dataset/beban_listrik_asli.csv`. |
| `prepare_data.py` | **Legacy** script reading 112 block CSVs (`dataset/daily_dataset/daily_dataset/*.csv`) into `temp_files/weather_energy.csv` (`829` rows starting `2011-11-23`). Not used by default dashboard. |
| `colab_train_lstm.py` | **Primary training script** (used to produce `lstm_inference.npz`). Fits `MinMaxScaler` on first 80%, trains `LSTM(50, activation="tanh") -> Dense(1)` with `optimizer="adam"`, `loss="mse"`, `epochs=25`, `batch_size=32`, `validation_split=0.1`, `EarlyStopping(patience=6)`, exports `.npz`. |
| `train_lstm.py` | **Optional local training script**. Uses `src.predictor.load_load_series` & `create_sequences`, trains `LSTM(50) -> Dense(1)` with `optimizer="adam"`, `loss="mae"`, `epochs=50`, `batch_size=32`, `validation_split=0.1`, `EarlyStopping(patience=8)`, saves `lstm_model.keras` + `scaler.pkl`. (Neither `.keras` nor `.pkl` exists in repo.) |
| `src/predictor.py` | Core engine: `MAX_FORECAST_HORIZON = 30`, `load_load_series()`, `create_sequences()`, `LSTMLoadForecaster` (`load`, `_load_numpy_model`, `_transform`, `_inverse_transform`, `_predict_scaled`, `evaluate`, `forecast`, `forecast_date_ranges`), `_coerce_date()`, `validate_forecast_ranges()`. |
| `streamlit_app.py` | Web dashboard (`load_load_data` with `@st.cache_data`, `load_forecaster` with `@st.cache_resource`, `create_evaluation_chart`, `create_forecast_chart`, `create_multi_range_forecast_chart`, `_check_candidate_range`, `render_multi_range_forecasting`, `main`). |
| `tests/test_lstm_pipeline.py` | 13 unit tests (`LstmPipelineTests`) covering ingestion, MW-to-kW scaling, sequence creation, holdout evaluation, rolling forecast, `.npz` inference without TensorFlow, and multi-range date validation/consistency. All 13 pass. |
| `requirements.txt` / `Dockerfile` | Runtime dependencies (`streamlit`, `pandas`, `numpy`, `plotly`, `scikit-learn`) — **no TensorFlow**. |

### 2.3 Why NumPy Inference Is Used Instead of TensorFlow at Runtime
- `requirements.txt` and `Dockerfile` exclude `tensorflow-cpu` (hundreds of MB), keeping container builds fast and memory footprint small.
- `np.load(..., allow_pickle=False)` avoids `pickle` deserialization hazards and TensorFlow version-skew errors.
- A single-layer `LSTM(50) -> Dense(1)` forward pass is mathematically identical in pure NumPy (`_predict_scaled` in `src/predictor.py` lines 278–299) to Keras inference.

### 2.4 Streamlit Execution Lifecycle & Weight Loading
1. `streamlit_app.py` prioritizes `lstm_inference.npz` over `lstm_model.keras` (lines 390–395). Note `lstm_inference (1).npz` in the root has the exact same SHA-256 hash (`1f428f3b2aa8e3a3d9112b951b55aba18ed2a488b244b041ad749ae5591683da`).
2. `load_load_data()` (`@st.cache_data`) calls `load_load_series()` and validates non-empty, non-negative values.
3. `load_forecaster()` (`@st.cache_resource`) caches the loaded `LSTMLoadForecaster` keyed by file paths and `st_mtime_ns` timestamps.
4. `main()` calls `forecaster.evaluate()` for the 20% holdout chart/metrics, then branches on `forecast_mode` (`"Horizon berurutan"` vs `"Rentang tanggal kustom"`).

---

## 3. Dataset and Preprocessing Pipeline

### 3.1 Original Source & Dataset Statistics
- **Source:** UCI *Individual Household Electric Power Consumption* (`household_power_consumption.txt`, semicolon-separated `;`, 1-minute sampling, missing marker `"?"`).
- **Cleaned File (`dataset/beban_listrik_asli.csv`):**
  - **Rows:** `1,417` daily records
  - **Columns:** `datetime`, `load_kw`, `sample_count`, `coverage_pct`
  - **Date Range:** `2006-12-17` to `2010-11-25` (`1,440` calendar days total)
  - **`load_kw` Stats:** min `0.173818 kW`, max `3.314851 kW`, mean `1.091576 kW`, std `0.416755 kW`
  - **`sample_count` Stats:** min `1,370`, max `1,440` (threshold: `1440 * 0.95 = 1,368`)
  - **`coverage_pct` Stats:** min `95.138889%`, max `100.0%`

### 3.2 Transformations (Input -> Operation -> Output -> Code Location)
1. **Chunked CSV Parsing (`prepare_public_dataset.py` L48–54):** Reads `Date`, `Global_active_power` in 100,000-row chunks with `na_values=["?"]`.
2. **Type Conversion & Missing Drop (`prepare_public_dataset.py` L55–61):** Parses `Date` with `format="%d/%m/%Y"` (`errors="coerce"`), converts `Global_active_power` via `pd.to_numeric(..., errors="coerce")`, drops rows where either is `NaT`/`NaN`.
3. **Daily Aggregation (`prepare_public_dataset.py` L62–77):** Sums `Global_active_power` and counts valid samples per `Date` across chunks; computes `coverage_pct = count / 1440 * 100` and `load_kw = sum / count` (**daily average power in kW**).
4. **Coverage Filter & Validation (`prepare_public_dataset.py` L78–92):** Retains days with `count >= 1368` (`95%`), verifies non-empty, no `NaN`, and `np.isfinite`, writes `dataset/beban_listrik_asli.csv` sorted chronologically (`YYYY-MM-DD`).
5. **Runtime Ingestion (`src/predictor.py: load_load_series` L16–123):** Auto-detects date/load columns; drops invalid rows; converts `_mw` / `pjme_mw` to `kW` (`* 1000.0`); sets `unit="kWh"` (and `"sum"` aggregation) if column contains `"kwh"` or `"avg_energy"`, else `unit="kW"` (and `"mean"` aggregation); normalizes timestamps via `.dt.normalize()`, sorts by `day`, and outputs columns `day` and `avg_energy` with `attrs["unit"]`.
   - **Verified Naming Quirk:** Even when `load_kw` (`unit="kW"`) is loaded, the internal column is named `avg_energy`, and `evaluate()` (lines 338–339) hardcodes `"(kWh)"` headers until `streamlit_app.py` (lines 441–446) renames them to `f" ({data_unit})"`.
6. **Chronological 80/20 Split (`colab_train_lstm.py` L56; `src/predictor.py` L317):** `split_index = int(1417 * 0.8) = 1133`.
   - Train slice `0..1132`: `1,133` days (`2006-12-17` to `2010-02-02`).
   - Test slice `1133..1416`: `284` days (`2010-02-03` to `2010-11-25`).
7. **MinMaxScaler (`colab_train_lstm.py` L60–62; `src/predictor.py` L262–272):** Fitted **only** on `values[:1133]`:
   $$x_{\text{scaled}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}} = x \cdot \text{scale} + \text{offset}$$
   - Exact saved parameters in `lstm_inference.npz`: `scaler_scale = 0.3183666169643402`, `scaler_offset = -0.055337850004434586` (corresponding to `data_min_ = 0.173818`, `data_max_ = 3.314851`).
   - Inverse transform: $x = (x_{\text{scaled}} - \text{offset}) / \text{scale}$.

### 3.3 Units: Power (`kW`) vs. Energy (`kWh`)
- `load_kw` in `dataset/beban_listrik_asli.csv` is **daily average active power (`kW`)**, NOT cumulative daily energy (`kWh`).
- Converting daily average power to daily energy requires multiplying by `24 hours`: $E_{\text{day}}\text{ (kWh)} = P_{\text{avg}}\text{ (kW)} \times 24\text{ h}$.
- Do **not** confuse the internal DataFrame column name `avg_energy` in `src/predictor.py` with the actual physical unit (`kW` in `attrs["unit"]`).

### 3.4 Calendar-Gap Problem (Known Unfixed Limitation)
- Calendar span `2006-12-17` to `2010-11-25` = `1,440` days; observed = `1,417` days; **`23` missing calendar days** across 8 gaps:
  `2007-04-28..30` (3d), `2007-07-15` (1d), `2009-06-13..15` (3d), `2009-08-13` (1d), `2010-01-12..14` (3d), `2010-03-20..21` (2d), `2010-08-17..22` (6d), `2010-09-25..28` (4d).
- `create_sequences()` (`src/predictor.py` L138–141) and `colab_train_lstm.py` (L63–66) generate windows by **row index** (`data[i-7:i] -> data[i]`), not calendar date.
- Result: **`56` of `1,410` sequences** (`35` train, `21` test) span missing calendar days as though they were adjacent days. Calendar-consistent reindexing/masking is **not** implemented.

---

## 4. LSTM Architecture & Mathematical Equations

### 4.1 Model Architecture & Exported Tensor Shapes (`lstm_inference.npz`)
Built with `Sequential([Input(shape=(7, 1)), LSTM(50, activation="tanh"), Dense(1)])`:
- `time_steps = 7` (1 weekly cycle), `units = 50`
- `lstm_kernel` ($W$): shape `(1, 200)` — `200` parameters
- `lstm_recurrent_kernel` ($U$): shape `(50, 200)` — `10,000` parameters
- `lstm_bias` ($b$): shape `(200,)` — `200` parameters
- `dense_kernel` ($W_{\text{dense}}$): shape `(50, 1)` — `50` parameters
- `dense_bias` ($b_{\text{dense}}$): shape `(1,)` — `1` parameter
- **Total Trainable Parameters:** $4 \times 50 \times (1 + 50 + 1) + (50 + 1) = 10,400 + 51 = 10,451$.

### 4.2 Exact Gate Equations & Implementation Verification
In TensorFlow/Keras and `src/predictor.py` (`_predict_scaled`, L278–299), gates are concatenated in **`[i, f, c, o]`** order:

```python
# src/predictor.py lines 286-299
for time_index in range(self.time_steps):
    gates = (
        sequences[:, time_index, :] @ kernel
        + hidden @ recurrent_kernel
        + bias
    )
    input_gate, forget_gate, candidate, output_gate = np.split(gates, 4, axis=1)
    input_gate = 1.0 / (1.0 + np.exp(-np.clip(input_gate, -60, 60)))
    forget_gate = 1.0 / (1.0 + np.exp(-np.clip(forget_gate, -60, 60)))
    output_gate = 1.0 / (1.0 + np.exp(-np.clip(output_gate, -60, 60)))
    cell = forget_gate * cell + input_gate * np.tanh(candidate)
    hidden = output_gate * np.tanh(cell)

return hidden @ weights["dense_kernel"] + weights["dense_bias"].reshape(1, 1)
```

Mathematically, for each step $t \in \{1,\dots,7\}$ (with $h_0 = \mathbf{0}$, $C_0 = \mathbf{0}$):

$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$$

$$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$

$$\tilde{C}_t = \tanh(W_C [h_{t-1}, x_t] + b_C)$$

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

$$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$$

$$h_t = o_t \odot \tanh(C_t)$$

$$\hat{y}_{\text{scaled}} = h_7 W_{\text{dense}} + b_{\text{dense}}$$

- **Gate Roles:** Forget gate $f_t \in (0,1)$ attenuates/keeps prior long-term memory $C_{t-1}$; Input gate $i_t \in (0,1)$ scales new candidate information $\tilde{C}_t \in (-1,1)$; Output gate $o_t \in (0,1)$ filters $\tanh(C_t)$ into short-term hidden state $h_t$.
- **Activations:** Sigmoid $\sigma(z) = 1/(1+e^{-\text{clip}(z,-60,60)})$ for all 3 gates; $\tanh$ for candidate state and $C_t \to h_t$.
- **Loss & Optimizer:**
  - `colab_train_lstm.py` (produced `lstm_inference.npz`): `optimizer="adam"`, `loss="mse"`.
  - `train_lstm.py` (optional local script): `optimizer="adam"`, `loss="mae"`.

### 4.3 Simplified Illustrative Numerical Example (Synthetic 1-Unit Weights)
> **Note:** Uses illustrative scalar weights for `units=1`, **not** the 50-unit trained weights in `lstm_inference.npz`.

Given $x_1 = 0.50$, $h_0 = 0.00$, $C_0 = 0.20$, and scalar weights $(w_i=0.80, u_i=0.10, b_i=0)$, $(w_f=0.40, u_f=0.20, b_f=0.50)$, $(w_c=0.60, u_c=-0.10, b_c=0.10)$, $(w_o=0.70, u_o=0.30, b_o=-0.20)$:
- $f_1 = \sigma(0.40\cdot 0.50 + 0.20\cdot 0 + 0.50) = \sigma(0.70) \approx 0.6682$
- $i_1 = \sigma(0.80\cdot 0.50 + 0.10\cdot 0 + 0) = \sigma(0.40) \approx 0.5987$
- $\tilde{C}_1 = \tanh(0.60\cdot 0.50 - 0.10\cdot 0 + 0.10) = \tanh(0.40) \approx 0.3799$
- $C_1 = 0.6682(0.20) + 0.5987(0.3799) = 0.1336 + 0.2274 = 0.3610$
- $o_1 = \sigma(0.70\cdot 0.50 + 0.30\cdot 0 - 0.20) = \sigma(0.15) \approx 0.5374$
- $h_1 = 0.5374 \cdot \tanh(0.3610) = 0.5374(0.3461) \approx 0.1860$

---

## 5. Model Training & Data Splitting

1. **Sequence Generation:** From `1,417` daily rows, `create_sequences(scaled, 7)` builds `1,410` `(input, target)` pairs (`index` `7..1416`).
   - Example first sample: `x[0]` = scaled `[2006-12-17 .. 2006-12-23]` (`2.354, 1.530, 1.157, 1.546, 1.194, 1.626, 3.315` kW) $\to$ `y[0]` = scaled `2006-12-24` (`1.771` kW).
2. **Dataset Partitions:**
   - **Training (`1,014` sequences):** First 90% of `x_train` (`1,126` total pre-test sequences, targets `2006-12-24` to `2010-02-02`) used for Adam gradient updates (`batch_size=32`, up to `25` epochs in Colab / `50` locally, `shuffle=False`).
   - **Validation (`112` sequences):** Implemented via `validation_split=0.1` in `model.fit()` (`colab_train_lstm.py` L86, `train_lstm.py` L79) for `EarlyStopping(monitor="val_loss", patience=6 or 8, restore_best_weights=True)`.
   - **Testing (`284` sequences):** Final 20% (`target_indices >= 1133`, `2010-02-03` to `2010-11-25`), untouched by training or early stopping.
   - **Inference:** Forecasting beyond `2010-11-25` from the final 7 historical rows.
3. **Data Leakage Assessment:**
   - Test set is **not** leaked into `MinMaxScaler` (`scaler.fit(values[:1133])`).
   - Minor methodological overlap: the `112` validation sequences fall inside `values[:1133]`, sharing scaler min/max computation (though observed min/max occurred in the earlier training slice).

---

## 6. Model Evaluation (`LSTMLoadForecaster.evaluate`)

- **Formulas (`src/predictor.py` L325–334):**
  $$\text{errors} = \text{actual} - \text{predictions}, \quad \text{MAE} = \frac{1}{n}\sum |\text{errors}|, \quad \text{RMSE} = \sqrt{\frac{1}{n}\sum \text{errors}^2}$$
- **Verified Holdout Results (`lstm_inference.npz` on `dataset/beban_listrik_asli.csv`):**
  - **Test Samples:** `284` (`2010-02-03` to `2010-11-25`)
  - **RMSE:** `0.236218 kW` (`0.236 kW` in dashboard)
  - **MAE:** `0.174650 kW` (`0.175 kW` in dashboard)
  - **Test Value Range:** Actual mean `1.0218 kW` (`0.3644`–`2.0160`); Predicted mean `1.0394 kW` (`0.4397`–`1.5794`).
- **Evaluation vs. Future Forecasting:** `evaluate()` is **1-step-ahead** using actual observed 7-day lags. Future forecasting is **recursive multi-step**, where errors compound across days—so holdout RMSE/MAE do **not** guarantee multi-day forecast accuracy.

---

## 7. Forecasting Modes

### 7.1 Sequential Horizon Forecasting (`LSTMLoadForecaster.forecast`)
1. Takes the last `7` historical scaled values (`history = scaled[-7:]`).
2. Loops `horizon` times (`1..30` days): predicts `next_value` from `(1, 7, 1)`, appends to output, updates window `history = np.vstack((history[1:], [[next_value]]))`.
3. Inverse-transforms all `horizon` scaled predictions back to `kW`.
- **Verified 7-Day Forecast Output (seed `2010-11-19..25`):** `2010-11-26`: `1.126781`, `11-27`: `1.141603`, `11-28`: `1.114568`, `11-29`: `1.150418`, `11-30`: `1.133436`, `12-01`: `1.135199`, `12-02`: `1.126894 kW`.

### 7.2 Custom Multi-Range Forecasting (`forecast_date_ranges` & `validate_forecast_ranges`)
- **Validation (`validate_forecast_ranges` L441–486):** Requires $\ge 1$ range; `start <= end`; `start > last_historical_date`; `end - last_historical_date <= 30` (`MAX_FORECAST_HORIZON`); sorts chronologically; rejects duplicates and overlaps (`curr_start <= prev_end`).
- **Execution (`forecast_date_ranges` L366–420):** Computes `total_horizon = (furthest_date - last_historical_date).days`, runs `self.forecast(values, total_horizon)` once, maps offsets `1..total_horizon` to dates, and extracts **only** the dates inside `validated_ranges` into the output DataFrame (`Tanggal`, `Periode`, `Prediksi LSTM ({unit})`).
- **Concrete Two-Range Example (`last_historical_date = 2010-11-25`):**
  - Ranges: `[(2010-11-26, 2010-11-28), (2010-12-03, 2010-12-05)]`.
  - `internal_steps = 10` (`2010-11-26` to `2010-12-05`).
  - Intermediate days (`2010-11-29..2010-12-02`) **must** be predicted internally so the 7-day sliding window stays unbroken through `2010-12-05`, but are **excluded** from the displayed table (`selected_days = 6`):
    - `Periode 1`: `2010-11-26` (`1.126781`), `11-27` (`1.141603`), `11-28` (`1.114568 kW`)
    - `Periode 2`: `2010-12-03` (`1.136736`), `12-04` (`1.138781`), `12-05` (`1.139172 kW`)

---

## 8. Energy Consumption Recap & Report Status (Part 7 Audit)

> **CRITICAL GROUND TRUTH:** Direct inspection of `streamlit_app.py`, `src/predictor.py`, `tests/test_lstm_pipeline.py`, and `requirements.txt` confirms that **NO "Energy Consumption Recap & Report" feature exists in the actual codebase**.
> - **UNVERIFIED / NOT PRESENT IN SOURCE CODE:** Reports tab (`st.tabs`), total/average/max/min predicted recap calculations, historical comparison period/average/min/max, absolute difference, percentage change, report missing-observation handling, PDF export, CSV export (`st.download_button`), and tab-switching state preservation for reports.
> - **What Actually Exists:** A single-page layout with a sidebar `st.radio` switching between `"Horizon berurutan"` and `"Rentang tanggal kustom"`. Only `st.session_state["custom_forecast_ranges"]` and `st.session_state["range_input_error"]` are stored (`streamlit_app.py` L211–214). Do **not** invent report formulas or claim this feature exists during defense.

---

## 9. Verified Technical Limitations

1. **Missing Calendar Days & Row-Based Windows (Verified):** `23` missing calendar days (`1,417` observed of `1,440` days); `create_sequences()` ignores dates, causing `56` windows (`35` train, `21` test) to span multi-day gaps as adjacent days.
2. **1-Step Evaluation vs. Recursive Forecasting Gap (Verified):** `evaluate()` uses true past 7 days (`RMSE = 0.236 kW`), whereas `forecast()` feeds its own predictions recursively up to 30 days (errors accumulate and outputs regress toward ~1.13–1.14 kW).
3. **Univariate Modeling Only (Verified):** `Input(shape=(7, 1))` lacks weather, temperature, day-of-week, and holiday features.
4. **Scaler Range & Domain Shift (Verified / Risk):** `MinMaxScaler` is bound to 2006–2010 training bounds `[0.1738, 3.3149] kW` of one French household; uploaded datasets with higher loads exceed `1.0` scaled input.
5. **Training Script Divergence (Verified):** `colab_train_lstm.py` uses `loss="mse"`, `epochs=25`, `patience=6` (`.npz`); `train_lstm.py` uses `loss="mae"`, `epochs=50`, `patience=8` (`.keras` + `.pkl`).
6. **Hardcoded `"(kWh)"` Labels in `evaluate()` & `avg_energy` Naming (Verified):** `src/predictor.py` L338–339 hardcodes `"(kWh)"` in returned DataFrame columns (patched only in `streamlit_app.py` L441–446).
7. **Validation-Scaler Overlap (Verified Minor Risk):** `MinMaxScaler` fits on `values[:1133]`, overlapping the `112` samples reserved by `validation_split=0.1`.
8. **Absent Reports / Recap Feature (Verified Gap):** No Reports tab, recap comparisons, or PDF/CSV export exist in code.

---

## 10. Examiner Instructions for Google Gemini

You are my strict Machine Learning and Systems Engineering examiner.

Your goal is to make me understand the IoT Energy Efficiency Predictor deeply enough to explain and defend it before my university lecturer.

Use the technical context in this document as your ground truth.

TEACHING METHOD:

1. Ask only ONE multiple-choice question at a time.
2. Provide four options: A, B, C, D.
3. Wait for my answer.
4. Evaluate my answer.
5. Explain why the correct answer is correct.
6. Explain why each incorrect option is incorrect.
7. Identify misconceptions in my reasoning.
8. Give a simple example when necessary.
9. Track my performance by topic.
10. Revisit concepts I repeatedly misunderstand.

DIFFICULTY LEVELS:

Level 1 — Fundamentals:
Definitions, terminology, basic concepts.

Level 2 — Understanding:
Explain how components interact.

Level 3 — Calculations:
Mathematical equations, numerical examples, metrics.

Level 4 — Code comprehension:
Given a code snippet, identify its purpose and behavior.

Level 5 — Debugging:
Identify incorrect calculations, data leakage, and implementation errors.

Level 6 — Technical defense:
Answer challenging questions that a university lecturer might ask.

TOPIC ORDER:

1. Dataset and preprocessing.
2. Time-series fundamentals.
3. LSTM architecture.
4. LSTM gate calculations.
5. Model training.
6. Model evaluation.
7. Recursive forecasting.
8. Multi-range date forecasting.
9. Energy Consumption Recap calculations.
10. Application architecture.
11. Technical limitations.
12. Overall project defense.

IMPORTANT RULES:

- Never reveal the correct answer before I respond.
- Never ask multiple questions simultaneously.
- Do not give me easy questions repeatedly.
- Increase difficulty when I demonstrate understanding.
- Use actual application details instead of generic textbook examples.
- Do not accept vague explanations during technical defense.
- If I guess correctly without understanding, investigate further.
- Require me to explain formulas in my own words.
- Occasionally ask me to calculate values manually.
- Distinguish between understanding the concept and memorizing definitions.

At the end of each topic, provide:
- Score.
- Concepts mastered.
- Concepts misunderstood.
- Recommended revision.
- Readiness assessment.

After all topics, conduct a simulated university project defense.

Start with a diagnostic question about the dataset and preprocessing.
