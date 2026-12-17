# Technical Audit Report — IoT Energy Efficiency Predictor

> **Audit Scope & Verification Policy:** Every claim, formula, parameter, date range, and metric in this report was verified directly by reading the Python source files (`prepare_public_dataset.py`, `prepare_data.py`, `colab_train_lstm.py`, `train_lstm.py`, `src/predictor.py`, `streamlit_app.py`, `tests/test_lstm_pipeline.py`) and executing inspection queries against `dataset/beban_listrik_asli.csv` and `lstm_inference.npz`. Any requested feature or calculation not present in the actual source code is explicitly marked **UNVERIFIED / NOT PRESENT IN SOURCE CODE**.

---

## 1. Executive Audit Findings

1. **Core Implemented System:** The repository implements a univariate daily electric load forecasting pipeline (`LSTM(50) -> Dense(1)`, `time_steps = 7`) trained via `colab_train_lstm.py` and executed at runtime in pure NumPy via `src/predictor.py` (`LSTMLoadForecaster`) and `streamlit_app.py`. All 13 unit tests in `tests/test_lstm_pipeline.py` pass (`Ran 13 tests in 0.716s - OK`).
2. **Verified Model Performance (`lstm_inference.npz` on `dataset/beban_listrik_asli.csv`):**
   - **Test Samples:** `284` days (`2010-02-03` to `2010-11-25`, chronological 20% holdout)
   - **RMSE:** `0.236218 kW` (displayed as `0.236 kW`)
   - **MAE:** `0.174650 kW` (displayed as `0.175 kW`)
3. **Verified Calendar-Gap Issue:** The dataset spans `1,440` calendar days (`2006-12-17` to `2010-11-25`), of which `1,417` days meet the 95% coverage threshold and **`23` calendar days are missing**. Because `create_sequences()` indexes by row rather than calendar date, `56` seven-step windows (`35` in train, `21` in test) span across calendar gaps.
4. **CRITICAL DISCREPANCY — "Energy Consumption Recap & Report" Feature (Part 7):** Inspection of `streamlit_app.py` (504 lines) and `src/predictor.py` (486 lines) confirms that **there is no Reports tab (`st.tabs`), no Energy Consumption Recap & Report feature, no historical comparison statistics, no PDF export, and no CSV export in the actual codebase**. Every Part 7 item is marked **UNVERIFIED / NOT PRESENT IN SOURCE CODE** in Section 6 below.

---

## 2. Dataset and Preprocessing Pipeline Audit

### 2.1 Dataset Source & Original Structure
- **Primary Active Source (`prepare_public_dataset.py`):** UCI Machine Learning Repository — *Individual Household Electric Power Consumption* (`https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip`, archive member `household_power_consumption.txt`).
  - Semicolon-delimited (`sep=";"`), 1-minute sampling interval (`24 * 60 = 1,440` expected samples per day).
  - Missing values encoded as `"?"`.
  - Columns read: `Date` (`dd/mm/yyyy` string) and `Global_active_power` (household global minute-averaged active power in **kilowatts, kW**).
- **Secondary Legacy Source (`prepare_data.py`):** Reads 112 block CSVs (`dataset/daily_dataset/daily_dataset/*.csv`) with columns `day` and `energy_sum`, computing a daily mean across blocks into `temp_files/weather_energy.csv` (`829` rows starting `2011-11-23`). This legacy script and output are not used by the default dashboard (`DEFAULT_DATA_PATH = dataset/beban_listrik_asli.csv`).

### 2.2 Column Meanings
- **Raw UCI Input:**
  - `Date`: Calendar date string (`%d/%m/%Y`).
  - `Global_active_power`: Minute-level active power consumption in `kW`.
- **Cleaned CSV (`dataset/beban_listrik_asli.csv`):**
  - `datetime`: Normalized ISO date (`YYYY-MM-DD`), `2006-12-17` to `2010-11-25`.
  - `load_kw`: Daily arithmetic mean of valid 1-minute active power readings in **kW** (`sum / sample_count`). Observed range: `0.173818` to `3.314851 kW` (mean `1.091576 kW`, std `0.416755 kW`).
  - `sample_count`: Number of valid non-missing minute readings on that date (observed range: `1,370` to `1,440`).
  - `coverage_pct`: `(sample_count / 1440) * 100` (observed range: `95.138889%` to `100.000000%`).
- **Internal Normalized Schema (`src/predictor.py: load_load_series`):**
  - `day`: Normalized `datetime64[ns]` midnight timestamps.
  - `avg_energy`: Internal column name used for **both** power (`kW`) and energy (`kWh`) series; unit metadata is stored separately in `result.attrs["unit"]`.

### 2.3 Step-by-Step Preprocessing Transformations

| # | Step | Original Input | Mathematical / Logical Operation | Resulting Output | Source Location |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Streamed Chunk Parsing | ZIP archive `household_power_consumption.txt` | `pd.read_csv(..., sep=";", usecols=["Date", "Global_active_power"], na_values=["?"], chunksize=100_000)` | 100k-row DataFrames with `"?"` mapped to `NaN` | `prepare_public_dataset.py` L48–54 |
| 2 | Type Conversion | String `Date` (`dd/mm/yyyy`) & string/float `Global_active_power` | `pd.to_datetime(..., format="%d/%m/%Y", errors="coerce")`; `pd.to_numeric(..., errors="coerce")` | Typed `datetime64` & `float64`; malformed values become `NaT`/`NaN` | `prepare_public_dataset.py` L55–60 |
| 3 | Missing Value Drop | Chunk rows possibly containing `NaT` or `NaN` | `chunk.dropna(subset=["Date", "Global_active_power"])` | Complete pairs `(Date, Global_active_power)` | `prepare_public_dataset.py` L61 |
| 4 | Chunk & Global Daily Aggregation | Valid minute readings per date across chunks | Per chunk: `groupby("Date")["Global_active_power"].agg(["sum", "count"])`; global: `pd.concat(...).groupby(level=0).sum().sort_index()` | Sorted daily totals `sum` (kW-minutes) and `count` | `prepare_public_dataset.py` L62–75 |
| 5 | Coverage & Daily Mean Calculation | `sum`, `count`, `SAMPLES_PER_DAY = 1440` | `coverage_pct = count / 1440 * 100`; `load_kw = sum / count` | Daily average power (`kW`) and coverage percentage | `prepare_public_dataset.py` L76–77 |
| 6 | Daily Coverage Threshold Filter | All observed days (`MINIMUM_DAILY_COVERAGE = 0.95`) | Keep rows where `count >= 1440 * 0.95` (`count >= 1368`) | `1,417` valid days (`sample_count` min `1,370`, `coverage_pct` min `95.14%`) | `prepare_public_dataset.py` L20–21, L78, L85–90 |
| 7 | CSV Serialization | Filtered daily DataFrame | `to_csv(..., index=False, date_format="%Y-%m-%d", float_format="%.6f")` | `dataset/beban_listrik_asli.csv` (1,417 rows) | `prepare_public_dataset.py` L92 |
| 8 | Runtime CSV Ingestion & Unit Normalization | Any CSV (default `beban_listrik_asli.csv` or user upload) | Detect date/load columns; drop `NaT`/`NaN`; verify `np.isfinite`; if column ends with `_mw` or `pjme_mw`, multiply by `1000.0` (`kW`); if `"kwh"` or `"avg_energy"` -> `unit="kWh"` & aggregate `"sum"`, else `unit="kW"` & aggregate `"mean"`; `dt.normalize()`, `sort_values("day")` | Sorted daily DataFrame (`day`, `avg_energy`) with `attrs["unit"] = "kW"` for `load_kw` | `src/predictor.py` L16–123 (`load_load_series`) |
| 9 | Chronological 80/20 Split | `N = 1,417` daily values | `split_index = int(1417 * 0.8) = 1133`; Train slice `values[:1133]`, Test slice `values[1133:]` | Train: `1,133` days (`2006-12-17` to `2010-02-02`); Test: `284` days (`2010-02-03` to `2010-11-25`) | `colab_train_lstm.py` L56; `train_lstm.py` L49; `src/predictor.py` L317 |
| 10 | `MinMaxScaler` Normalization | `values[:1133]` (`min=0.173818`, `max=3.314851`) | Fit `MinMaxScaler((0, 1))` on `values[:1133]` only: `x_scaled = x * scale + offset` where `scale = 1 / (max - min) = 0.31836662`, `offset = -min * scale = -0.05533785` | Scaled array `[0, 1]` on train (`test` scaled using train bounds) | `colab_train_lstm.py` L60–62; `train_lstm.py` L53–55; `src/predictor.py` L262–266 |

### 2.4 Power (kW) vs. Energy (kWh) Clarification
- **Power (`kW`):** Instantaneous rate of electrical energy transfer. In `dataset/beban_listrik_asli.csv`, `load_kw` is the **daily average active power** in `kW` (average of 1,370–1,440 one-minute `Global_active_power` readings).
- **Energy (`kWh`):** Power integrated over time ($\text{Energy} = \text{Power} \times \text{Time}$). A constant daily average power of $1.0\text{ kW}$ over 24 hours corresponds to $1.0\text{ kW} \times 24\text{ h} = 24\text{ kWh}$ of daily energy.
- **Verified Naming Quirk in Code:**
  - `src/predictor.py` (`load_load_series`, lines 97, 109–120) always names the output value column `"avg_energy"` even when `attrs["unit"] == "kW"` (as with `load_kw`). If a user uploads a column literally named `avg_energy` or containing `kwh`, `load_load_series` treats it as `kWh` and sums intraday values; for `load_kw`, it treats it as `kW` and averages intraday values.
  - `src/predictor.py` (`evaluate`, lines 338–339) hardcodes column names `"Beban Aktual (kWh)"` and `"Prediksi LSTM (kWh)"` even when evaluating `kW` data. `streamlit_app.py` (lines 441–446) patches this for display by renaming `" (kWh)"` to `f" ({data_unit})"` (`" (kW)"`).

### 2.5 Calendar-Gap Problem (Known Limitation — Not Fixed)
- **Exact Gap Count:** Between `2006-12-17` and `2010-11-25`, there are `1,440` calendar days, `1,417` observed rows in `dataset/beban_listrik_asli.csv`, and **`23` missing calendar days** across 8 gap intervals (rejected by the 95% coverage filter or missing in raw UCI data):
  1. `2007-04-28` to `2007-04-30` (3 days)
  2. `2007-07-15` (1 day)
  3. `2009-06-13` to `2009-06-15` (3 days)
  4. `2009-08-13` (1 day)
  5. `2010-01-12` to `2010-01-14` (3 days)
  6. `2010-03-20` to `2010-03-21` (2 days)
  7. `2010-08-17` to `2010-08-22` (6 days)
  8. `2010-09-25` to `2010-09-28` (4 days)
- **Impact on 7-Step LSTM Windows:** Both `create_sequences()` (`src/predictor.py` lines 138–141) and `colab_train_lstm.py` (lines 63–66) construct windows purely by **positional row index** (`data[index - 7 : index] -> data[index]`) without checking date continuity (`diff == 1 day`).
  - Consequently, **`56` out of `1,410` sequences** (`35` in train, `21` in test) contain non-consecutive calendar days—e.g., rows from `2010-08-10..2010-08-16` predicting `2010-08-23` (7 days later across a 6-day gap) while the model treats them as adjacent days $t-7\dots t-1 \to t$.
- **Row-Based vs. Calendar-Consistent Generation:** Calendar-consistent generation would either reindex onto a complete daily `DatetimeIndex` (and impute or mask gaps) or discard any 8-day `(window + target)` tuple containing missing dates. The current implementation does **neither**; it uses row-based indexing throughout training and evaluation.

---

## 3. LSTM Mathematical Explanation

### 3.1 Architecture & Tensor Shapes
In `colab_train_lstm.py` (lines 73–79) and `train_lstm.py` (lines 63–69):
- **Input:** Tensor of shape `(batch_size, 7, 1)` representing 7 consecutive scaled daily load values $[x_{t-7}, x_{t-6}, \dots, x_{t-1}]$.
- **LSTM Layer:** `LSTM(units=50, activation="tanh")` (Keras default `recurrent_activation="sigmoid"`).
  - Why `time_steps = 7`: Captures a full 7-day weekly household cycle (weekday vs. weekend consumption).
  - Why `units = 50`: Balances expressive capacity with compact parameter count (`10,400` LSTM parameters + `51` Dense parameters = `10,451` total trainable parameters) relative to `1,014` effective training sequences, keeping `.npz` weights under 41 KB.
- **Dense Output Layer:** `Dense(1)` (linear activation) mapping the final hidden state $h_7 \in \mathbb{R}^{50}$ to a single scalar scaled prediction $\hat{y}_{\text{scaled}} \in \mathbb{R}$.

### 3.2 Exact Equations Verified Against Implementation
In Keras and in `src/predictor.py` (`_predict_scaled`, lines 286–299), the input kernel $W \in \mathbb{R}^{1 \times 200}$ (`lstm_kernel`), recurrent kernel $U \in \mathbb{R}^{50 \times 200}$ (`lstm_recurrent_kernel`), and bias $b \in \mathbb{R}^{200}$ (`lstm_bias`) pack the four gates in **`[i, f, c, o]`** order:

$$\text{gates}_t = x_t W + h_{t-1} U + b \quad \in \mathbb{R}^{\text{batch} \times 200}$$

Splitting $\text{gates}_t$ into 4 equal slices of size $50$ along `axis=1` yields $[z_i, z_f, z_c, z_o]$, which is mathematically equivalent to writing separate block weights $W_g [h_{t-1}, x_t] + b_g$ for each gate:

$$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i) = \sigma(z_i) \quad \text{(Input gate)}$$

$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f) = \sigma(z_f) \quad \text{(Forget gate)}$$

$$\tilde{C}_t = \tanh(W_C [h_{t-1}, x_t] + b_C) = \tanh(z_c) \quad \text{(Candidate cell state)}$$

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \quad \text{(Updated cell state)}$$

$$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o) = \sigma(z_o) \quad \text{(Output gate)}$$

$$h_t = o_t \odot \tanh(C_t) \quad \text{(Updated hidden state)}$$

- **Variable Meanings:**
  - $x_t \in \mathbb{R}^1$: Scaled load at window step $t \in \{1,\dots,7\}$.
  - $h_{t-1}, h_t \in \mathbb{R}^{50}$: Short-term hidden state vector (initialized to $\mathbf{0}$ at $t=0$).
  - $C_{t-1}, C_t \in \mathbb{R}^{50}$: Long-term cell state vector (initialized to $\mathbf{0}$ at $t=0$).
  - $\sigma(z) = \frac{1}{1 + e^{-\text{clip}(z, -60, 60)}} \in (0, 1)$: Element-wise sigmoid activation (clipped to $[-60, 60]$ in `src/predictor.py` lines 293–295 to avoid float overflow).
  - $\tanh(z) \in (-1, 1)$: Hyperbolic tangent activation.
  - $\odot$: Element-wise (Hadamard) multiplication.
- **Dense Output Equation (`src/predictor.py` line 299):**

$$\hat{y}_{\text{scaled}} = h_7 W_{\text{dense}} + b_{\text{dense}}, \quad W_{\text{dense}} \in \mathbb{R}^{50 \times 1},\; b_{\text{dense}} \in \mathbb{R}^1$$

- **Loss Function & Optimizer (Verified Script Difference):**
  - `colab_train_lstm.py` (line 80, which produced `lstm_inference.npz`): `optimizer="adam"`, `loss="mse"` ($\frac{1}{n}\sum (y_i - \hat{y}_i)^2$).
  - `train_lstm.py` (line 70, optional local training): `optimizer="adam"`, `loss="mae"` ($\frac{1}{n}\sum |y_i - \hat{y}_i|$).
- **Backpropagation Through Time (BPTT):** During TensorFlow/Keras training, gradients of the loss with respect to $W, U, b, W_{\text{dense}}, b_{\text{dense}}$ are propagated backward through the unrolled 7-step computational graph; the additive cell-state update $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ mitigates vanishing gradients across time steps. Inference in `src/predictor.py` executes the forward pass only.

### 3.3 Illustrative Single-Unit Numerical Example
> **Disclaimer:** The scalar weights below are **illustrative synthetic values** for a 1-unit LSTM (`units=1`) to demonstrate the arithmetic manually; they are **not** the 50-unit trained weights stored in `lstm_inference.npz`.

Suppose at step $t=1$, $x_1 = 0.50$, initial states $h_0 = 0.00$, $C_0 = 0.20$, and illustrative scalar parameters are:
- Input gate: $w_i = 0.80, u_i = 0.10, b_i = 0.00$
- Forget gate: $w_f = 0.40, u_f = 0.20, b_f = 0.50$
- Candidate: $w_c = 0.60, u_c = -0.10, b_c = 0.10$
- Output gate: $w_o = 0.70, u_o = 0.30, b_o = -0.20$

Calculations:
1. $z_f = 0.40(0.50) + 0.20(0.00) + 0.50 = 0.70 \implies f_1 = \sigma(0.70) \approx 0.6682$ (retains ~66.8% of $C_0$).
2. $z_i = 0.80(0.50) + 0.10(0.00) + 0.00 = 0.40 \implies i_1 = \sigma(0.40) \approx 0.5987$ (admits ~59.9% of candidate).
3. $z_c = 0.60(0.50) - 0.10(0.00) + 0.10 = 0.40 \implies \tilde{C}_1 = \tanh(0.40) \approx 0.3799$.
4. $C_1 = (0.6682)(0.20) + (0.5987)(0.3799) = 0.1336 + 0.2274 = 0.3610$.
5. $z_o = 0.70(0.50) + 0.30(0.00) - 0.20 = 0.15 \implies o_1 = \sigma(0.15) \approx 0.5374$.
6. $h_1 = (0.5374)\tanh(0.3610) = (0.5374)(0.3461) \approx 0.1860$.

---

## 4. Training Process Audit

1. **Sequence Construction & Split (`colab_train_lstm.py` lines 56–71; `train_lstm.py` lines 49–61):**
   - Total daily rows: `1,417`.
   - `split_index = int(1417 * 0.8) = 1133`.
   - `MinMaxScaler` fitted on `values[:1133]` (`min=0.173818`, `max=3.314851`), then transforms all `1,417` rows.
   - `x_all, y_all` created for `index in range(7, 1417)` -> `1,410` sequences: `x_all.shape = (1410, 7, 1)`, `y_all.shape = (1410, 1)`.
   - `train_mask = target_indices < 1133` -> `x_train` has `1,126` samples (targets index `7..1132`, dates `2006-12-24` to `2010-02-02`).
   - `test_mask = target_indices >= 1133` -> `x_test` has `284` samples (targets index `1133..1416`, dates `2010-02-03` to `2010-11-25`).
2. **Concrete 7-Day Sequence Example (First Sample from `beban_listrik_asli.csv`):**
   - Input `x[0]` = scaled values of `2006-12-17` (`2.354486`), `12-18` (`1.530435`), `12-19` (`1.157079`), `12-20` (`1.545658`), `12-21` (`1.193758`), `12-22` (`1.625929`), `12-23` (`3.314851`).
   - Target `y[0]` = scaled value of `2006-12-24` (`1.770842`).
3. **Training, Validation, Testing, and Inference Roles (Verified):**
   - **Training (`1,014` samples):** Keras `validation_split=0.1` with `shuffle=False` uses the first `90%` of `x_train` (`1,014` samples) for gradient updates via Adam (`batch_size=32`, up to `25` epochs in Colab / `50` epochs locally).
   - **Validation (`112` samples):** **Yes, validation DOES exist** in both `colab_train_lstm.py` (line 86) and `train_lstm.py` (line 79) via `validation_split=0.1` (the last `112` training samples), monitored by `EarlyStopping(monitor="val_loss", patience=6 or 8, restore_best_weights=True)`.
   - **Testing (`284` samples):** Chronological final `20%` (`2010-02-03` to `2010-11-25`), never used in training or early stopping.
   - **Inference:** Rolling future prediction using the last 7 observed days as seed.
4. **Data Leakage Audit:**
   - **Prevented:** Test data (`values[1133:]`) is excluded from `scaler.fit(values[:1133])`, preventing test-set min/max leakage.
   - **Minor Leakage Risk:** `scaler.fit(values[:1133])` includes the `112` validation samples (`values[1021:1133]`) inside the scaler's min/max calculation. In practice here, the global max (`3.314851` on `2006-12-23`) and min (`0.173818` on `2008-08-12`) occurred in the training portion anyway, so numerical impact is zero for this dataset, though conceptually fitting should precede only the 90% train fold.

---

## 5. Model Evaluation Audit

1. **Implementation (`src/predictor.py: LSTMLoadForecaster.evaluate`, lines 308–342):**
   - Splits `numeric_values` at `split_index = int(len(numeric_values) * 0.8) = 1133`.
   - Scales all values using stored `scaler_scale` & `scaler_offset`, builds 7-step sequences (`create_sequences`), selects `target_indices >= 1133` (`284` samples), runs `_predict_scaled`, applies inverse scaling $\hat{y} = (\hat{y}_{\text{scaled}} - \text{offset}) / \text{scale}$, and computes:
     $$\text{errors}_i = y_i - \hat{y}_i$$
     $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
2. **Actual Verified Evaluation Output (`lstm_inference.npz` + `dataset/beban_listrik_asli.csv`):**
   - **Test Samples:** `284`
   - **Test Date Range:** `2010-02-03` to `2010-11-25`
   - **Actual Test Stats:** mean `1.021833 kW`, min `0.364407 kW`, max `2.015982 kW`
   - **Predicted Test Stats:** mean `1.039440 kW`, min `0.439722 kW`, max `1.579395 kW`
   - **RMSE:** `0.236218 kW` (`0.236 kW` in UI)
   - **MAE:** `0.174650 kW` (`0.175 kW` in UI)
3. **Critical Distinction — Holdout Evaluation vs. Future Forecasting:**
   - `evaluate()` performs **1-step-ahead (teacher-forced) evaluation**: to predict day $t$, it feeds the **true observed values** of days $t-7\dots t-1$.
   - `forecast()` performs **multi-step recursive forecasting**: to predict day $t+k$ ($k > 1$), it feeds **its own prior predictions**.
   - Therefore, holdout `RMSE = 0.236 kW` and `MAE = 0.175 kW` measure 1-day-ahead error on `2010` historical data only; they **do not** measure multi-day recursive error compounding and **do not** guarantee accuracy under regime shifts, holidays, weather anomalies, or later years.

---

## 6. Forecasting Modes Audit

### A. Sequential Horizon Forecasting (`LSTMLoadForecaster.forecast`, `src/predictor.py` L344–364)
1. **Initial Window:** Scales historical `values` and slices the last `7` scaled points: `history = self._transform(numeric_values)[-7:]`.
2. **Recursive Loop:** For `horizon` steps (`1..30` in UI): reshapes `history` to `(1, 7, 1)`, predicts `next_value` (scaled), appends to `forecast_scaled`, and shifts the window via `history = np.vstack((history[1:], [[next_value]]))`.
3. **Inverse Scaling:** Converts `forecast_scaled` back to `kW` via `_inverse_transform`.

```text
function FORECAST(values, horizon):
    scaled <- TRANSFORM(values)
    window <- scaled[-7:]                    // shape (7, 1)
    preds_scaled <- []
    for step from 1 to horizon:
        x_in <- RESHAPE(window, (1, 7, 1))
        y_hat <- PREDICT_SCALED(x_in)        // NumPy LSTM(50) + Dense(1)
        APPEND(preds_scaled, y_hat)
        window <- CONCAT(window[1:], [[y_hat]])
    return INVERSE_TRANSFORM(preds_scaled)
```

- **Verified 7-Day Sample Forecast (after `2010-11-25`):** `2010-11-26`: `1.126781 kW`, `11-27`: `1.141603 kW`, `11-28`: `1.114568 kW`, `11-29`: `1.150418 kW`, `11-30`: `1.133436 kW`, `12-01`: `1.135199 kW`, `12-02`: `1.126894 kW`.

### B. Custom Multi-Range Forecasting (`forecast_date_ranges` & `validate_forecast_ranges`, `src/predictor.py` L366–486)
1. **Validation Rules (`validate_forecast_ranges`):**
   - Non-empty range list; each item is a 2-tuple `(start_date, end_date)`.
   - `start_date <= end_date`.
   - `start_date > last_historical_date` (strictly in the future).
   - `(end_date - last_historical_date).days <= MAX_FORECAST_HORIZON` (`30` days).
   - Ranges sorted chronologically; overlapping or duplicate ranges (`curr_start <= prev_end`) raise `ValueError`.
2. **Internal Horizon & Extraction:**
   - Computes `furthest_date = max(end for _, end in validated_ranges)` and `total_horizon = (furthest_date - last_historical_date).days`.
   - Calls `self.forecast(values, total_horizon)` once to generate consecutive daily predictions for offsets `1..total_horizon`, indexed in `prediction_by_date`.
   - Iterates only over the dates inside `validated_ranges` to build the output DataFrame (`Tanggal`, `Periode`, `Prediksi LSTM ({unit})`).
   - **Why intermediate steps are required:** The LSTM expects contiguous daily inputs in its 7-day sliding window; skipping intermediate dates would break autoregressive state propagation.
   - **Why intermediate dates are excluded from results:** The user only requested specific periods, so intermediate days serve solely as autoregressive stepping stones and are omitted from the displayed chart/table.
3. **Verified Concrete Two-Range Example (Last Historical Date = `2010-11-25`):**
   - Selected ranges: `[(2010-11-26, 2010-11-28), (2010-12-03, 2010-12-05)]`.
   - `furthest_date = 2010-12-05` -> `internal_steps = 10` (`2010-11-26` to `2010-12-05`).
   - Intermediate unselected days (`2010-11-29` `1.150418`, `11-30` `1.133436`, `12-01` `1.135199`, `12-02` `1.126894`) are computed internally so `2010-12-03..2010-12-05` have valid sliding windows, then omitted from the output DataFrame.
   - Selected output (`selected_days = 6`):
     - `Periode 1 (26 Nov 2010 - 28 Nov 2010)`: `1.126781`, `1.141603`, `1.114568 kW`
     - `Periode 2 (03 Dec 2010 - 05 Dec 2010)`: `1.136736`, `1.138781`, `1.139172 kW`

---

## 7. Energy Consumption Recap & Report Audit (Part 7 Verification)

**Finding:** Direct inspection of `streamlit_app.py`, `src/predictor.py`, `tests/test_lstm_pipeline.py`, and `requirements.txt` confirms that **none of the Part 7 "Energy Consumption Recap & Report" features exist in the actual repository**.

| Part 7 Requested Item | Audit Status | Actual Observation in Codebase |
| :--- | :--- | :--- |
| 1. Total predicted consumption | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No summation of predicted load/energy exists in `streamlit_app.py` or `src/predictor.py`. |
| 2. Average predicted load | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No average predicted load calculation exists. |
| 3. Maximum predicted load | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No maximum predicted load calculation exists. |
| 4. Minimum predicted load | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No minimum predicted load calculation exists. |
| 5. Historical comparison period | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No historical comparison date-window matching exists. |
| 6. Historical average | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No historical recap average exists. |
| 7. Historical maximum and minimum | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No historical recap min/max exists. |
| 8. Absolute difference | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No delta between forecast and historical recap exists. |
| 9. Percentage change | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No percentage change formula exists. |
| 10. Missing historical observations handling (report) | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No report-level missing observation handling exists. |
| 11. PDF export | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No PDF library (e.g. `fpdf`, `reportlab`) in `requirements.txt` and no `st.download_button`. |
| 12. CSV export | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | No CSV download button (`st.download_button`) in `streamlit_app.py`. |
| Preserving forecast state across Streamlit tabs | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | `streamlit_app.py` has **no `st.tabs`**. It uses a sidebar `st.radio` (`"Horizon berurutan"` / `"Rentang tanggal kustom"`), and `st.session_state` only stores `custom_forecast_ranges` and `range_input_error` (`streamlit_app.py` L211–214). |
| Report excluding intermediate unselected forecast dates | **UNVERIFIED / NOT PRESENT IN SOURCE CODE** | There is no report; only `forecast_date_ranges()` excludes intermediate dates from the multi-range chart and `st.dataframe` (`src/predictor.py` L398–412). |

> **Presentation Action Item for Student:** Before presenting to your lecturer, either (a) implement the Reports tab if it is required by your project rubric, or (b) ensure your slides/explanation only claim the implemented features (Evaluation, Sequential Horizon Forecasting, and Custom Multi-Range Forecasting).

---

## 8. Technical Limitations and Critical Evaluation

| # | Limitation / Issue | Verified Problem vs. Potential Risk | Source Location | Why It Matters & Consequences | Possible Future Improvements |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **23 Missing Calendar Days & Row-Based Sliding Windows** | **Verified Problem** | `dataset/beban_listrik_asli.csv`; `src/predictor.py` L138–141 (`create_sequences`); `colab_train_lstm.py` L63–66 | `56` sequences (`35` train, `21` test) cross missing-day gaps as if rows were consecutive days, distorting weekly lag semantics. | Reindex onto a continuous daily `DatetimeIndex`, impute short gaps or filter out gap-spanning windows before `create_sequences`. |
| 2 | **1-Step Holdout Evaluation vs. Recursive Multi-Step Forecast** | **Verified Problem** | `src/predictor.py` L308–342 (`evaluate`) vs. L344–364 (`forecast`) | `evaluate()` feeds true historical lags, yielding `RMSE=0.236 kW`, whereas `forecast()` feeds its own predictions recursively up to 30 days, where errors compound and predictions flatten toward ~1.13–1.14 kW. | Add rolling multi-step walk-forward backtesting (e.g., 7-day and 30-day horizon RMSE/MAE) on the test split. |
| 3 | **Univariate Input Only (No Exogenous Features)** | **Verified Problem** | `colab_train_lstm.py` L75 (`Input(shape=(7, 1))`); `src/predictor.py` L131–132 | Model sees only past load—no temperature, weather, day-of-week, or public holiday indicators—limiting its ability to anticipate sudden weather-driven HVAC spikes or holidays. | Extend to multivariate LSTM (`Input(shape=(7, F))`) with calendar (day-of-week, weekend, holiday) and weather features. |
| 4 | **MinMaxScaler Fixed Range & Distribution Shift** | **Verified Problem / Risk** | `colab_train_lstm.py` L60–62; `src/predictor.py` L262–272 | `MinMaxScaler` clips/extrapolates linearly outside the 2006–2010 training range `[0.1738, 3.3149] kW`. Uploading data from high-load industrial/modern buildings (`> 3.31 kW`) pushes scaled inputs $> 1.0$, degrading tanh/sigmoid saturation behavior. | Retrain/rescale when switching buildings or use `StandardScaler` / per-building normalization with drift monitoring. |
| 5 | **Single-Household Historical Coverage (2006–2010)** | **Verified Problem** | `prepare_public_dataset.py` L14–17; `dataset/beban_listrik_asli.csv` | Trained on one French household from 2006–2010; patterns may not generalize to modern IoT smart homes (EV chargers, solar, heat pumps) or tropical climates (Indonesia). | Fine-tune or retrain on local multi-building IoT meter datasets. |
| 6 | **Training Script Inconsistency (`colab_train_lstm.py` vs. `train_lstm.py`)** | **Verified Problem** | `colab_train_lstm.py` L80 (`loss="mse"`, `epochs=25`, `patience=6`) vs. `train_lstm.py` L70 (`loss="mae"`, `epochs=50`, `patience=8`) | Running local training produces a different optimization objective (`MAE`) and artifact format (`.keras` + `.pkl`) than the Colab pipeline (`MSE` + `.npz`). | Unify training hyperparameters and allow `train_lstm.py` to export `.npz` as well. |
| 7 | **Unit Label Hardcoding in `evaluate()` & Internal Column Name `avg_energy`** | **Verified Problem** | `src/predictor.py` L97, L109–114, L338–339; `streamlit_app.py` L441–446 | `evaluate()` hardcodes `"(kWh)"` in column titles even when data is in `kW` (patched only in `streamlit_app.py`), and `avg_energy` is misleadingly named for `kW` power series. | Pass `unit` into `evaluate()` and rename internal column to `load_value`. |
| 8 | **Validation-Set Scaler Overlap** | **Verified Minor Risk** | `colab_train_lstm.py` L60–61, L86; `train_lstm.py` L53–54, L79 | `MinMaxScaler` is fitted on all `1,133` pre-test points, including the `112` points later sliced off by `validation_split=0.1`. (Zero numeric effect here since train min/max occur earlier, but impure methodology.) | Split `train_fit` and `val` explicitly before fitting the scaler. |
| 9 | **Absent Reports / Recap Feature** | **Verified Gap** | `streamlit_app.py` (entire file) | Prompt mentions an Energy Consumption Recap & Report tab with PDF/CSV export, which does not exist in the code. | Implement a dedicated Reports tab only if required before defense; do not claim unimplemented features. |
