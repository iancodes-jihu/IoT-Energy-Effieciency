# Project Architecture — IoT Energy Efficiency Predictor

> **Audit Basis:** Directly verified from the actual repository source files (`prepare_public_dataset.py`, `prepare_data.py`, `colab_train_lstm.py`, `train_lstm.py`, `src/predictor.py`, `streamlit_app.py`, `tests/test_lstm_pipeline.py`, `requirements.txt`, `requirements-train.txt`, `Dockerfile`, `docker-compose.yml`, `.streamlit/config.toml`) and serialized artifacts (`dataset/beban_listrik_asli.csv`, `lstm_inference.npz`).

---

## 1. High-Level Application Architecture

The **IoT Energy Efficiency Predictor** is a univariate daily electric load forecasting system built around a two-stage decoupled architecture:

1. **Offline Data Preparation & Model Training (TensorFlow/Keras):**
   - Raw sub-minute/minute-level household power measurements are downloaded and aggregated into clean daily average active power (`kW`) in `dataset/beban_listrik_asli.csv` via `prepare_public_dataset.py`.
   - An LSTM neural network (7-day sliding window, 50 LSTM units, 1 Dense output unit) and a `MinMaxScaler` are trained on the chronological first 80% of the daily series (`1,133` days -> `1,126` sequences, with `10%` of training sequences held out for Keras early stopping).
   - Training weights and scaler affine parameters (`scale_`, `min_`) are exported to a compressed NumPy archive (`lstm_inference.npz`) by `colab_train_lstm.py` (or optionally to `lstm_model.keras` + `scaler.pkl` by `train_lstm.py`).

2. **Online Lightweight Inference & Interactive Dashboard (NumPy + Streamlit):**
   - At runtime, `streamlit_app.py` delegates all data loading, validation, evaluation, and autoregressive forecasting to `src/predictor.py` (`LSTMLoadForecaster` and `load_load_series`).
   - Because `lstm_inference.npz` is present in the project root, `LSTMLoadForecaster._load_numpy_model()` loads the raw weight tensors and executes the LSTM forward pass purely in **NumPy** (`_predict_scaled`), eliminating TensorFlow from the production/runtime dependency tree (`requirements.txt`, `Dockerfile`).

```mermaid
flowchart TB
    subgraph Offline["1. Offline Preparation & Training"]
        UCI["UCI Repository ZIP\n(household_power_consumption.txt\n1-min resolution, kW)"]
        PrepPub["prepare_public_dataset.py\nChunked CSV parse, 95% coverage filter,\ndaily mean aggregation"]
        CleanCSV["dataset/beban_listrik_asli.csv\n(1,417 rows: datetime, load_kw,\nsample_count, coverage_pct)"]
        ColabTrain["colab_train_lstm.py\n(Google Colab + TensorFlow/Keras)\n80/20 split, MinMaxScaler,\nLSTM(50) + Dense(1), MSE loss"]
        LocalTrain["train_lstm.py\n(Optional local TensorFlow)\nLSTM(50) + Dense(1), MAE loss"]
        NPZ["lstm_inference.npz\n(40,635 bytes: LSTM/Dense weights,\nscaler_scale, scaler_offset, time_steps=7)"]
        KerasPkl["lstm_model.keras + scaler.pkl\n(Optional; not present in repo)"]

        UCI --> PrepPub --> CleanCSV
        CleanCSV --> ColabTrain --> NPZ
        CleanCSV -.-> LocalTrain -.-> KerasPkl
    end

    subgraph Runtime["2. Runtime Inference & Dashboard (No TensorFlow Required)"]
        UserUpload["User Uploaded CSV\n(optional via st.file_uploader)"]
        App["streamlit_app.py\nMidnight Emerald UI, sidebar config,\ncached data/model, Plotly charts"]
        Loader["src/predictor.py:\nload_load_series()"]
        Engine["src/predictor.py:\nLSTMLoadForecaster"]
        NumpyLSTM["LSTMLoadForecaster._predict_scaled()\nPure NumPy 7-step LSTM + Dense forward pass"]
        Eval["forecaster.evaluate()\n20% holdout (284 days)\nRMSE & MAE"]
        SeqFC["forecaster.forecast()\nSequential Horizon (1..30 days)"]
        MultiFC["forecaster.forecast_date_ranges()\n+ validate_forecast_ranges()"]

        CleanCSV --> Loader
        UserUpload -.-> Loader
        NPZ --> Engine
        KerasPkl -.-> Engine
        App --> Loader --> App
        App --> Engine
        Engine --> NumpyLSTM
        Engine --> Eval --> App
        Engine --> SeqFC --> App
        Engine --> MultiFC --> App
    end
```

> **Note on Legacy Artifacts in Repository:** The repository also contains `prepare_data.py` (which reads 112 block CSVs from `dataset/daily_dataset/daily_dataset/*.csv` containing `day` and `energy_sum` and outputs `temp_files/weather_energy.csv`, 829 rows starting `2011-11-23`) and a byte-identical duplicate artifact `lstm_inference (1).npz` (same SHA-256 hash `1f428f3b2aa8e3a3d9112b951b55aba18ed2a488b244b041ad749ae5591683da` as `lstm_inference.npz`). Neither `prepare_data.py` nor `temp_files/weather_energy.csv` is used by the default dashboard configuration (`DEFAULT_DATA_PATH = PROJECT_DIR / "dataset" / "beban_listrik_asli.csv"`).

---

## 2. Data-Flow Diagram (Raw Dataset to Dashboard)

```mermaid
flowchart LR
    A["Raw UCI Text File\nhousehold_power_consumption.txt\nDate (dd/mm/yyyy), Global_active_power (kW),\n'?' missing values"] --> B["Chunked Ingestion\n100,000 rows/chunk\nna_values=['?'], coerce errors,\ndropna(Date, Global_active_power)"]
    B --> C["Daily Aggregation\nsum & count per Date\nFilter: count >= 1,368 (95% of 1,440)\nload_kw = sum / count"]
    C --> D["dataset/beban_listrik_asli.csv\n1,417 observed days\n(2006-12-17 to 2010-11-25)"]
    D --> E["load_load_series()\nNormalize columns -> day, avg_energy\ndt.normalize(), groupby('day')\nunit='kW'"]
    E --> F["Train / Test Split\nsplit_index = int(1417 * 0.8) = 1,133\nTrain: rows 0..1132\nTest: rows 1133..1416 (284 rows)"]
    F --> G["MinMaxScaler Fit (Train Only)\nscale = 0.31836662\noffset = -0.05533785\nx_scaled = x * scale + offset"]
    G --> H["Sliding Window (time_steps=7)\ncreate_sequences():\nX shape (N-7, 7, 1), y shape (N-7, 1)"]
    H --> I["Model Training (Colab)\nLSTM(50, tanh) -> Dense(1)\nAdam, MSE loss, val_split=0.1,\nEarlyStopping(patience=6)"]
    I --> J["Exported Weights\nlstm_inference.npz\n(float32 arrays + int64 time_steps)"]
    E --> K["Runtime Evaluation\nforecaster.evaluate()\n284 test windows -> inverse_transform\nRMSE = 0.236 kW, MAE = 0.175 kW"]
    J --> K
    E --> L["Runtime Forecasting\nLast 7 historical days scaled\nAutoregressive loop (1..30 steps)\ninverse_transform -> kW"]
    J --> L
    K --> M["Streamlit Dashboard\nKPI metrics, Plotly evaluation chart,\nPlotly forecast chart, DataFrame table"]
    L --> M
```

---

## 3. File Responsibility Table

| File Path | Category | Primary Responsibility | Key Functions / Classes / Constants |
| :--- | :--- | :--- | :--- |
| `prepare_public_dataset.py` | Data Preparation (Active) | Downloads UCI Household Electric Power Consumption ZIP, parses 100k-row chunks, drops missing values, aggregates minute-level `Global_active_power` to daily mean `load_kw`, enforces `>= 95%` daily coverage (`1,368/1,440` samples), writes `dataset/beban_listrik_asli.csv`. | `DATASET_URL`, `OUTPUT_PATH`, `SAMPLES_PER_DAY = 1440`, `MINIMUM_DAILY_COVERAGE = 0.95`, `main()` |
| `prepare_data.py` | Data Preparation (Legacy) | Reads 112 local block CSVs (`dataset/daily_dataset/daily_dataset/*.csv`) with `day` and `energy_sum`, computes daily mean across blocks as `avg_energy`, writes `temp_files/weather_energy.csv` (829 rows). | `main()` |
| `colab_train_lstm.py` | Model Training (Primary / Colab) | Reads daily CSV, aggregates per normalized date, performs 80/20 split, fits `MinMaxScaler` on first 80%, builds 7-step sequences, trains `LSTM(50, activation="tanh") -> Dense(1)` with `optimizer="adam"`, `loss="mse"`, `epochs=25`, `validation_split=0.1`, `EarlyStopping(patience=6)`, exports weights and scaler params to `lstm_inference.npz`. | `parse_args()`, `main()` |
| `train_lstm.py` | Model Training (Optional Local) | Uses `src.predictor.load_load_series` and `create_sequences`, fits `MinMaxScaler` on first 80%, trains `LSTM(50) -> Dense(1)` with `optimizer="adam"`, `loss="mae"`, `epochs=50`, `validation_split=0.1`, `EarlyStopping(patience=8)`, saves `lstm_model.keras` and `scaler.pkl`. | `parse_args()`, `main()` |
| `src/predictor.py` | Core Prediction Engine | Shared ingestion, sequence generation, model loading (`.npz` NumPy or `.keras` + `.pkl`), pure-NumPy LSTM forward pass, holdout evaluation (`RMSE`, `MAE`), autoregressive horizon forecasting, and multi-range date validation/extraction. | `MAX_FORECAST_HORIZON = 30`, `load_load_series()`, `create_sequences()`, `LSTMLoadForecaster`, `_coerce_date()`, `validate_forecast_ranges()` |
| `src/__init__.py` | Package Marker | Marks `src/` as a Python package. | Package docstring only |
| `streamlit_app.py` | Presentation / Web UI | Renders the Streamlit dashboard: sidebar configuration (file path, CSV upload, mode toggle, horizon slider, model metadata), cached data/model loading, evaluation KPIs & Plotly chart, sequential or custom multi-range forecast UI, and LSTM conceptual expander. | `load_load_data()`, `load_forecaster()`, `create_evaluation_chart()`, `create_forecast_chart()`, `create_multi_range_forecast_chart()`, `_check_candidate_range()`, `render_multi_range_forecasting()`, `main()` |
| `tests/test_lstm_pipeline.py` | Automated Tests | 13 `unittest` test cases verifying CSV ingestion/unit conversion, sequence construction, evaluation metrics, autoregressive rolling windows, `.npz` loading/inference without TensorFlow, and multi-range date validation/forecasting consistency. | `IdentityScaler`, `LastValueModel`, `LstmPipelineTests` (13 test methods) |
| `dataset/beban_listrik_asli.csv` | Cleaned Dataset | 1,417 daily records (`2006-12-17` to `2010-11-25`) with `datetime`, `load_kw`, `sample_count`, `coverage_pct`. | Static CSV artifact |
| `lstm_inference.npz` | Inference Artifact | Compressed NumPy archive (40,635 bytes) storing trained LSTM + Dense weights, `scaler_scale`, `scaler_offset`, and `time_steps=7`. (`lstm_inference (1).npz` is an identical copy.) | Static `.npz` archive |
| `requirements.txt` / `requirements-train.txt` | Dependency Specs | Runtime deps (`streamlit`, `pandas`, `numpy`, `plotly`, `scikit-learn`) vs training deps (`requirements.txt` + `tensorflow-cpu>=2.13.0`). | Package requirements |
| `Dockerfile` / `docker-compose.yml` | Deployment Config | Containerizes `streamlit_app.py` on Python `3.11-slim`, port `8501`, mounting `./temp_files:/app/temp_files`. | Container build/run spec |
| `.streamlit/config.toml` | UI Theme Config | Configures the dark "Midnight Emerald" theme (`#10B981` primary, `#0B1120` background, `#1E293B` secondary, `#F8FAFC` text). | Streamlit theme settings |

---

## 4. Relationship Between Training and Inference

Training and inference are intentionally separated in time, environment, and runtime dependencies, while sharing identical data conventions:

| Aspect | Training (`colab_train_lstm.py`) | Runtime Inference (`src/predictor.py` + `streamlit_app.py`) |
| :--- | :--- | :--- |
| **Execution Environment** | Google Colab (or local Python with `tensorflow-cpu`) | Local Python `venv` or Docker container without TensorFlow |
| **Artifact Produced / Consumed** | Exports `lstm_inference.npz` via `np.savez_compressed` | Loads `lstm_inference.npz` (preferred over `.keras` in `streamlit_app.py` lines 390–395) |
| **Scaling** | `MinMaxScaler()` fitted on `values[:int(len(values)*0.8)]` | Uses stored affine constants `scaler_scale` and `scaler_offset` directly (`x * scale + offset`, inverse `(y - offset) / scale`) |
| **Forward Pass** | TensorFlow/Keras `LSTM(50, activation="tanh")` + `Dense(1)` | Hand-written NumPy loop over `time_steps = 7` using `lstm_kernel`, `lstm_recurrent_kernel`, `lstm_bias`, `dense_kernel`, `dense_bias` |
| **Sequence Semantics** | `x` = 7 prior days, `y` = 8th day (teacher-forced 1-step training) | `evaluate()`: teacher-forced 1-step on last 20%; `forecast()`: autoregressive multi-step feeding predicted values back into the 7-day window |

---

## 5. Weight & Scaler Export and Loading Mechanics

### Export (`colab_train_lstm.py` lines 98–113)
After training `Sequential([Input(shape=(7, 1)), LSTM(50, activation="tanh"), Dense(1)])`:
1. `lstm_layer.get_weights()` returns three NumPy arrays in TensorFlow/Keras's standard `[i, f, c, o]` concatenated gate layout:
   - `lstm_kernel`: shape `(1, 200)` (`float32`), mapping 1 input feature to `4 * 50 = 200` gate pre-activations.
   - `lstm_recurrent_kernel`: shape `(50, 200)` (`float32`), mapping 50 previous hidden units to `200` gate pre-activations.
   - `lstm_bias`: shape `(200,)` (`float32`), bias vector for the 4 gates.
2. `dense_layer.get_weights()` returns:
   - `dense_kernel`: shape `(50, 1)` (`float32`)
   - `dense_bias`: shape `(1,)` (`float32`)
3. `sklearn.preprocessing.MinMaxScaler` exposes its fitted affine transformation attributes:
   - `scaler_scale` = `scaler.scale_` (`[0.31836662]`)
   - `scaler_offset` = `scaler.min_` (`[-0.05533785]`)
4. `time_steps` is saved as scalar `np.int64(7)`.
5. All 8 arrays are packed into `lstm_inference.npz` using `np.savez_compressed`.

### Loading (`src/predictor.py` lines 211–260)
When `LSTMLoadForecaster.load()` sees `.npz` suffix:
1. Opens `lstm_inference.npz` with `np.load(..., allow_pickle=False)` (preventing arbitrary pickle code execution).
2. Verifies all 8 expected keys exist.
3. Casts weight arrays to `np.float64` and extracts `self.time_steps = int(np.asarray(archive["time_steps"]).item())` (`7`).
4. Infers `units = recurrent_kernel.shape[0]` (`50`) and strictly validates all tensor shapes (`kernel == (1, 4*units)`, `recurrent_kernel == (units, 4*units)`, `bias == (4*units,)`, `dense_kernel == (units, 1)`, scalar `dense_bias`, `scaler_scale`, `scaler_offset`), finiteness (`np.isfinite`), and non-zero `scaler_scale`.

---

## 6. Why NumPy Inference Is Used Instead of TensorFlow at Runtime

1. **Dependency & Footprint Reduction:** `requirements.txt` only needs `streamlit`, `pandas`, `numpy`, `plotly`, and `scikit-learn` (5 lightweight packages). `tensorflow-cpu` (`requirements-train.txt`) is hundreds of megabytes and unnecessary when the model architecture is a fixed single-layer `LSTM(50) -> Dense(1)` already trained offline.
2. **Container & Deployment Simplicity:** `Dockerfile` builds on `python:3.11-slim` with `requirements.txt` only, resulting in fast builds, low memory overhead, and fewer Python/CUDA/AVX compatibility issues across student laptops and cloud hosts.
3. **Security & Portability:** `np.load(..., allow_pickle=False)` avoids `pickle.load` deserialization risks associated with `scaler.pkl` and avoids Keras version-compatibility issues across TensorFlow releases.
4. **Exact Mathematical Equivalence:** A single-layer Keras LSTM + Dense forward pass consists solely of affine matrix multiplications, vector splitting into `[i, f, c, o]`, element-wise sigmoid/tanh activations, and element-wise gating products—all expressible in 15 lines of NumPy (`src/predictor.py` lines 278–299).

---

## 7. Application Execution Lifecycle (Streamlit + Prediction Engine)

Every user interaction in Streamlit triggers a top-to-bottom rerun of `main()` in `streamlit_app.py` (lines 334–500):

1. **Page Setup & Styling (module top-level, lines 25–54):** Calls `st.set_page_config(...)` and injects custom CSS for `.main-header` and `.sub-header`.
2. **Sidebar Configuration (lines 345–371):** Renders text input for `DEFAULT_DATA_PATH` (`dataset/beban_listrik_asli.csv`), optional `st.file_uploader` for custom CSVs, radio selector (`"Horizon berurutan"` vs `"Rentang tanggal kustom"`), and horizon slider (`1..30`, default `7`) when in sequential mode.
3. **Cached Data Ingestion (lines 373–388):** Calls `load_load_data(data_source)` decorated with `@st.cache_data(show_spinner=False)`, which calls `load_load_series(source)`, rejects empty or negative data, and returns a DataFrame with `day`, `avg_energy`, `attrs["unit"]`, and `attrs["source_column"]`.
4. **Model Discovery & Cached Resource Loading (lines 390–422):**
   - Checks `NUMPY_MODEL_PATH.is_file()` (`lstm_inference.npz`) first; falls back to `KERAS_MODEL_PATH` (`lstm_model.keras` + `scaler.pkl`) only if `.npz` is absent.
   - Calls `load_forecaster(...)` decorated with `@st.cache_resource`, passing `st_mtime_ns` file modification timestamps so Streamlit automatically reloads the resource if the model file on disk is updated.
5. **Sidebar Model Metadata & Holdout Evaluation (lines 424–449):**
   - Displays `forecaster.time_steps` (`7`) and `forecaster.lstm_units` (`50`) in the sidebar.
   - Calls `forecaster.evaluate(data["day"], data["avg_energy"])` on the last 20% (`284` rows), renames the returned `"(kWh)"` column labels to `f" ({data_unit})"`, displays `RMSE`, `MAE`, and `Data evaluasi`, and plots `create_evaluation_chart()`.
6. **Forecasting Mode Branch (lines 451–476):**
   - **Sequential Mode (`Horizon berurutan`):** Calls `forecaster.forecast(data["avg_energy"], horizon)`, builds consecutive calendar dates starting `data["day"].iloc[-1] + timedelta(days=1)`, and renders `create_forecast_chart()` + `st.dataframe()`.
   - **Custom Multi-Range Mode (`Rentang tanggal kustom`):** Calls `render_multi_range_forecasting()`, which manages `st.session_state["custom_forecast_ranges"]` and `st.session_state["range_input_error"]`, validates candidate ranges via `_check_candidate_range()` -> `validate_forecast_ranges()`, invokes `forecaster.forecast_date_ranges()`, displays 3 summary metrics (`Rentang terpilih`, `Jumlah hari terpilih`, `Horizon maksimum`), and renders `create_multi_range_forecast_chart()` + `st.dataframe()`.
7. **Footer & Conceptual Expander (lines 478–500):** Renders `"Cara Kerja Memori LSTM"` expander and project attribution caption.
