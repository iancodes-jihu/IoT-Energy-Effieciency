"""Utilitas pemuatan, evaluasi, dan peramalan model LSTM beban listrik."""

import pickle
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

MAX_FORECAST_HORIZON = 30


def load_load_series(source: str | Path | bytes) -> pd.DataFrame:
    """Membaca CSV waktu dan beban, menormalkannya ke kolom day dan avg_energy."""
    csv_source = BytesIO(source) if isinstance(source, bytes) else source
    data = pd.read_csv(csv_source)
    if data.empty:
        raise ValueError("CSV tidak berisi baris data.")

    normalized_columns = {
        re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_"): column
        for column in data.columns
    }
    date_column = None
    time_column = None
    if "date" in normalized_columns and "time" in normalized_columns:
        date_column = normalized_columns["date"]
        time_column = normalized_columns["time"]
        date_values = data[normalized_columns["date"]].astype(str)
        time_values = data[normalized_columns["time"]].astype(str)
        dates = pd.to_datetime(
            date_values + " " + time_values, errors="coerce", dayfirst=True
        )
    else:
        date_column = next(
            (
                normalized_columns[name]
                for name in (
                    "datetime",
                    "date_time",
                    "timestamp",
                    "tanggal_waktu",
                    "date",
                    "day",
                    "tanggal",
                    "waktu",
                )
                if name in normalized_columns
            ),
            None,
        )
        if date_column is None:
            raise ValueError(
                "CSV harus memiliki kolom datetime, date, day, atau timestamp."
            )
        dates = pd.to_datetime(data[date_column], errors="coerce")

    load_names = (
        "load_kw",
        "load_mw",
        "beban_kw",
        "beban_mw",
        "global_active_power",
        "pjme_mw",
        "load",
        "beban",
        "avg_energy",
        "demand",
        "power",
    )
    load_column = next(
        (normalized_columns[name] for name in load_names if name in normalized_columns),
        None,
    )
    if load_column is None:
        numeric_candidates = [
            column
            for column in data.columns
            if column not in {date_column, time_column}
            and pd.api.types.is_numeric_dtype(data[column])
        ]
        if len(numeric_candidates) == 1:
            load_column = numeric_candidates[0]
        else:
            raise ValueError(
                "CSV harus memiliki kolom beban seperti load_kw, load_mw, atau global_active_power."
            )

    loads = pd.to_numeric(data[load_column], errors="coerce")
    valid_rows = dates.notna() & loads.notna()
    result = pd.DataFrame(
        {
            "day": dates[valid_rows].to_numpy(),
            "avg_energy": loads[valid_rows].to_numpy(dtype=np.float64),
        }
    )
    if result.empty:
        raise ValueError("Tidak ditemukan baris dengan waktu dan beban yang valid.")
    if not np.isfinite(result["avg_energy"].to_numpy()).all():
        raise ValueError("Kolom beban harus berisi angka yang terbatas.")

    load_name = re.sub(r"[^a-z0-9]+", "_", str(load_column).strip().lower()).strip("_")
    if load_name.endswith("_mw") or load_name == "pjme_mw":
        result["avg_energy"] *= 1000.0
        unit = "kW"
    elif "kwh" in load_name or load_name == "avg_energy":
        unit = "kWh"
    else:
        unit = "kW"
    result["day"] = result["day"].dt.normalize()
    daily_aggregation = "sum" if unit == "kWh" else "mean"
    result = (
        result.groupby("day", as_index=False)["avg_energy"]
        .agg(daily_aggregation)
        .sort_values("day")
        .reset_index(drop=True)
    )
    result.attrs["unit"] = unit
    result.attrs["source_column"] = str(load_column)
    return result


def create_sequences(values: np.ndarray, time_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Membentuk pasangan jendela historis dan target satu langkah berikutnya."""
    data = np.asarray(values, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2 or data.shape[1] != 1:
        raise ValueError("Data LSTM harus berupa deret satu fitur.")
    if time_steps < 1:
        raise ValueError("Jumlah time steps harus lebih besar dari nol.")
    if len(data) <= time_steps:
        raise ValueError("Jumlah data harus melebihi jumlah time steps.")

    x = np.stack(
        [data[index - time_steps:index] for index in range(time_steps, len(data))]
    )
    y = data[time_steps:]
    return x, y


class LSTMLoadForecaster:
    """Memuat model Keras dan scaler untuk meramalkan deret beban univariat."""

    def __init__(
        self,
        model_path: str | Path = "lstm_model.keras",
        scaler_path: str | Path = "scaler.pkl",
    ) -> None:
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.model = None
        self.scaler = None
        self.time_steps = None
        self.lstm_units = 0
        self._numpy_weights = None

    def load(self) -> None:
        """Memuat model LSTM NumPy ringan atau model Keras dan scaler."""
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model LSTM tidak ditemukan: {self.model_path}")

        if self.model_path.suffix.lower() == ".npz":
            self._load_numpy_model()
            return

        if not self.scaler_path.is_file():
            raise FileNotFoundError(f"Scaler tidak ditemukan: {self.scaler_path}")
        try:
            from tensorflow.keras.models import load_model
        except ImportError as error:
            raise ImportError(
                "Model .keras memerlukan TensorFlow. Untuk inferensi tanpa TensorFlow, "
                "ekspor model Colab sebagai lstm_inference.npz."
            ) from error

        self.model = load_model(self.model_path)
        try:
            with self.scaler_path.open("rb") as scaler_file:
                self.scaler = pickle.load(scaler_file)
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError) as error:
            raise ValueError(f"Scaler tidak dapat dimuat: {error}") from error

        if not callable(getattr(self.scaler, "transform", None)) or not callable(
            getattr(self.scaler, "inverse_transform", None)
        ):
            raise ValueError("scaler.pkl harus berisi scaler dengan transform dan inverse_transform.")
        if getattr(self.scaler, "n_features_in_", 1) != 1:
            raise ValueError("Scaler harus dilatih untuk satu fitur beban listrik.")

        input_shape = self.model.input_shape
        if isinstance(input_shape, list):
            raise ValueError("Model harus memiliki satu masukan deret waktu.")
        if len(input_shape) != 3 or input_shape[2] != 1:
            raise ValueError("Model harus menerima bentuk masukan (batch, time_steps, 1).")
        if input_shape[1] is None:
            raise ValueError("Model harus memiliki jumlah time steps yang tetap.")
        output_shape = self.model.output_shape
        if isinstance(output_shape, list) or len(output_shape) != 2 or output_shape[-1] != 1:
            raise ValueError("Model harus menghasilkan satu prediksi beban pada setiap langkah.")
        self.time_steps = int(input_shape[1])
        self.lstm_units = sum(
            int(layer.units)
            for layer in self.model.layers
            if layer.__class__.__name__ == "LSTM"
        )

    def _load_numpy_model(self) -> None:
        expected_keys = {
            "lstm_kernel",
            "lstm_recurrent_kernel",
            "lstm_bias",
            "dense_kernel",
            "dense_bias",
            "scaler_scale",
            "scaler_offset",
            "time_steps",
        }
        try:
            with np.load(self.model_path, allow_pickle=False) as archive:
                missing_keys = expected_keys.difference(archive.files)
                if missing_keys:
                    raise ValueError(
                        f"Artefak inferensi tidak memiliki parameter: {sorted(missing_keys)}"
                    )
                weights = {
                    key: np.asarray(archive[key], dtype=np.float64)
                    for key in expected_keys
                    if key != "time_steps"
                }
                self.time_steps = int(np.asarray(archive["time_steps"]).item())
        except (OSError, EOFError) as error:
            raise ValueError(f"Artefak inferensi tidak dapat dibaca: {error}") from error

        kernel = weights["lstm_kernel"]
        recurrent_kernel = weights["lstm_recurrent_kernel"]
        bias = weights["lstm_bias"].reshape(-1)
        units = recurrent_kernel.shape[0] if recurrent_kernel.ndim == 2 else 0
        if (
            self.time_steps < 1
            or units < 1
            or kernel.shape != (1, 4 * units)
            or recurrent_kernel.shape != (units, 4 * units)
            or bias.shape != (4 * units,)
            or weights["dense_kernel"].shape != (units, 1)
            or weights["dense_bias"].size != 1
            or weights["scaler_scale"].size != 1
            or weights["scaler_offset"].size != 1
        ):
            raise ValueError("Dimensi bobot model LSTM NumPy tidak sesuai.")
        if any(not np.isfinite(value).all() for value in weights.values()):
            raise ValueError("Bobot dan parameter scaler harus bernilai finite.")
        if float(weights["scaler_scale"].reshape(-1)[0]) == 0:
            raise ValueError("Skala scaler tidak boleh nol.")

        self._numpy_weights = weights
        self.lstm_units = units

    def _transform(self, values: np.ndarray) -> np.ndarray:
        if self._numpy_weights is not None:
            weights = self._numpy_weights
            return values * weights["scaler_scale"] + weights["scaler_offset"] #ini untuk normalisasi input
        return self.scaler.transform(values)

    def _inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self._numpy_weights is not None:
            weights = self._numpy_weights
            return (values - weights["scaler_offset"]) / weights["scaler_scale"]#implemntasi kode untuk mengembali skala ke kW
        return self.scaler.inverse_transform(values)

    def _predict_scaled(self, sequences: np.ndarray) -> np.ndarray:
        if self._numpy_weights is None:
            return np.asarray(self.model.predict(sequences, verbose=0)) # hidden = np.zeros(...) dan cell = np.zeros_like(hidden) (vektor nol berukuran units = 50).

        weights = self._numpy_weights
        batch_size = sequences.shape[0]
        hidden = np.zeros((batch_size, self.lstm_units), dtype=np.float64)
        cell = np.zeros_like(hidden)
        kernel = weights["lstm_kernel"]
        recurrent_kernel = weights["lstm_recurrent_kernel"]
        bias = weights["lstm_bias"].reshape(-1)

        for time_index in range(self.time_steps):
            gates = (
                sequences[:, time_index, :] @ kernel
                + hidden @ recurrent_kernel
                + bias
            )
            input_gate, forget_gate, candidate, output_gate = np.split(gates, 4, axis=1) #mengikuti bobot garis keras
            input_gate = 1.0 / (1.0 + np.exp(-np.clip(input_gate, -60, 60))) # kenapa di kasih -60 pada fungsi sigmoid ini, menceha numerical overflow padafungsi np.exp
            forget_gate = 1.0 / (1.0 + np.exp(-np.clip(forget_gate, -60, 60)))
            output_gate = 1.0 / (1.0 + np.exp(-np.clip(output_gate, -60, 60)))
            cell = forget_gate * cell + input_gate * np.tanh(candidate)
            hidden = output_gate * np.tanh(cell)

        return hidden @ weights["dense_kernel"] + weights["dense_bias"].reshape(1, 1) # cara nya untuk menghasilkan output akhir yscaled steleha loop 7 hari selesai

    def _require_loaded(self) -> None:
        if (
            (self._numpy_weights is None and (self.model is None or self.scaler is None))
            or self.time_steps is None
        ):
            raise RuntimeError("Model LSTM belum dimuat.")

    def evaluate(
        self, dates: pd.Series, values: pd.Series, train_ratio: float = 0.8
    ) -> tuple[dict[str, float], pd.DataFrame]:
        """Mengevaluasi prediksi satu langkah pada 20% data paling akhir."""
        self._require_loaded()
        if not 0 < train_ratio < 1:
            raise ValueError("Proporsi data latih harus berada antara 0 dan 1.")

        numeric_values = np.asarray(values, dtype=np.float32).reshape(-1, 1)
        split_index = int(len(numeric_values) * train_ratio)
        if split_index <= self.time_steps or split_index >= len(numeric_values):
            raise ValueError("Data tidak cukup untuk pembagian latih dan evaluasi LSTM.")

        scaled_values = self._transform(numeric_values)
        sequences, _ = create_sequences(scaled_values, self.time_steps)
        target_indices = np.arange(self.time_steps, len(numeric_values))
        test_mask = target_indices >= split_index
        predictions_scaled = self._predict_scaled(sequences[test_mask])
        predictions = self._inverse_transform(
            np.asarray(predictions_scaled).reshape(-1, 1)
        ).reshape(-1)
        actual = numeric_values[target_indices[test_mask]].reshape(-1)
        errors = actual - predictions
        metrics = {
            "rmse": float(np.sqrt(np.mean(np.square(errors)))),
            "mae": float(np.mean(np.abs(errors))),
        }
        result = pd.DataFrame(
            {
                "Tanggal": pd.to_datetime(dates).iloc[target_indices[test_mask]].to_numpy(),
                "Beban Aktual (kWh)": actual,
                "Prediksi LSTM (kWh)": predictions,
            }
        )
        return metrics, result

    def forecast(self, values: pd.Series, horizon: int) -> np.ndarray:
        """Meramalkan beban beberapa langkah secara autoregresif."""
        self._require_loaded()
        if horizon < 1:
            raise ValueError("Horizon peramalan harus lebih besar dari nol.")

        numeric_values = np.asarray(values, dtype=np.float32).reshape(-1, 1)
        if len(numeric_values) < self.time_steps:
            raise ValueError("Data historis lebih pendek daripada sliding window model.")

        history = self._transform(numeric_values)[-self.time_steps:]
        forecast_scaled = []
        for _ in range(horizon):
            model_input = history.reshape(1, self.time_steps, 1)
            next_value = float(np.asarray(self._predict_scaled(model_input)).reshape(-1)[0])
            forecast_scaled.append(next_value)
            history = np.vstack((history[1:], [[next_value]]))

        return self._inverse_transform(
            np.asarray(forecast_scaled, dtype=np.float32).reshape(-1, 1)
        ).reshape(-1)

    def forecast_date_ranges(
        self,
        dates: pd.Series,
        values: pd.Series,
        ranges: Sequence[tuple[date | datetime | pd.Timestamp | str, date | datetime | pd.Timestamp | str]],
        max_horizon: int = MAX_FORECAST_HORIZON,
        unit: str = "kW",
    ) -> tuple[dict[str, object], pd.DataFrame]:
        """Meramalkan rentang tanggal mendatang secara rekursif lalu mengekstrak tanggal terpilih."""
        self._require_loaded()
        if len(dates) == 0 or len(dates) != len(values):
            raise ValueError("Deret tanggal dan nilai beban harus memiliki panjang yang sama dan tidak kosong.")

        parsed_dates = pd.to_datetime(dates, errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError("Deret tanggal historis mengandung nilai tidak valid.")
        last_historical_date = parsed_dates.iloc[-1].date()

        validated_ranges = validate_forecast_ranges(
            ranges,
            last_historical_date=last_historical_date,
            max_horizon=max_horizon,
        )
        furthest_date = max(end for _, end in validated_ranges)
        total_horizon = (furthest_date - last_historical_date).days

        all_predictions = self.forecast(values, total_horizon)
        prediction_by_date = {
            last_historical_date + timedelta(days=offset): float(all_predictions[offset - 1])
            for offset in range(1, total_horizon + 1)
        }

        rows: list[dict[str, object]] = []
        for period_index, (start_date, end_date) in enumerate(validated_ranges, start=1):
            period_label = f"Periode {period_index} ({start_date:%d %b %Y} - {end_date:%d %b %Y})"
            current_date = start_date
            while current_date <= end_date:
                rows.append(
                    {
                        "Tanggal": pd.Timestamp(current_date),
                        "Periode": period_label,
                        f"Prediksi LSTM ({unit})": prediction_by_date[current_date],
                    }
                )
                current_date += timedelta(days=1)

        result = pd.DataFrame(rows)
        summary: dict[str, object] = {
            "last_historical_date": last_historical_date,
            "furthest_date": furthest_date,
            "internal_steps": total_horizon,
            "selected_days": len(result),
            "ranges": validated_ranges,
        }
        return summary, result


def _coerce_date(value: date | datetime | pd.Timestamp | str) -> date:
    """Mengonversi objek tanggal/string menjadi datetime.date."""
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Tanggal tidak boleh kosong.")
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Format tanggal tidak valid: {value}")
        return parsed.date()
    raise ValueError(f"Tipe tanggal tidak didukung: {type(value).__name__}")


def validate_forecast_ranges(
    ranges: Sequence[tuple[date | datetime | pd.Timestamp | str, date | datetime | pd.Timestamp | str]],
    last_historical_date: date | datetime | pd.Timestamp | str,
    max_horizon: int = MAX_FORECAST_HORIZON,
) -> list[tuple[date, date]]:
    """Memvalidasi daftar rentang tanggal peramalan dan mengembalikannya terurut kronologis."""
    if max_horizon < 1:
        raise ValueError("Batas horizon peramalan harus lebih besar dari nol.")
    if not ranges:
        raise ValueError("Pilih minimal satu rentang tanggal peramalan.")

    last_date = _coerce_date(last_historical_date)
    normalized: list[tuple[date, date]] = []
    for index, item in enumerate(ranges, start=1):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Rentang ke-{index} harus berisi pasangan tanggal mulai dan selesai.")
        start_date = _coerce_date(item[0])
        end_date = _coerce_date(item[1])

        if start_date > end_date:
            raise ValueError(
                f"Rentang ke-{index}: tanggal mulai ({start_date}) harus lebih awal atau sama dengan tanggal selesai ({end_date})."
            )
        if start_date <= last_date:
            raise ValueError(
                f"Rentang ke-{index}: tanggal peramalan ({start_date} s/d {end_date}) harus setelah tanggal historis terakhir ({last_date})."
            )
        horizon_days = (end_date - last_date).days
        if horizon_days > max_horizon:
            raise ValueError(
                f"Rentang ke-{index}: tanggal selesai ({end_date}) berjarak {horizon_days} hari, melebihi batas maksimum {max_horizon} hari dari {last_date}."
            )
        normalized.append((start_date, end_date))

    sorted_ranges = sorted(normalized, key=lambda pair: (pair[0], pair[1]))
    for prev_range, curr_range in zip(sorted_ranges, sorted_ranges[1:]):
        if curr_range[0] <= prev_range[1]:
            if curr_range == prev_range:
                raise ValueError(
                    f"Rentang tanggal duplikat terdeteksi: {curr_range[0]} s/d {curr_range[1]}."
                )
            raise ValueError(
                f"Rentang tanggal bertumpang tindih: {prev_range[0]} s/d {prev_range[1]} dengan {curr_range[0]} s/d {curr_range[1]}."
            )

    return sorted_ranges
