import unittest
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.predictor import (
    LSTMLoadForecaster,
    create_sequences,
    load_load_series,
    validate_forecast_ranges,
)


class IdentityScaler:
    def transform(self, values):
        return np.asarray(values, dtype=np.float32)

    def inverse_transform(self, values):
        return np.asarray(values, dtype=np.float32)


class LastValueModel:
    def predict(self, values, verbose=0):
        return values[:, -1, :]


class LstmPipelineTests(unittest.TestCase):
    def test_load_series_aggregates_intraday_kw_and_discards_missing_rows(self):
        source = BytesIO(
            b"datetime,load_kw\n"
            b"2025-01-01 00:00:00,1\n"
            b"2025-01-01 12:00:00,3\n"
            b"2025-01-02 00:00:00,4\n"
            b"2025-01-02 12:00:00,\n"
        )

        result = load_load_series(source.getvalue())

        self.assertEqual(result.attrs["unit"], "kW")
        self.assertEqual(result["avg_energy"].tolist(), [2.0, 4.0])

    def test_load_series_converts_mw_to_kw(self):
        result = load_load_series(b"date,PJME_MW\n2025-01-01,10\n")

        self.assertEqual(result.attrs["unit"], "kW")
        self.assertEqual(result["avg_energy"].tolist(), [10000.0])

    def test_create_sequences_uses_previous_steps_as_input(self):
        x, y = create_sequences(np.array([1, 2, 3, 4]), time_steps=2)

        np.testing.assert_array_equal(x[:, :, 0], [[1, 2], [2, 3]])
        np.testing.assert_array_equal(y[:, 0], [3, 4])

    def test_create_sequences_rejects_insufficient_data(self):
        with self.assertRaises(ValueError):
            create_sequences(np.array([1, 2]), time_steps=2)

    def test_evaluate_returns_holdout_rmse_and_mae(self):
        forecaster = LSTMLoadForecaster()
        forecaster.model = LastValueModel()
        forecaster.scaler = IdentityScaler()
        forecaster.time_steps = 3
        values = pd.Series(np.arange(1, 21, dtype=np.float32))
        dates = pd.Series(pd.date_range("2025-01-01", periods=len(values)))

        metrics, evaluation = forecaster.evaluate(dates, values)

        self.assertEqual(len(evaluation), 4)
        self.assertAlmostEqual(metrics["rmse"], 1.0)
        self.assertAlmostEqual(metrics["mae"], 1.0)

    def test_forecast_rolls_previous_prediction_into_next_window(self):
        forecaster = LSTMLoadForecaster()
        forecaster.model = LastValueModel()
        forecaster.scaler = IdentityScaler()
        forecaster.time_steps = 3

        predictions = forecaster.forecast(pd.Series([1, 2, 3, 4]), horizon=3)

        np.testing.assert_array_equal(predictions, [4, 4, 4])

    def test_numpy_artifact_loads_and_forecasts_without_tensorflow(self):
        with TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "lstm_inference.npz"
            np.savez(
                model_path,
                lstm_kernel=np.zeros((1, 4)),
                lstm_recurrent_kernel=np.zeros((1, 4)),
                lstm_bias=np.zeros(4),
                dense_kernel=np.zeros((1, 1)),
                dense_bias=np.array([0.4]),
                scaler_scale=np.array([0.1]),
                scaler_offset=np.array([0.2]),
                time_steps=np.array(3),
            )
            forecaster = LSTMLoadForecaster(model_path)

            forecaster.load()
            predictions = forecaster.forecast(pd.Series([1, 2, 3]), horizon=2)

        self.assertEqual(forecaster.time_steps, 3)
        self.assertEqual(forecaster.lstm_units, 1)
        np.testing.assert_allclose(predictions, [2.0, 2.0])

    def _build_non_trivial_forecaster(self, temp_dir: str) -> LSTMLoadForecaster:
        model_path = Path(temp_dir) / "lstm_inference.npz"
        np.savez(
            model_path,
            lstm_kernel=np.array([[0.4, -0.2, 0.7, 0.3]]),
            lstm_recurrent_kernel=np.array([[0.2, 0.1, -0.3, 0.4]]),
            lstm_bias=np.array([0.1, 0.0, -0.1, 0.2]),
            dense_kernel=np.array([[0.8]]),
            dense_bias=np.array([0.15]),
            scaler_scale=np.array([0.1]),
            scaler_offset=np.array([0.0]),
            time_steps=np.array(7),
        )
        forecaster = LSTMLoadForecaster(model_path)
        forecaster.load()
        return forecaster

    def _make_march_series(self) -> tuple[pd.Series, pd.Series]:
        dates = pd.Series(pd.date_range("2026-03-01", "2026-03-12", freq="D"))
        values = pd.Series(np.linspace(1.0, 6.5, len(dates), dtype=np.float32))
        return dates, values

    def test_multi_range_single_range(self):
        dates, values = self._make_march_series()
        with TemporaryDirectory() as temp_dir:
            forecaster = self._build_non_trivial_forecaster(temp_dir)
            summary, result = forecaster.forecast_date_ranges(
                dates,
                values,
                [(date(2026, 3, 13), date(2026, 3, 15))],
            )

        self.assertEqual(summary["internal_steps"], 3)
        self.assertEqual(summary["selected_days"], 3)
        self.assertEqual(len(result), 3)
        self.assertEqual(
            result["Tanggal"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-03-13", "2026-03-14", "2026-03-15"],
        )

    def test_multi_range_non_contiguous_ranges_preserve_sequence(self):
        dates, values = self._make_march_series()
        with TemporaryDirectory() as temp_dir:
            forecaster = self._build_non_trivial_forecaster(temp_dir)
            summary, result = forecaster.forecast_date_ranges(
                dates,
                values,
                [
                    (date(2026, 3, 28), date(2026, 3, 29)),
                    (date(2026, 3, 13), date(2026, 3, 15)),
                ],
            )

        self.assertEqual(summary["internal_steps"], 17)
        self.assertEqual(summary["selected_days"], 5)
        self.assertEqual(len(result), 5)
        self.assertEqual(
            result["Tanggal"].dt.strftime("%Y-%m-%d").tolist(),
            [
                "2026-03-13",
                "2026-03-14",
                "2026-03-15",
                "2026-03-28",
                "2026-03-29",
            ],
        )
        self.assertEqual(result["Periode"].nunique(), 2)

    def test_multi_range_future_range_starting_later(self):
        dates, values = self._make_march_series()
        with TemporaryDirectory() as temp_dir:
            forecaster = self._build_non_trivial_forecaster(temp_dir)
            expected_full = forecaster.forecast(values, horizon=13)
            summary, result = forecaster.forecast_date_ranges(
                dates,
                values,
                [(date(2026, 3, 20), date(2026, 3, 25))],
            )

        self.assertEqual(summary["internal_steps"], 13)
        self.assertEqual(summary["selected_days"], 6)
        self.assertEqual(
            result["Tanggal"].dt.strftime("%Y-%m-%d").tolist(),
            [
                "2026-03-20",
                "2026-03-21",
                "2026-03-22",
                "2026-03-23",
                "2026-03-24",
                "2026-03-25",
            ],
        )
        np.testing.assert_allclose(
            result["Prediksi LSTM (kW)"].to_numpy(),
            expected_full[7:13],
        )

    def test_multi_range_rejects_overlapping_and_duplicate_ranges(self):
        last_date = date(2026, 3, 12)
        with self.assertRaises(ValueError):
            validate_forecast_ranges(
                [
                    (date(2026, 3, 13), date(2026, 3, 17)),
                    (date(2026, 3, 15), date(2026, 3, 20)),
                ],
                last_historical_date=last_date,
            )
        with self.assertRaises(ValueError):
            validate_forecast_ranges(
                [
                    (date(2026, 3, 13), date(2026, 3, 15)),
                    (date(2026, 3, 13), date(2026, 3, 15)),
                ],
                last_historical_date=last_date,
            )

    def test_multi_range_rejects_invalid_dates_and_empty_selections(self):
        dates, values = self._make_march_series()
        with TemporaryDirectory() as temp_dir:
            forecaster = self._build_non_trivial_forecaster(temp_dir)
            invalid_cases = [
                [],
                [(date(2026, 3, 16), date(2026, 3, 14))],
                [(date(2026, 3, 12), date(2026, 3, 14))],
                [(date(2026, 3, 10), date(2026, 3, 11))],
                [(date(2026, 3, 13), date(2026, 4, 12))],
            ]
            for bad_ranges in invalid_cases:
                with self.subTest(bad_ranges=bad_ranges):
                    with self.assertRaises(ValueError):
                        forecaster.forecast_date_ranges(dates, values, bad_ranges)

    def test_recursive_forecasting_consistency_across_added_ranges(self):
        dates, values = self._make_march_series()
        with TemporaryDirectory() as temp_dir:
            forecaster = self._build_non_trivial_forecaster(temp_dir)
            _, base_result = forecaster.forecast_date_ranges(
                dates,
                values,
                [(date(2026, 3, 28), date(2026, 3, 29))],
            )
            _, extended_result = forecaster.forecast_date_ranges(
                dates,
                values,
                [
                    (date(2026, 3, 13), date(2026, 3, 15)),
                    (date(2026, 3, 28), date(2026, 3, 29)),
                ],
            )

        base_map = dict(
            zip(
                base_result["Tanggal"].dt.strftime("%Y-%m-%d"),
                base_result["Prediksi LSTM (kW)"],
            )
        )
        extended_map = dict(
            zip(
                extended_result["Tanggal"].dt.strftime("%Y-%m-%d"),
                extended_result["Prediksi LSTM (kW)"],
            )
        )
        self.assertAlmostEqual(
            base_map["2026-03-28"], extended_map["2026-03-28"], places=10
        )
        self.assertAlmostEqual(
            base_map["2026-03-29"], extended_map["2026-03-29"], places=10
        )


if __name__ == "__main__":
    unittest.main()
