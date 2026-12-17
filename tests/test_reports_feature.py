import io
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.predictor import LSTMLoadForecaster, load_load_series
from src.report_export import (
    export_forecast_daily_csv,
    export_forecast_summary_csv,
    export_historical_daily_csv,
    export_report_pdf,
)
from src.reporting import (
    build_comparison_summary,
    build_evaluation_metadata,
    build_forecast_summary,
    build_full_report,
    build_historical_summary,
    derive_daily_energy_kwh,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent


class ReportingCalculationTests(unittest.TestCase):
    def test_unit_conversion_kw_vs_kwh(self):
        self.assertAlmostEqual(derive_daily_energy_kwh(1.5, "kW"), 36.0)
        self.assertAlmostEqual(derive_daily_energy_kwh(1.5, "kWh"), 1.5)
        with self.assertRaises(ValueError):
            derive_daily_energy_kwh(1.0, "MW")

    def test_multi_range_summary_excludes_intermediate_unselected_dates(self):
        # Include an extra intermediate date in input df to confirm strict filtering.
        forecast_df = pd.DataFrame(
            {
                "Tanggal": pd.to_datetime(
                    [
                        "2010-11-26",
                        "2010-11-27",
                        "2010-11-28",
                        "2010-11-29",  # unselected intermediate date
                        "2010-11-30",  # unselected intermediate date
                        "2010-12-01",
                        "2010-12-02",
                    ]
                ),
                "Prediksi LSTM (kW)": [1.0, 2.0, 1.5, 99.0, 88.0, 3.0, 1.0],
            }
        )
        selected_ranges = [
            (date(2010, 11, 26), date(2010, 11, 28)),
            (date(2010, 12, 1), date(2010, 12, 2)),
        ]

        combined, ranges, daily_df = build_forecast_summary(
            forecast_df=forecast_df,
            selected_ranges=selected_ranges,
            unit="kW",
            mode="Custom Multi-Range",
            internal_steps=7,
        )

        self.assertEqual(len(daily_df), 5)
        self.assertNotIn(date(2010, 11, 29), daily_df["date"].tolist())
        self.assertNotIn(date(2010, 11, 30), daily_df["date"].tolist())

        # Combined summary over [1.0, 2.0, 1.5, 3.0, 1.0]
        self.assertEqual(combined["selected_days"], 5)
        self.assertEqual(combined["range_count"], 2)
        self.assertEqual(combined["internal_steps"], 7)
        self.assertAlmostEqual(combined["avg_load"], 1.7)
        self.assertAlmostEqual(combined["total_energy_kwh"], 8.5 * 24.0)
        self.assertAlmostEqual(combined["max_load"], 3.0)
        self.assertEqual(combined["max_date"], date(2010, 12, 1))
        self.assertAlmostEqual(combined["min_load"], 1.0)
        self.assertEqual(combined["min_date"], date(2010, 11, 26))

        # Individual range summaries
        self.assertEqual(len(ranges), 2)
        self.assertEqual(ranges[0]["selected_days"], 3)
        self.assertAlmostEqual(ranges[0]["avg_load"], 1.5)
        self.assertAlmostEqual(ranges[0]["total_energy_kwh"], 4.5 * 24.0)
        self.assertEqual(ranges[1]["selected_days"], 2)
        self.assertAlmostEqual(ranges[1]["avg_load"], 2.0)
        self.assertAlmostEqual(ranges[1]["total_energy_kwh"], 4.0 * 24.0)

    def test_historical_calendar_window_with_missing_dates_not_filled(self):
        # Last historical date is 2010-11-25, selected_days=10 => 2010-11-16..2010-11-25
        # Leave 2010-11-18 and 2010-11-20 missing.
        dates = [
            "2010-11-10",
            "2010-11-15",
            "2010-11-16",
            "2010-11-17",
            "2010-11-19",
            "2010-11-21",
            "2010-11-22",
            "2010-11-23",
            "2010-11-24",
            "2010-11-25",
        ]
        vals = [5.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        historical_df = pd.DataFrame(
            {"day": pd.to_datetime(dates), "avg_energy": vals}
        )

        hist_summary, hist_daily = build_historical_summary(
            historical_df=historical_df,
            selected_days=10,
            unit="kW",
        )

        self.assertEqual(hist_summary["start_date"], date(2010, 11, 16))
        self.assertEqual(hist_summary["end_date"], date(2010, 11, 25))
        self.assertEqual(hist_summary["expected_days"], 10)
        self.assertEqual(hist_summary["available_days"], 8)
        self.assertEqual(hist_summary["missing_days"], 2)
        self.assertFalse(hist_summary["is_complete"])
        self.assertEqual(hist_summary["coverage_status"], "Incomplete")
        # Average of [1,2,3,4,5,6,7,8] = 4.5 (must NOT pull 2010-11-10 or 2010-11-15, nor fill zeros!)
        self.assertAlmostEqual(hist_summary["avg_load"], 4.5)
        self.assertAlmostEqual(hist_summary["total_energy_kwh"], 36.0 * 24.0)

        self.assertEqual(len(hist_daily), 10)
        missing_rows = hist_daily[hist_daily["availability_status"] == "Missing"]
        self.assertEqual(
            missing_rows["date"].tolist(),
            [date(2010, 11, 18), date(2010, 11, 20)],
        )
        self.assertTrue(missing_rows["actual_value"].isna().all())

    def test_comparison_percentage_change_and_zero_historical_average_safety(self):
        forecast_summary = {
            "avg_load": 2.4,
            "load_unit": "kW",
        }
        hist_complete = {
            "avg_load": 2.0,
            "is_complete": True,
            "available_days": 5,
            "expected_days": 5,
            "missing_days": 0,
            "coverage_pct": 100.0,
        }
        comp = build_comparison_summary(forecast_summary, hist_complete)
        self.assertAlmostEqual(comp["difference"], 0.4)
        self.assertTrue(comp["percentage_change_valid"])
        self.assertAlmostEqual(comp["percentage_change"], 20.0)
        self.assertIsNone(comp["incomplete_warning"])

        hist_zero = {
            "avg_load": 0.0,
            "is_complete": True,
            "available_days": 5,
            "expected_days": 5,
            "missing_days": 0,
            "coverage_pct": 100.0,
        }
        comp_zero = build_comparison_summary(forecast_summary, hist_zero)
        self.assertAlmostEqual(comp_zero["difference"], 2.4)
        self.assertFalse(comp_zero["percentage_change_valid"])
        self.assertIsNone(comp_zero["percentage_change"])

    def test_evaluation_metadata_dynamic_and_unavailable_fallback(self):
        unavail = build_evaluation_metadata(None, None, 7, "kW")
        self.assertFalse(unavail["available"])
        self.assertIsNone(unavail["rmse"])
        self.assertIsNone(unavail["mae"])
        self.assertIsNone(unavail["sample_count"])

        data = load_load_series(PROJECT_DIR / "dataset" / "beban_listrik_asli.csv")
        forecaster = LSTMLoadForecaster(PROJECT_DIR / "lstm_inference.npz")
        forecaster.load()
        metrics, eval_df = forecaster.evaluate(data["day"], data["avg_energy"])
        meta = build_evaluation_metadata(
            metrics, eval_df, forecaster.time_steps, data.attrs["unit"]
        )
        self.assertTrue(meta["available"])
        self.assertAlmostEqual(meta["rmse"], metrics["rmse"])
        self.assertAlmostEqual(meta["mae"], metrics["mae"])
        self.assertEqual(meta["sample_count"], len(eval_df))
        self.assertEqual(meta["unit"], "kW")
        self.assertIn("1-step-ahead", meta["disclaimer"])


class ReportExportTests(unittest.TestCase):
    def _build_sample_report(self, include_missing_hist: bool = True) -> dict:
        dates = [
            "2010-11-15",
            "2010-11-16",
            "2010-11-17",
            "2010-11-19",  # 2010-11-18 missing
            "2010-11-20",
        ]
        if not include_missing_hist:
            dates = [
                "2010-11-16",
                "2010-11-17",
                "2010-11-18",
                "2010-11-19",
                "2010-11-20",
            ]
        historical_df = pd.DataFrame(
            {
                "day": pd.to_datetime(dates),
                "avg_energy": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        forecast_df = pd.DataFrame(
            {
                "Tanggal": pd.to_datetime(["2010-11-21", "2010-11-22", "2010-11-24"]),
                "Prediksi LSTM (kW)": [2.5, 3.5, 4.5],
            }
        )
        selected_ranges = [
            (date(2010, 11, 21), date(2010, 11, 22)),
            (date(2010, 11, 24), date(2010, 11, 24)),
        ]
        eval_df = pd.DataFrame(
            {
                "Tanggal": pd.to_datetime(["2010-11-19", "2010-11-20"]),
                "Beban Aktual (kWh)": [4.0, 5.0],
                "Prediksi LSTM (kWh)": [3.8, 4.9],
            }
        )
        return build_full_report(
            forecast_df=forecast_df,
            selected_ranges=selected_ranges,
            historical_df=historical_df,
            unit="kW",
            mode="Custom Multi-Range",
            evaluation_metrics={"rmse": 0.158, "mae": 0.150},
            evaluation_df=eval_df,
            time_steps=7,
            source_label="synthetic_test.csv",
            source_column="load_kw",
            internal_steps=4,
            generated_at=datetime(2026, 12, 17, 1, 30, 0),
        )

    def test_pdf_export_is_valid_and_readable(self):
        report = self._build_sample_report(include_missing_hist=True)
        pdf_bytes = export_report_pdf(report)

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf_bytes[-128:])
        self.assertGreater(len(pdf_bytes), 2000)

    def test_pdf_stdlib_fallback_produces_valid_pdf_without_fpdf(self):
        import src.report_export as report_export_mod

        report = self._build_sample_report(include_missing_hist=True)
        with patch.object(report_export_mod, "_HAS_FPDF", False):
            pdf_bytes = report_export_mod.export_report_pdf(report)

        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf_bytes[-64:])
        self.assertIn(b"Combined Forecast Summary", pdf_bytes)
        self.assertIn(b"Model Evaluation Metrics", pdf_bytes)
        self.assertGreater(len(pdf_bytes), 2000)

    def test_csv_exports_contain_expected_columns_and_preserve_missing_values(self):
        report = self._build_sample_report(include_missing_hist=True)

        fc_csv = pd.read_csv(io.BytesIO(export_forecast_daily_csv(report)))
        self.assertEqual(
            list(fc_csv.columns),
            [
                "date",
                "predicted_value",
                "unit",
                "range_id",
                "range_label",
                "derived_daily_energy_kwh",
            ],
        )
        self.assertEqual(fc_csv["date"].tolist(), ["2010-11-21", "2010-11-22", "2010-11-24"])
        self.assertTrue((fc_csv["unit"] == "kW").all())
        np.testing.assert_allclose(fc_csv["predicted_value"].to_numpy(), [2.5, 3.5, 4.5])

        hist_csv = pd.read_csv(io.BytesIO(export_historical_daily_csv(report)))
        self.assertEqual(
            list(hist_csv.columns),
            [
                "date",
                "actual_value",
                "availability_status",
                "unit",
                "derived_daily_energy_kwh",
            ],
        )
        self.assertEqual(hist_csv["date"].tolist(), ["2010-11-18", "2010-11-19", "2010-11-20"])
        self.assertEqual(hist_csv["availability_status"].tolist(), ["Missing", "Available", "Available"])
        self.assertTrue(pd.isna(hist_csv.loc[0, "actual_value"]))

        summary_csv = pd.read_csv(io.BytesIO(export_forecast_summary_csv(report)))
        sections = set(summary_csv["section"].tolist())
        self.assertTrue(
            {
                "dataset_info",
                "range_summary",
                "combined_forecast",
                "historical_summary",
                "comparison",
                "model_evaluation",
            }.issubset(sections)
        )
        comb_avg_row = summary_csv[
            (summary_csv["section"] == "combined_forecast")
            & (summary_csv["metric"] == "average_daily_load")
        ]
        self.assertAlmostEqual(float(comb_avg_row["value"].iloc[0]), report["combined_forecast"]["avg_load"])


class StreamlitAppReportsIntegrationTests(unittest.TestCase):
    def test_app_loads_with_reports_tab_and_sequential_forecast(self):
        at = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=30)
        at.run()

        self.assertFalse(at.exception)
        self.assertEqual([t.label for t in at.tabs], ["Dashboard & Peramalan", "Reports"])

        state = at.session_state["latest_forecast_state"]
        self.assertIsNotNone(state)
        self.assertEqual(state["mode"], "Sequential Horizon")
        self.assertEqual(len(state["forecast_df"]), 7)
        self.assertEqual(state["unit"], "kW")
        self.assertIsNotNone(state["evaluation_metrics"])
        self.assertEqual(len(state["evaluation_df"]), 284)

    def test_switching_to_custom_mode_without_ranges_shows_empty_report_state(self):
        at = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        # Switch sidebar radio to custom multi-range mode without adding any ranges
        at.sidebar.radio[0].set_value("Rentang tanggal kustom").run()
        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state["latest_forecast_state"])
        info_texts = [el.value for el in at.info]
        self.assertTrue(
            any("No custom date-range forecast has been generated yet" in text for text in info_texts)
        )

    def test_custom_multi_range_forecast_populates_reports_and_avoids_redundant_recompute(self):
        at = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value("Rentang tanggal kustom").run()

        # Add Range 1: 2010-11-26 to 2010-11-28 (3 days)
        at.date_input[0].set_value(date(2010, 11, 26))
        at.date_input[1].set_value(date(2010, 11, 28))
        add_btn = next(b for b in at.button if b.label == "Tambah Rentang")
        add_btn.click().run()
        self.assertFalse(at.exception)

        # Add Range 2: 2010-12-03 to 2010-12-05 (3 days) -> internal_steps=10, selected=6
        at.date_input[0].set_value(date(2010, 12, 3))
        at.date_input[1].set_value(date(2010, 12, 5))
        add_btn = next(b for b in at.button if b.label == "Tambah Rentang")
        add_btn.click().run()
        self.assertFalse(at.exception)

        state = at.session_state["latest_forecast_state"]
        self.assertIsNotNone(state)
        self.assertEqual(state["mode"], "Custom Multi-Range")
        self.assertEqual(state["internal_steps"], 10)
        self.assertEqual(len(state["forecast_df"]), 6)

        # Verify subsequent rerun does NOT invoke recursive forecast_date_ranges again
        with patch.object(
            LSTMLoadForecaster,
            "forecast_date_ranges",
            side_effect=AssertionError("Should use cached forecast state on rerun"),
        ):
            at.run()
            self.assertFalse(at.exception)

        self.assertEqual(at.session_state["latest_forecast_state"]["internal_steps"], 10)
        self.assertEqual(len(at.session_state["latest_forecast_state"]["forecast_df"]), 6)


if __name__ == "__main__":
    unittest.main()
