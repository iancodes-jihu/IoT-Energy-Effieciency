"""Dashboard prediksi beban listrik menggunakan Long Short-Term Memory."""

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.predictor import (
    MAX_FORECAST_HORIZON,
    LSTMLoadForecaster,
    load_load_series,
    validate_forecast_ranges,
)
from src.report_ui import render_reports_tab
from src.reporting import build_full_report


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "dataset" / "beban_listrik_asli.csv"
NUMPY_MODEL_PATH = PROJECT_DIR / "lstm_inference.npz"
KERAS_MODEL_PATH = PROJECT_DIR / "lstm_model.keras"
SCALER_PATH = PROJECT_DIR / "scaler.pkl"

st.set_page_config(
    page_title="Kelompok 6 — Prediksi Beban Listrik (LSTM)",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(120deg, #10B981 0%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: clamp(2rem, 5vw, 3.5rem);
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .sub-header {
        color: #CBD5E1;
        font-size: 1.1rem;
        text-align: center;
        margin: 0 auto 2rem auto;
        max-width: 900px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_load_data(source: str | bytes) -> pd.DataFrame:
    data = load_load_series(source)
    if data.empty:
        raise ValueError("CSV tidak berisi data beban listrik.")
    if (data["avg_energy"] < 0).any():
        raise ValueError("Data beban listrik tidak boleh bernilai negatif.")
    return data


@st.cache_resource(show_spinner="Memuat model LSTM...")
def load_forecaster(
    model_path: str,
    scaler_path: str,
    model_modified: int,
    scaler_modified: int,
) -> LSTMLoadForecaster:
    del model_modified, scaler_modified
    forecaster = LSTMLoadForecaster(model_path, scaler_path)
    forecaster.load()
    return forecaster


def create_evaluation_chart(evaluation: pd.DataFrame, unit: str) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=evaluation["Tanggal"],
            y=evaluation[f"Beban Aktual ({unit})"],
            name="Data Aktual",
            mode="lines",
            line={"color": "#38BDF8", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=evaluation["Tanggal"],
            y=evaluation[f"Prediksi LSTM ({unit})"],
            name="Hasil Prediksi LSTM",
            mode="lines",
            line={"color": "#10B981", "width": 2, "dash": "dash"},
        )
    )
    figure.update_layout(
        title="Data Aktual dan Hasil Prediksi LSTM",
        xaxis_title="Tanggal",
        yaxis_title=f"Beban Listrik ({unit})",
        hovermode="x unified",
        plot_bgcolor="#0B1120",
        paper_bgcolor="#0B1120",
        font={"color": "#F8FAFC"},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def create_forecast_chart(forecast: pd.DataFrame, unit: str) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=forecast["Tanggal"],
            y=forecast[f"Prediksi LSTM ({unit})"],
            name="Hasil Prediksi LSTM",
            mode="lines+markers",
            line={"color": "#10B981", "width": 3},
            marker={"size": 8},
        )
    )
    figure.update_layout(
        title="Peramalan Beban Listrik Mendatang",
        xaxis_title="Tanggal",
        yaxis_title=f"Beban Listrik ({unit})",
        plot_bgcolor="#0B1120",
        paper_bgcolor="#0B1120",
        font={"color": "#F8FAFC"},
        showlegend=False,
    )
    return figure


PERIOD_COLORS = (
    "#10B981",
    "#38BDF8",
    "#F59E0B",
    "#A78BFA",
    "#FB7185",
    "#2DD4BF",
)


def create_multi_range_forecast_chart(forecast: pd.DataFrame, unit: str) -> go.Figure:
    figure = go.Figure()
    value_col = f"Prediksi LSTM ({unit})"
    for idx, (period_label, group) in enumerate(forecast.groupby("Periode", sort=False)):
        color = PERIOD_COLORS[idx % len(PERIOD_COLORS)]
        figure.add_trace(
            go.Scatter(
                x=group["Tanggal"],
                y=group[value_col],
                name=str(period_label),
                mode="lines+markers",
                line={"color": color, "width": 3},
                marker={"size": 8, "color": color},
            )
        )
    figure.update_layout(
        title="Peramalan Beban Listrik pada Rentang Tanggal Terpilih",
        xaxis_title="Tanggal",
        yaxis_title=f"Beban Listrik ({unit})",
        hovermode="x unified",
        plot_bgcolor="#0B1120",
        paper_bgcolor="#0B1120",
        font={"color": "#F8FAFC"},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def _check_candidate_range(
    start_date: date,
    end_date: date,
    existing_ranges: list[tuple[date, date]],
    last_historical_date: date,
) -> None:
    """Memvalidasi kandidat rentang baru sebelum ditambahkan ke daftar pilihan."""
    candidate = [(start_date, end_date)]
    validate_forecast_ranges(
        candidate,
        last_historical_date=last_historical_date,
        max_horizon=MAX_FORECAST_HORIZON,
    )
    if existing_ranges:
        validate_forecast_ranges(
            existing_ranges + candidate,
            last_historical_date=last_historical_date,
            max_horizon=MAX_FORECAST_HORIZON,
        )


def _build_dataset_signature(
    data: pd.DataFrame, data_unit: str, source_label: str
) -> tuple[Any, ...]:
    """Membuat penanda unik dataset aktif agar state laporan selalu sinkron."""
    return (
        source_label,
        data_unit,
        int(len(data)),
        data["day"].iloc[0].isoformat(),
        data["day"].iloc[-1].isoformat(),
        round(float(data["avg_energy"].sum()), 8),
    )


def _get_or_run_sequential_forecast(
    forecaster: LSTMLoadForecaster,
    data: pd.DataFrame,
    horizon: int,
    data_unit: str,
    dataset_sig: tuple[Any, ...],
    model_sig: tuple[Any, ...],
) -> tuple[pd.DataFrame, list[tuple[date, date]], datetime, tuple[Any, ...]]:
    """Menjalankan peramalan berurutan atau mengambil hasil yang sudah di-cache di session_state."""
    cache = st.session_state.setdefault("forecast_cache", {})
    cache_key = ("sequential", dataset_sig, model_sig, int(horizon))
    if cache_key not in cache:
        predictions = forecaster.forecast(data["avg_energy"], horizon)
        forecast_dates = [
            data["day"].iloc[-1] + timedelta(days=offset)
            for offset in range(1, horizon + 1)
        ]
        forecast_data = pd.DataFrame(
            {"Tanggal": forecast_dates, f"Prediksi LSTM ({data_unit})": predictions}
        )
        selected_ranges = [
            (forecast_dates[0].date(), forecast_dates[-1].date())
        ]
        cache[cache_key] = (
            forecast_data,
            selected_ranges,
            datetime.now(),
        )
    forecast_data, selected_ranges, generated_at = cache[cache_key]
    return forecast_data, selected_ranges, generated_at, cache_key


def _get_or_run_multi_range_forecast(
    forecaster: LSTMLoadForecaster,
    data: pd.DataFrame,
    selected_ranges: list[tuple[date, date]],
    data_unit: str,
    dataset_sig: tuple[Any, ...],
    model_sig: tuple[Any, ...],
) -> tuple[dict[str, Any], pd.DataFrame, datetime, tuple[Any, ...]]:
    """Menjalankan peramalan multi-rentang atau mengambil hasil cache di session_state."""
    cache = st.session_state.setdefault("forecast_cache", {})
    sorted_key = tuple(sorted((s, e) for s, e in selected_ranges))
    cache_key = ("custom", dataset_sig, model_sig, sorted_key)
    if cache_key not in cache:
        summary, forecast_data = forecaster.forecast_date_ranges(
            data["day"],
            data["avg_energy"],
            selected_ranges,
            max_horizon=MAX_FORECAST_HORIZON,
            unit=data_unit,
        )
        cache[cache_key] = (summary, forecast_data, datetime.now())
    summary, forecast_data, generated_at = cache[cache_key]
    return summary, forecast_data, generated_at, cache_key


def render_multi_range_forecasting(
    forecaster: LSTMLoadForecaster,
    data: pd.DataFrame,
    data_unit: str,
    dataset_sig: tuple[Any, ...],
    model_sig: tuple[Any, ...],
) -> tuple[dict[str, Any], pd.DataFrame, datetime, tuple[Any, ...]] | None:
    """Menampilkan antarmuka pemilihan multi-rentang tanggal dan hasil peramalannya."""
    st.subheader("Peramalan Rentang Tanggal Kustom")
    last_historical_date = data["day"].iloc[-1].date()
    max_allowed_date = last_historical_date + timedelta(days=MAX_FORECAST_HORIZON)
    st.caption(
        f"Tanggal historis terakhir: {last_historical_date.isoformat()} | "
        f"Batas horizon maksimum: {MAX_FORECAST_HORIZON} hari "
        f"(hingga {max_allowed_date.isoformat()})."
    )

    if "custom_forecast_ranges" not in st.session_state:
        st.session_state["custom_forecast_ranges"] = []
    if "range_input_error" not in st.session_state:
        st.session_state["range_input_error"] = None

    default_start = last_historical_date + timedelta(days=1)
    default_end = last_historical_date + timedelta(days=3)
    picker_suffix = last_historical_date.isoformat()

    col_start, col_end, col_add = st.columns([2, 2, 1])
    with col_start:
        start_input = st.date_input(
            "Tanggal mulai",
            value=default_start,
            key=f"multi_range_start_{picker_suffix}",
        )
    with col_end:
        end_input = st.date_input(
            "Tanggal selesai",
            value=default_end,
            key=f"multi_range_end_{picker_suffix}",
        )
    with col_add:
        st.write("")
        st.write("")
        add_clicked = st.button("Tambah Rentang", use_container_width=True)

    if add_clicked:
        existing = list(st.session_state["custom_forecast_ranges"])
        try:
            _check_candidate_range(
                start_input,
                end_input,
                existing_ranges=existing,
                last_historical_date=last_historical_date,
            )
        except ValueError as error:
            st.session_state["range_input_error"] = str(error)
        else:
            existing.append((start_input, end_input))
            st.session_state["custom_forecast_ranges"] = existing
            st.session_state["range_input_error"] = None
            st.rerun()

    if st.session_state["range_input_error"]:
        st.error(st.session_state["range_input_error"])

    selected_ranges: list[tuple[date, date]] = list(
        st.session_state["custom_forecast_ranges"]
    )

    st.markdown("**Rentang Tanggal Terpilih**")
    if not selected_ranges:
        st.info(
            "Belum ada rentang tanggal yang dipilih. Tambahkan minimal satu rentang "
            "tanggal di atas untuk menjalankan peramalan."
        )
        return None

    for idx, (range_start, range_end) in enumerate(selected_ranges):
        days_count = (range_end - range_start).days + 1
        info_col, btn_col = st.columns([5, 1])
        info_col.markdown(
            f"- **Rentang {idx + 1}:** `{range_start.isoformat()}` s/d "
            f"`{range_end.isoformat()}` ({days_count} hari)"
        )
        if btn_col.button("Hapus", key=f"remove_range_{idx}", use_container_width=True):
            updated = [
                pair for i, pair in enumerate(selected_ranges) if i != idx
            ]
            st.session_state["custom_forecast_ranges"] = updated
            st.session_state["range_input_error"] = None
            if not updated:
                st.session_state["latest_forecast_state"] = None
            st.rerun()

    if len(selected_ranges) > 1:
        if st.button("Hapus Semua Rentang", key="clear_all_ranges"):
            st.session_state["custom_forecast_ranges"] = []
            st.session_state["range_input_error"] = None
            st.session_state["latest_forecast_state"] = None
            st.rerun()

    try:
        summary, forecast_data, generated_at, cache_key = _get_or_run_multi_range_forecast(
            forecaster=forecaster,
            data=data,
            selected_ranges=selected_ranges,
            data_unit=data_unit,
            dataset_sig=dataset_sig,
            model_sig=model_sig,
        )
    except (ValueError, RuntimeError) as error:
        st.error(f"Peramalan rentang tanggal tidak dapat dijalankan: {error}")
        return None

    sorted_ranges = summary["ranges"]
    range_labels = ", ".join(
        f"{start.isoformat()} s/d {end.isoformat()}" for start, end in sorted_ranges
    )
    st.caption(
        f"Rentang aktif (urut kronologis): {range_labels}. "
        f"Model menghitung {summary['internal_steps']} langkah sliding-window "
        "secara berurutan dan hanya menampilkan tanggal yang dipilih."
    )

    stat_col1, stat_col2, stat_col3 = st.columns(3)
    stat_col1.metric("Rentang terpilih", f"{len(sorted_ranges)} periode")
    stat_col2.metric("Jumlah hari terpilih", f"{summary['selected_days']} hari")
    stat_col3.metric("Horizon maksimum", f"{summary['internal_steps']} hari")

    st.plotly_chart(
        create_multi_range_forecast_chart(forecast_data, data_unit),
        width="stretch",
    )

    display_table = forecast_data.copy()
    display_table["Tanggal"] = pd.to_datetime(display_table["Tanggal"]).dt.strftime(
        "%Y-%m-%d"
    )
    st.dataframe(
        display_table.style.format({f"Prediksi LSTM ({data_unit})": "{:.3f}"}),
        width="stretch",
        hide_index=True,
    )
    return summary, forecast_data, generated_at, cache_key


def main() -> None:
    st.markdown(
        '<div class="main-header">Kelompok 6 — Prediksi Beban Listrik (LSTM)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">Sistem Cerdas Peramalan Konsumsi Beban Listrik '
        "Menggunakan Long Short-Term Memory</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Konfigurasi Peramalan")
        data_path = st.text_input("Lokasi data harian", str(DEFAULT_DATA_PATH))
        uploaded_file = st.file_uploader(
            "Atau unggah CSV data beban harian",
            type=["csv"],
            help="Gunakan kolom datetime/date dan load_kw/load_mw; daya per jam akan dirata-ratakan per hari.",
        )
        forecast_mode = st.radio(
            "Mode peramalan",
            options=["Horizon berurutan", "Rentang tanggal kustom"],
            index=0,
        )
        horizon = 7
        if forecast_mode == "Horizon berurutan":
            horizon = st.slider(
                "Horizon peramalan (hari)",
                min_value=1,
                max_value=MAX_FORECAST_HORIZON,
                value=7,
            )
        else:
            st.caption(
                f"Pilih satu atau beberapa rentang tanggal hingga maksimal "
                f"{MAX_FORECAST_HORIZON} hari setelah data historis terakhir."
            )
        st.caption("Model menggunakan beban historis sebagai masukan deret waktu.")

    data_source = uploaded_file.getvalue() if uploaded_file else data_path
    try:
        data = load_load_data(data_source)
    except (OSError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Data beban tidak dapat dibaca: {error}")
        return
    data_unit = data.attrs.get("unit", "kW")
    if uploaded_file:
        source_label = uploaded_file.name
    elif Path(data_path).resolve() == DEFAULT_DATA_PATH.resolve():
        source_label = "Dataset daya listrik rumah tangga UCI"
    else:
        source_label = Path(data_path).name
    st.caption(
        f"Sumber data: {source_label} | Satuan: {data_unit}"
    )

    dataset_sig = _build_dataset_signature(data, data_unit, source_label)
    source_column = data.attrs.get("source_column")

    if NUMPY_MODEL_PATH.is_file():
        selected_model_path = NUMPY_MODEL_PATH
    elif KERAS_MODEL_PATH.is_file():
        selected_model_path = KERAS_MODEL_PATH
    else:
        selected_model_path = None

    model_exists = selected_model_path is not None and (
        selected_model_path.suffix == ".npz" or SCALER_PATH.is_file()
    )
    forecaster = None
    model_sig: tuple[Any, ...] | None = None
    if model_exists:
        try:
            selected_scaler_path = (
                SCALER_PATH if selected_model_path.suffix == ".keras" else SCALER_PATH
            )
            model_mtime = selected_model_path.stat().st_mtime_ns
            scaler_mtime = SCALER_PATH.stat().st_mtime_ns if SCALER_PATH.exists() else 0
            forecaster = load_forecaster(
                str(selected_model_path),
                str(selected_scaler_path),
                model_mtime,
                scaler_mtime,
            )
            model_sig = (str(selected_model_path), model_mtime, scaler_mtime)
        except (FileNotFoundError, ImportError, ValueError, OSError) as error:
            st.error(f"Model LSTM tidak dapat digunakan: {error}")

    if "latest_forecast_state" not in st.session_state:
        st.session_state["latest_forecast_state"] = None

    tab_dashboard, tab_reports = st.tabs(["Dashboard & Peramalan", "Reports"])
    empty_report_reason: str | None = None

    with tab_dashboard:
        if forecaster is None or model_sig is None:
            st.session_state["latest_forecast_state"] = None
            empty_report_reason = (
                "No forecast has been generated yet because the LSTM inference model is not loaded."
            )
            if not model_exists:
                st.warning(
                    "Artefak inferensi LSTM belum tersedia. Jalankan colab_train_lstm.py "
                    "di Google Colab, lalu letakkan lstm_inference.npz di folder proyek."
                )
                st.caption(
                    "Artefak .npz menjalankan model di aplikasi ini dengan NumPy; TensorFlow "
                    "hanya diperlukan saat pelatihan di Colab."
                )
        else:
            with st.sidebar:
                st.subheader("Parameter Model LSTM")
                st.metric("Sliding window (time steps)", forecaster.time_steps)
                st.metric("Unit LSTM", forecaster.lstm_units)

            eval_cache = st.session_state.setdefault("evaluation_cache", {})
            eval_key = (dataset_sig, model_sig)
            if eval_key not in eval_cache:
                try:
                    eval_metrics, eval_df = forecaster.evaluate(
                        data["day"], data["avg_energy"]
                    )
                    eval_cache[eval_key] = (eval_metrics, eval_df, None)
                except (ValueError, RuntimeError) as error:
                    eval_cache[eval_key] = (None, None, str(error))
            metrics, evaluation, eval_error = eval_cache[eval_key]

            if eval_error is not None:
                st.warning(f"Evaluasi model tidak tersedia: {eval_error}")
            elif metrics is not None and evaluation is not None:
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("RMSE", f"{metrics['rmse']:.3f} {data_unit}")
                metric_col2.metric("MAE", f"{metrics['mae']:.3f} {data_unit}")
                metric_col3.metric("Data evaluasi", f"{len(evaluation)} hari")
                st.caption(
                    "Evaluasi menggunakan 20% data paling akhir yang tidak dipakai saat pelatihan."
                )
                evaluation_chart_df = evaluation.rename(
                    columns={
                        "Beban Aktual (kWh)": f"Beban Aktual ({data_unit})",
                        "Prediksi LSTM (kWh)": f"Prediksi LSTM ({data_unit})",
                    }
                )
                st.plotly_chart(
                    create_evaluation_chart(evaluation_chart_df, data_unit),
                    width="stretch",
                )

            if forecast_mode == "Horizon berurutan":
                try:
                    (
                        forecast_data,
                        selected_ranges,
                        generated_at,
                        cache_key,
                    ) = _get_or_run_sequential_forecast(
                        forecaster=forecaster,
                        data=data,
                        horizon=horizon,
                        data_unit=data_unit,
                        dataset_sig=dataset_sig,
                        model_sig=model_sig,
                    )
                except (ValueError, RuntimeError) as error:
                    st.error(f"Peramalan tidak dapat dilakukan: {error}")
                    st.session_state["latest_forecast_state"] = None
                    empty_report_reason = f"Forecast could not be generated: {error}"
                else:
                    st.plotly_chart(
                        create_forecast_chart(forecast_data, data_unit),
                        width="stretch",
                    )
                    st.dataframe(
                        forecast_data.style.format(
                            {f"Prediksi LSTM ({data_unit})": "{:.3f}"}
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                    st.session_state["latest_forecast_state"] = {
                        "cache_key": cache_key,
                        "dataset_signature": dataset_sig,
                        "mode": "Sequential Horizon",
                        "forecast_df": forecast_data,
                        "selected_ranges": selected_ranges,
                        "internal_steps": int(horizon),
                        "unit": data_unit,
                        "source_label": source_label,
                        "source_column": source_column,
                        "historical_df": data,
                        "evaluation_metrics": metrics,
                        "evaluation_df": evaluation,
                        "time_steps": forecaster.time_steps,
                        "generated_at": generated_at,
                    }
            else:
                multi_result = render_multi_range_forecasting(
                    forecaster=forecaster,
                    data=data,
                    data_unit=data_unit,
                    dataset_sig=dataset_sig,
                    model_sig=model_sig,
                )
                if multi_result is None:
                    st.session_state["latest_forecast_state"] = None
                    empty_report_reason = (
                        "No custom date-range forecast has been generated yet. "
                        "Add at least one valid future date range in Dashboard & Peramalan first."
                    )
                else:
                    summary, forecast_data, generated_at, cache_key = multi_result
                    st.session_state["latest_forecast_state"] = {
                        "cache_key": cache_key,
                        "dataset_signature": dataset_sig,
                        "mode": "Custom Multi-Range",
                        "forecast_df": forecast_data,
                        "selected_ranges": summary["ranges"],
                        "internal_steps": int(summary["internal_steps"]),
                        "unit": data_unit,
                        "source_label": source_label,
                        "source_column": source_column,
                        "historical_df": data,
                        "evaluation_metrics": metrics,
                        "evaluation_df": evaluation,
                        "time_steps": forecaster.time_steps,
                        "generated_at": generated_at,
                    }

        with st.expander("Cara Kerja Memori LSTM"):
            st.markdown(
                """
                LSTM mengolah data berurutan dengan *cell state* sebagai jalur memori
                jangka panjang. Tiga gerbang mengatur informasi yang mengalir:

                - **Forget Gate (gerbang lupa):** memilih informasi lama yang perlu
                  dipertahankan atau dihapus.
                - **Input Gate (gerbang masukan):** memilih informasi baru untuk
                  disimpan ke dalam memori.
                - **Output Gate (gerbang keluaran):** menentukan bagian memori yang
                  digunakan untuk menghasilkan prediksi.

                Mekanisme ini membantu model mempelajari pola beban listrik dari
                rangkaian nilai pada *sliding window*.
                """
            )

    with tab_reports:
        latest_state = st.session_state.get("latest_forecast_state")
        if latest_state is None or latest_state.get("dataset_signature") != dataset_sig:
            render_reports_tab(None, empty_reason=empty_report_reason)
        else:
            report_cache = st.session_state.setdefault("report_cache", {})
            report_key = (latest_state["cache_key"], latest_state["generated_at"])
            if report_key not in report_cache:
                report_cache[report_key] = build_full_report(
                    forecast_df=latest_state["forecast_df"],
                    selected_ranges=latest_state["selected_ranges"],
                    historical_df=latest_state["historical_df"],
                    unit=latest_state["unit"],
                    mode=latest_state["mode"],
                    evaluation_metrics=latest_state["evaluation_metrics"],
                    evaluation_df=latest_state["evaluation_df"],
                    time_steps=latest_state["time_steps"],
                    source_label=latest_state["source_label"],
                    source_column=latest_state["source_column"],
                    internal_steps=latest_state["internal_steps"],
                    generated_at=latest_state["generated_at"],
                )
            render_reports_tab(report_cache[report_key])

    st.divider()
    st.caption(
        "Kelompok 6 | Sistem Cerdas | Program Studi Teknik Komputer | "
        "Universitas Borneo Tarakan"
    )


if __name__ == "__main__":
    main()
