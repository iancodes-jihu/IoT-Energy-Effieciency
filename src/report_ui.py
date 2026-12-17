"""Komponen UI Streamlit dan grafik Plotly untuk tab Laporan."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.report_export import (
    export_forecast_daily_csv,
    export_forecast_summary_csv,
    export_historical_daily_csv,
    export_report_pdf,
)


def _fmt_num(value: float | None, decimals: int = 3) -> str:
    if value is None or pd.isna(value):
        return "Tidak Tersedia"
    return f"{float(value):.{decimals}f}"


def _fmt_date(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Tidak Tersedia"
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def create_comparison_chart(report: dict[str, Any]) -> go.Figure:
    """Membuat visualisasi perbandingan historis aktual vs peramalan LSTM (bukan data terukur)."""
    comp = report["comparison"]
    hist = report["historical_summary"]
    comb = report["combined_forecast"]
    hist_df = report["historical_daily"]
    fc_df = report["forecast_daily"]
    unit = comp["unit"]

    figure = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.38, 0.62],
        subplot_titles=(
            f"Ringkasan Perbandingan ({unit})",
            f"Beban Harian Teramati Historis vs. Prediksi LSTM ({unit})",
        ),
        horizontal_spacing=0.1,
    )

    categories = ["Rata-rata", "Minimum", "Maksimum"]
    hist_vals = [
        hist["avg_load"] if hist["avg_load"] is not None else 0.0,
        hist["min_load"] if hist["min_load"] is not None else 0.0,
        hist["max_load"] if hist["max_load"] is not None else 0.0,
    ]
    fc_vals = [
        comb["avg_load"] if comb["avg_load"] is not None else 0.0,
        comb["min_load"] if comb["min_load"] is not None else 0.0,
        comb["max_load"] if comb["max_load"] is not None else 0.0,
    ]

    if hist["available_days"] > 0:
        figure.add_trace(
            go.Bar(
                name="Historis Aktual (Teramati)",
                x=categories,
                y=hist_vals,
                marker_color="#38BDF8",
                text=[f"{v:.3f}" for v in hist_vals],
                textposition="auto",
            ),
            row=1,
            col=1,
        )

    figure.add_trace(
        go.Bar(
            name="Peramalan LSTM (Prediksi)",
            x=categories,
            y=fc_vals,
            marker_color="#10B981",
            text=[f"{v:.3f}" for v in fc_vals],
            textposition="auto",
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Scatter(
            x=pd.to_datetime(hist_df["date"]),
            y=hist_df["actual_value"],
            name="Harian Historis Teramati",
            mode="lines+markers",
            line={"color": "#38BDF8", "width": 2},
            marker={"size": 6, "color": "#38BDF8"},
            connectgaps=False,
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    figure.add_trace(
        go.Scatter(
            x=pd.to_datetime(fc_df["date"]),
            y=fc_df["predicted_value"],
            name="Harian Prediksi LSTM",
            mode="lines+markers",
            line={"color": "#10B981", "width": 2.5, "dash": "dash"},
            marker={"size": 7, "color": "#10B981", "symbol": "diamond"},
            connectgaps=False,
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    coverage_tag = (
        f"Cakupan historis lengkap ({comp['available_days']}/{comp['expected_days']} hari)"
        if comp["is_complete"]
        else f"Cakupan historis tidak lengkap ({comp['available_days']}/{comp['expected_days']} hari)"
    )

    figure.update_layout(
        title=f"Perbandingan Beban Historis Teramati vs. Prediksi LSTM — {coverage_tag}",
        barmode="group",
        hovermode="x unified",
        plot_bgcolor="#0B1120",
        paper_bgcolor="#0B1120",
        font={"color": "#F8FAFC"},
        legend={"orientation": "h", "y": 1.14},
        height=430,
    )
    figure.update_yaxes(title_text=f"Beban ({unit})", row=1, col=1, gridcolor="#1E293B")
    figure.update_yaxes(title_text=f"Beban ({unit})", row=1, col=2, gridcolor="#1E293B")
    figure.update_xaxes(gridcolor="#1E293B", row=1, col=1)
    figure.update_xaxes(title_text="Tanggal", gridcolor="#1E293B", row=1, col=2)
    return figure


def _inject_report_styles() -> None:
    st.markdown(
        """
        <style>
        .report-banner {
            background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
            border: 1px solid #10B981;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .report-banner h3 {
            color: #10B981;
            margin: 0 0 0.25rem 0;
            font-size: 1.25rem;
        }
        .report-banner p {
            color: #CBD5E1;
            margin: 0;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_reports_tab(report: dict[str, Any] | None, empty_reason: str | None = None) -> None:
    """Merender seluruh tab Laporan atau pesan jika peramalan belum dibuat."""
    _inject_report_styles()

    if report is None:
        st.info(
            empty_reason
            or "Belum ada hasil peramalan yang dibuat. Silakan jalankan peramalan terlebih "
            "dahulu pada tab Dashboard & Peramalan (Horizon Berurutan atau Rentang Tanggal Kustom)."
        )
        return

    ds = report["dataset_info"]
    comb = report["combined_forecast"]
    hist = report["historical_summary"]
    comp = report["comparison"]
    ev = report["evaluation"]
    c_unit = comb["load_unit"]
    h_unit = hist["load_unit"]

    generated_str = report["generated_at"].strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(
        f"""
        <div class="report-banner">
            <h3>{report['title']}</h3>
            <p>
                Dataset: <strong>{ds['source_label']}</strong> ({ds['source_column']}, satuan: <strong>{ds['unit']}</strong>)
                &nbsp;|&nbsp; Mode: <strong>{comb['mode']}</strong>
                &nbsp;|&nbsp; Dibuat: <strong>{generated_str}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Kontrol Ekspor
    st.subheader("Ekspor Laporan")
    pdf_bytes = export_report_pdf(report)
    fc_daily_csv = export_forecast_daily_csv(report)
    hist_daily_csv = export_historical_daily_csv(report)
    summary_csv = export_forecast_summary_csv(report)

    exp_col1, exp_col2, exp_col3, exp_col4 = st.columns(4)
    with exp_col1:
        st.download_button(
            label="Unduh Laporan PDF",
            data=pdf_bytes,
            file_name="energy_consumption_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with exp_col2:
        st.download_button(
            label="Unduh forecast_daily.csv",
            data=fc_daily_csv,
            file_name="forecast_daily.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col3:
        st.download_button(
            label="Unduh historical_daily.csv",
            data=hist_daily_csv,
            file_name="historical_daily.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col4:
        st.download_button(
            label="Unduh forecast_summary.csv",
            data=summary_csv,
            file_name="forecast_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()

    # 1. Ringkasan Peramalan Gabungan
    st.subheader("Ringkasan Peramalan (Hanya Tanggal Terpilih)")
    st.caption(
        f"Rentang terpilih: {comb['range_count']} periode | Hari terpilih: {comb['selected_days']} hari | "
        f"Langkah rekursif internal: {comb['internal_steps']} langkah (tanggal antara yang tidak dipilih dikecualikan). "
        f"{comb['energy_derivation_note']}"
    )
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    f_col1.metric(
        "Total Energi Teramalkan",
        f"{_fmt_num(comb['total_energy_kwh'], 3)} {comb['energy_unit']}",
    )
    f_col2.metric(
        "Rata-rata Beban Harian Prediksi",
        f"{_fmt_num(comb['avg_load'], 3)} {c_unit}",
    )
    f_col3.metric(
        "Beban Prediksi Maksimum",
        f"{_fmt_num(comb['max_load'], 3)} {c_unit}",
        delta=f"Tanggal: {_fmt_date(comb['max_date'])}",
        delta_color="off",
    )
    f_col4.metric(
        "Beban Prediksi Minimum",
        f"{_fmt_num(comb['min_load'], 3)} {c_unit}",
        delta=f"Tanggal: {_fmt_date(comb['min_date'])}",
        delta_color="off",
    )

    f_meta1, f_meta2 = st.columns(2)
    f_meta1.metric("Jumlah Hari Peramalan Terpilih", f"{comb['selected_days']} hari")
    f_meta2.metric("Jumlah Rentang Tanggal Terpilih", f"{comb['range_count']} rentang")

    # Ringkasan Per Rentang Tanggal
    st.markdown("**Ringkasan Per Rentang Tanggal Terpilih**")
    range_table = pd.DataFrame(
        [
            {
                "Rentang": rng["range_label"],
                "Hari Terpilih": rng["selected_days"],
                f"Total Energi ({rng['energy_unit']})": rng["total_energy_kwh"],
                f"Rata-rata Beban ({rng['load_unit']})": rng["avg_load"],
                f"Beban Maks ({rng['load_unit']})": rng["max_load"],
                "Tanggal Maks": _fmt_date(rng["max_date"]),
                f"Beban Min ({rng['load_unit']})": rng["min_load"],
                "Tanggal Min": _fmt_date(rng["min_date"]),
            }
            for rng in report["range_summaries"]
        ]
    )
    st.dataframe(
        range_table.style.format(
            {
                f"Total Energi ({comb['energy_unit']})": "{:.3f}",
                f"Rata-rata Beban ({c_unit})": "{:.3f}",
                f"Beban Maks ({c_unit})": "{:.3f}",
                f"Beban Min ({c_unit})": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # 2. Ringkasan Konsumsi Historis
    st.subheader("Ringkasan Konsumsi Historis (Periode Kalender Setara)")
    st.caption(
        f"Jendela kalender pembanding: {_fmt_date(hist['start_date'])} s/d {_fmt_date(hist['end_date'])} "
        f"({hist['expected_days']} hari kalender hingga tanggal observasi historis terakhir). "
        f"Cakupan penuh dataset: {ds['observed_days']}/{ds['calendar_span_days']} hari "
        f"({ds['missing_calendar_days']} hari hilang)."
    )

    if not hist["is_complete"]:
        st.warning(comp["incomplete_warning"])

    h_col1, h_col2, h_col3, h_col4, h_col5 = st.columns(5)
    h_col1.metric(
        "Rata-rata Beban Historis",
        f"{_fmt_num(hist['avg_load'], 3)} {h_unit}",
    )
    h_col2.metric(
        "Beban Historis Maksimum",
        f"{_fmt_num(hist['max_load'], 3)} {h_unit}",
        delta=f"Tanggal: {_fmt_date(hist['max_date'])}",
        delta_color="off",
    )
    h_col3.metric(
        "Beban Historis Minimum",
        f"{_fmt_num(hist['min_load'], 3)} {h_unit}",
        delta=f"Tanggal: {_fmt_date(hist['min_date'])}",
        delta_color="off",
    )
    h_col4.metric(
        "Total Energi Historis (Teramati)",
        f"{_fmt_num(hist['total_energy_kwh'], 3)} {hist['energy_unit']}",
    )
    h_col5.metric(
        "Observasi Tersedia",
        f"{hist['available_days']} / {hist['expected_days']} hari",
        delta=hist["coverage_status"],
        delta_color="normal" if hist["is_complete"] else "inverse",
    )

    st.divider()

    # 3. Perbandingan Historis vs Peramalan
    st.subheader("Perbandingan Historis vs. Peramalan")
    st.caption(
        "Perbandingan ini mengontraskan konsumsi historis teramati dengan prediksi beban model LSTM. "
        "Nilai peramalan merupakan hasil prediksi model, bukan konsumsi terukur aktual."
    )

    c_col1, c_col2, c_col3, c_col4, c_col5 = st.columns(5)
    c_col1.metric("Rata-rata Historis", f"{_fmt_num(comp['historical_avg'], 3)} {comp['unit']}")
    c_col2.metric("Rata-rata Peramalan (Prediksi)", f"{_fmt_num(comp['forecast_avg'], 3)} {comp['unit']}")
    diff_str = (
        f"{comp['difference']:+.3f} {comp['unit']}"
        if comp["difference"] is not None
        else "Tidak Tersedia"
    )
    c_col3.metric("Selisih Absolut", diff_str)

    if comp["percentage_change_valid"]:
        pct_str = f"{comp['percentage_change']:+.2f}%"
        pct_delta = (
            "Periode lengkap"
            if comp["is_complete"]
            else f"Parsial ({comp['available_days']}/{comp['expected_days']} hari)"
        )
    else:
        pct_str = "Tidak Tersedia"
        pct_delta = comp["percentage_change_note"] or "Tidak terdefinisi"
    c_col4.metric("Persentase Perubahan", pct_str, delta=pct_delta, delta_color="off")
    c_col5.metric(
        "Cakupan Historis",
        f"{comp['available_days']} / {comp['expected_days']} hari",
        delta=f"{comp['coverage_pct']:.1f}% ({comp['coverage_status']})",
        delta_color="normal" if comp["is_complete"] else "inverse",
    )

    st.plotly_chart(create_comparison_chart(report), width="stretch")

    st.divider()

    # 4. Metrik Evaluasi Model
    st.subheader("Metrik Evaluasi Model")
    if ev["available"]:
        e_col1, e_col2, e_col3, e_col4 = st.columns(4)
        e_col1.metric("RMSE", f"{_fmt_num(ev['rmse'], 3)} {ev['unit']}")
        e_col2.metric("MAE", f"{_fmt_num(ev['mae'], 3)} {ev['unit']}")
        e_col3.metric("Jumlah Sampel Evaluasi", f"{ev['sample_count']} hari")
        e_col4.metric(
            "Periode Evaluasi",
            f"{_fmt_date(ev['eval_start_date'])} s/d {_fmt_date(ev['eval_end_date'])}",
        )
        st.caption(f"Metode Evaluasi: {ev['method']}")
    else:
        st.warning("Metrik evaluasi model tidak tersedia untuk dataset/model yang aktif.")
    st.info(ev["disclaimer"])

    st.divider()

    # 5. Tabel Rincian Harian
    st.subheader("Tabel Rincian Harian")
    table_col1, table_col2 = st.columns(2)

    with table_col1:
        st.markdown("**Tabel Rincian Harian Historis**")
        hist_display = report["historical_daily"].copy()
        hist_display["date"] = hist_display["date"].map(_fmt_date)
        hist_display = hist_display.rename(
            columns={
                "date": "Tanggal",
                "actual_value": f"Beban Aktual ({h_unit})",
                "availability_status": "Status Ketersediaan",
                "derived_daily_energy_kwh": "Energi Turunan (kWh)",
            }
        )
        hist_cols = [
            "Tanggal",
            f"Beban Aktual ({h_unit})",
            "Status Ketersediaan",
            "Energi Turunan (kWh)",
        ]
        st.dataframe(
            hist_display[hist_cols].style.format(
                {
                    f"Beban Aktual ({h_unit})": "{:.3f}",
                    "Energi Turunan (kWh)": "{:.3f}",
                },
                na_rep="Tidak Tersedia",
            ),
            width="stretch",
            hide_index=True,
        )

    with table_col2:
        st.markdown("**Tabel Rincian Harian Peramalan (Hanya Tanggal Terpilih)**")
        fc_display = report["forecast_daily"].copy()
        fc_display["date"] = fc_display["date"].map(_fmt_date)
        fc_display = fc_display.rename(
            columns={
                "date": "Tanggal",
                "predicted_value": f"Prediksi Beban ({c_unit})",
                "range_label": "Rentang Terpilih",
                "derived_daily_energy_kwh": "Energi Turunan (kWh)",
            }
        )
        fc_cols = [
            "Tanggal",
            f"Prediksi Beban ({c_unit})",
            "Rentang Terpilih",
            "Energi Turunan (kWh)",
        ]
        st.dataframe(
            fc_display[fc_cols].style.format(
                {
                    f"Prediksi Beban ({c_unit})": "{:.3f}",
                    "Energi Turunan (kWh)": "{:.3f}",
                },
                na_rep="Tidak Tersedia",
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Catatan Kualitas Data & Keterbatasan"):
        for note in report["notes"]:
            st.markdown(f"- {note}")
