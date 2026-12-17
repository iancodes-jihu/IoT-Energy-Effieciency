"""Ekspor laporan konsumsi listrik ke format CSV dan PDF dalam memori."""

from __future__ import annotations

from io import BytesIO
import textwrap
from typing import Any

import pandas as pd

try:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    _HAS_FPDF = True
except ImportError:  # pragma: no cover - exercised when fpdf2 is absent
    FPDF = None  # type: ignore[assignment]
    XPos = None  # type: ignore[assignment]
    YPos = None  # type: ignore[assignment]
    _HAS_FPDF = False


def _format_num(value: float | None, decimals: int = 3) -> str:
    if value is None or pd.isna(value):
        return "Tidak Tersedia"
    return f"{float(value):.{decimals}f}"


def _format_date(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Tidak Tersedia"
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _pdf_text(text: Any) -> str:
    """Menormalisasi teks agar aman untuk font Latin-1 bawaan fpdf2."""
    raw = str(text)
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2192": "->",
        "\u00d7": "x",
        "\u2022": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for src, dst in replacements.items():
        raw = raw.replace(src, dst)
    return raw.encode("latin-1", errors="replace").decode("latin-1")


def export_forecast_daily_csv(report: dict[str, Any]) -> bytes:
    """Mengekspor tabel peramalan harian (hanya tanggal terpilih) ke CSV UTF-8."""
    df = report["forecast_daily"].copy()
    export_df = pd.DataFrame(
        {
            "date": df["date"].map(_format_date),
            "predicted_value": df["predicted_value"],
            "unit": df["unit"],
            "range_id": df["range_id"],
            "range_label": df["range_label"],
            "derived_daily_energy_kwh": df["derived_daily_energy_kwh"],
        }
    )
    return export_df.to_csv(index=False, na_rep="").encode("utf-8")


def export_historical_daily_csv(report: dict[str, Any]) -> bytes:
    """Mengekspor tabel historis harian berbasis tanggal kalender ke CSV UTF-8."""
    df = report["historical_daily"].copy()
    export_df = pd.DataFrame(
        {
            "date": df["date"].map(_format_date),
            "actual_value": df["actual_value"],
            "availability_status": df["availability_status"],
            "unit": df["unit"],
            "derived_daily_energy_kwh": df["derived_daily_energy_kwh"],
        }
    )
    return export_df.to_csv(index=False, na_rep="").encode("utf-8")


def export_forecast_summary_csv(report: dict[str, Any]) -> bytes:
    """Mengekspor ringkasan rentang, gabungan, historis, perbandingan, dan evaluasi ke CSV."""
    rows: list[dict[str, Any]] = []

    def add_row(
        section: str,
        scope: str,
        metric: str,
        value: Any,
        unit: str = "",
        notes: str = "",
    ) -> None:
        clean_value = "" if value is None or (isinstance(value, float) and pd.isna(value)) else value
        rows.append(
            {
                "section": section,
                "scope": scope,
                "metric": metric,
                "value": clean_value,
                "unit": unit,
                "notes": notes,
            }
        )

    ds = report["dataset_info"]
    add_row("dataset_info", "Dataset", "source_label", ds["source_label"])
    add_row("dataset_info", "Dataset", "source_column", ds["source_column"])
    add_row("dataset_info", "Dataset", "target_unit", ds["unit"])
    add_row("dataset_info", "Dataset", "observed_days", ds["observed_days"], "hari")
    add_row("dataset_info", "Dataset", "calendar_span_days", ds["calendar_span_days"], "hari")
    add_row("dataset_info", "Dataset", "missing_calendar_days", ds["missing_calendar_days"], "hari")
    add_row("dataset_info", "Dataset", "date_start", _format_date(ds["start_date"]))
    add_row("dataset_info", "Dataset", "date_end", _format_date(ds["end_date"]))

    for rng in report["range_summaries"]:
        scope = rng["range_label"]
        load_unit = rng["load_unit"]
        add_row("range_summary", scope, "selected_days", rng["selected_days"], "hari")
        add_row("range_summary", scope, "total_energy", rng["total_energy_kwh"], rng["energy_unit"])
        add_row("range_summary", scope, "average_daily_load", rng["avg_load"], load_unit)
        add_row("range_summary", scope, "maximum_load", rng["max_load"], load_unit)
        add_row("range_summary", scope, "maximum_load_date", _format_date(rng["max_date"]))
        add_row("range_summary", scope, "minimum_load", rng["min_load"], load_unit)
        add_row("range_summary", scope, "minimum_load_date", _format_date(rng["min_date"]))

    comb = report["combined_forecast"]
    c_unit = comb["load_unit"]
    add_row("combined_forecast", "Semua Tanggal Terpilih", "mode", comb["mode"])
    add_row("combined_forecast", "Semua Tanggal Terpilih", "selected_days", comb["selected_days"], "hari")
    add_row("combined_forecast", "Semua Tanggal Terpilih", "selected_ranges_count", comb["range_count"], "rentang")
    add_row("combined_forecast", "Semua Tanggal Terpilih", "internal_recursive_steps", comb["internal_steps"], "hari")
    add_row("combined_forecast", "Semua Tanggal Terpilih", "total_energy", comb["total_energy_kwh"], comb["energy_unit"], comb["energy_derivation_note"])
    add_row("combined_forecast", "Semua Tanggal Terpilih", "average_daily_load", comb["avg_load"], c_unit)
    add_row("combined_forecast", "Semua Tanggal Terpilih", "maximum_load", comb["max_load"], c_unit)
    add_row("combined_forecast", "Semua Tanggal Terpilih", "maximum_load_date", _format_date(comb["max_date"]))
    add_row("combined_forecast", "Semua Tanggal Terpilih", "minimum_load", comb["min_load"], c_unit)
    add_row("combined_forecast", "Semua Tanggal Terpilih", "minimum_load_date", _format_date(comb["min_date"]))

    hist = report["historical_summary"]
    h_unit = hist["load_unit"]
    h_scope = f"{_format_date(hist['start_date'])} s/d {_format_date(hist['end_date'])}"
    add_row("historical_summary", h_scope, "expected_calendar_days", hist["expected_days"], "hari")
    add_row("historical_summary", h_scope, "available_observations", hist["available_days"], "hari")
    add_row("historical_summary", h_scope, "missing_calendar_days", hist["missing_days"], "hari")
    add_row("historical_summary", h_scope, "coverage_pct", hist["coverage_pct"], "%", hist["coverage_status"])
    add_row("historical_summary", h_scope, "total_energy_observed", hist["total_energy_kwh"], hist["energy_unit"])
    add_row("historical_summary", h_scope, "average_daily_load", hist["avg_load"], h_unit)
    add_row("historical_summary", h_scope, "maximum_load", hist["max_load"], h_unit)
    add_row("historical_summary", h_scope, "maximum_load_date", _format_date(hist["max_date"]))
    add_row("historical_summary", h_scope, "minimum_load", hist["min_load"], h_unit)
    add_row("historical_summary", h_scope, "minimum_load_date", _format_date(hist["min_date"]))

    comp = report["comparison"]
    comp_note = comp["incomplete_warning"] or "Cakupan historis lengkap."
    add_row("comparison", "Historis vs Peramalan", "historical_average", comp["historical_avg"], comp["unit"], comp_note)
    add_row("comparison", "Historis vs Peramalan", "forecast_average", comp["forecast_avg"], comp["unit"])
    add_row("comparison", "Historis vs Peramalan", "absolute_difference", comp["difference"], comp["unit"], comp_note)
    add_row(
        "comparison",
        "Historis vs Peramalan",
        "percentage_change",
        comp["percentage_change"] if comp["percentage_change_valid"] else None,
        "%",
        comp["percentage_change_note"] or comp_note,
    )
    add_row("comparison", "Historis vs Peramalan", "historical_coverage_status", comp["coverage_status"])

    ev = report["evaluation"]
    if ev["available"]:
        ev_period = f"{_format_date(ev['eval_start_date'])} s/d {_format_date(ev['eval_end_date'])}"
        add_row("model_evaluation", "Uji Holdout", "rmse", ev["rmse"], ev["unit"], ev["disclaimer"])
        add_row("model_evaluation", "Uji Holdout", "mae", ev["mae"], ev["unit"], ev["disclaimer"])
        add_row("model_evaluation", "Uji Holdout", "evaluation_samples", ev["sample_count"], "hari")
        add_row("model_evaluation", "Uji Holdout", "evaluation_period", ev_period)
        add_row("model_evaluation", "Uji Holdout", "evaluation_method", ev["method"])
    else:
        add_row("model_evaluation", "Uji Holdout", "status", "Tidak Tersedia", "", ev["disclaimer"])

    return pd.DataFrame(rows).to_csv(index=False, na_rep="").encode("utf-8")


if _HAS_FPDF:

    class _ReportPDF(FPDF):
        """Template PDF dengan header dan footer nomor halaman."""

        def header(self) -> None:
            if self.page_no() == 1:
                return
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(
                0,
                6,
                _pdf_text("Prediksi Efisiensi Energi IoT - Laporan Konsumsi & Peramalan Listrik"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
                align="R",
            )
            self.ln(1)

        def footer(self) -> None:
            self.set_y(-14)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(
                0,
                8,
                _pdf_text(f"Halaman {self.page_no()}/{{nb}} | Laporan Peramalan Beban Listrik LSTM"),
                align="C",
            )

        def section_title(self, title: str) -> None:
            self.ln(3)
            self.set_fill_color(16, 185, 129)
            self.set_text_color(11, 17, 32)
            self.set_font("Helvetica", "B", 11)
            self.cell(
                0,
                8,
                _pdf_text(f"  {title}"),
                fill=True,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            self.set_text_color(15, 23, 42)
            self.ln(2)

        def add_kv_rows(self, pairs: list[tuple[str, str]]) -> None:
            self.set_font("Helvetica", "", 9.5)
            for label, value in pairs:
                self.set_font("Helvetica", "B", 9.5)
                self.cell(58, 6, _pdf_text(label), border=0)
                self.set_font("Helvetica", "", 9.5)
                self.multi_cell(
                    0,
                    6,
                    _pdf_text(value),
                    new_x=XPos.LMARGIN,
                    new_y=YPos.NEXT,
                )

        def add_data_table(
            self,
            headers: list[str],
            rows: list[list[str]],
            col_widths: list[float],
            alignments: list[str] | None = None,
        ) -> None:
            if not rows:
                self.set_font("Helvetica", "I", 9)
                self.cell(0, 6, _pdf_text("Tidak ada baris data tersedia."), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                return

            line_h = 6.0

            def render_header() -> None:
                self.set_fill_color(30, 41, 59)
                self.set_text_color(248, 250, 252)
                self.set_font("Helvetica", "B", 8.5)
                for idx, head in enumerate(headers):
                    align = alignments[idx] if alignments else "L"
                    self.cell(col_widths[idx], line_h + 1, _pdf_text(head), border=1, fill=True, align=align)
                self.ln()
                self.set_text_color(15, 23, 42)
                self.set_font("Helvetica", "", 8.5)

            render_header()
            for row_idx, row in enumerate(rows):
                if self.get_y() + line_h > self.h - 20:
                    self.add_page()
                    render_header()
                fill = row_idx % 2 == 1
                if fill:
                    self.set_fill_color(241, 245, 249)
                else:
                    self.set_fill_color(255, 255, 255)
                for col_idx, val in enumerate(row):
                    align = alignments[col_idx] if alignments else "L"
                    self.cell(col_widths[col_idx], line_h, _pdf_text(val), border=1, fill=True, align=align)
                self.ln()


def _export_report_pdf_fpdf(report: dict[str, Any]) -> bytes:
    """Menghasilkan laporan PDF menggunakan fpdf2."""
    pdf = _ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # 1 & 2: Title and generation timestamp
    pdf.set_fill_color(11, 17, 32)
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, _pdf_text(report["title"]), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(16, 185, 129)
    generated_str = report["generated_at"].strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(
        0,
        7,
        _pdf_text(f"Prediksi Beban Listrik (LSTM) | Dibuat pada: {generated_str}"),
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        align="C",
    )
    pdf.set_text_color(15, 23, 42)
    pdf.ln(3)

    # 3 & 4: Dataset Information and Historical Date Coverage
    ds = report["dataset_info"]
    pdf.section_title("1. Informasi Dataset & Cakupan Tanggal Historis")
    pdf.add_kv_rows(
        [
            ("Sumber Dataset:", str(ds["source_label"])),
            ("Kolom & Satuan Sumber:", f"{ds['source_column']} ({ds['unit']})"),
            ("Rentang Tanggal Dataset:", f"{_format_date(ds['start_date'])} s/d {_format_date(ds['end_date'])}"),
            (
                "Cakupan Dataset:",
                f"{ds['observed_days']} hari teramati / {ds['calendar_span_days']} hari kalender "
                f"({ds['missing_calendar_days']} hari hilang, {ds['coverage_pct']:.2f}%)",
            ),
        ]
    )

    # 5: Combined Forecast Summary
    comb = report["combined_forecast"]
    c_unit = comb["load_unit"]
    pdf.section_title("2. Ringkasan Peramalan Gabungan (Hanya Tanggal Terpilih)")
    pdf.add_kv_rows(
        [
            ("Mode Peramalan:", str(comb["mode"])),
            ("Periode Peramalan Terpilih:", f"{_format_date(comb['start_date'])} s/d {_format_date(comb['end_date'])}"),
            ("Jumlah Hari Terpilih:", f"{comb['selected_days']} hari dalam {comb['range_count']} rentang"),
            ("Langkah Rekursif Internal:", f"{comb['internal_steps']} langkah (tanggal tidak terpilih dikecualikan)"),
            ("Total Energi Teramalkan:", f"{_format_num(comb['total_energy_kwh'], 3)} {comb['energy_unit']}"),
            ("Rata-rata Beban Harian Prediksi:", f"{_format_num(comb['avg_load'], 3)} {c_unit}"),
            ("Beban Prediksi Maksimum:", f"{_format_num(comb['max_load'], 3)} {c_unit} pada {_format_date(comb['max_date'])}"),
            ("Beban Prediksi Minimum:", f"{_format_num(comb['min_load'], 3)} {c_unit} pada {_format_date(comb['min_date'])}"),
        ]
    )

    # 6: Individual Date-Range Summaries
    pdf.section_title("3. Ringkasan Per Rentang Tanggal Terpilih")
    range_headers = ["Rentang", "Hari", f"Rata2 ({c_unit})", f"Maks ({c_unit})", "Tgl Maks", f"Min ({c_unit})", "Tgl Min", "Energi (kWh)"]
    range_rows = [
        [
            f"R{rng['range_id']}: {_format_date(rng['start_date'])}..{_format_date(rng['end_date'])}",
            str(rng["selected_days"]),
            _format_num(rng["avg_load"], 3),
            _format_num(rng["max_load"], 3),
            _format_date(rng["max_date"]),
            _format_num(rng["min_load"], 3),
            _format_date(rng["min_date"]),
            _format_num(rng["total_energy_kwh"], 2),
        ]
        for rng in report["range_summaries"]
    ]
    pdf.add_data_table(
        range_headers,
        range_rows,
        [52, 12, 20, 20, 22, 20, 22, 22],
        ["L", "R", "R", "R", "C", "R", "C", "R"],
    )

    # 7: Historical Consumption Summary
    hist = report["historical_summary"]
    h_unit = hist["load_unit"]
    pdf.section_title("4. Ringkasan Konsumsi Historis (Periode Kalender Setara)")
    pdf.add_kv_rows(
        [
            ("Periode Kalender Pembanding:", f"{_format_date(hist['start_date'])} s/d {_format_date(hist['end_date'])} ({hist['expected_days']} hari kalender)"),
            (
                "Observasi Tersedia:",
                f"{hist['available_days']} dari {hist['expected_days']} hari "
                f"({hist['coverage_pct']:.1f}% - {hist['coverage_status']})",
            ),
            ("Total Energi Historis (Teramati):", f"{_format_num(hist['total_energy_kwh'], 3)} {hist['energy_unit']}"),
            ("Rata-rata Beban Harian Historis:", f"{_format_num(hist['avg_load'], 3)} {h_unit}"),
            ("Beban Historis Maksimum:", f"{_format_num(hist['max_load'], 3)} {h_unit} pada {_format_date(hist['max_date'])}"),
            ("Beban Historis Minimum:", f"{_format_num(hist['min_load'], 3)} {h_unit} pada {_format_date(hist['min_date'])}"),
        ]
    )

    # 8: Historical vs Forecast Comparison
    comp = report["comparison"]
    pdf.section_title("5. Perbandingan Historis vs. Peramalan")
    if comp["percentage_change_valid"]:
        pct_text = f"{comp['percentage_change']:+.2f}%"
        if not comp["is_complete"]:
            pct_text += " (Cakupan parsial - periode historis tidak lengkap)"
    else:
        pct_text = f"Tidak Tersedia ({comp['percentage_change_note']})"

    diff_text = (
        f"{comp['difference']:+.3f} {comp['unit']}"
        if comp["difference"] is not None
        else "Tidak Tersedia"
    )
    pdf.add_kv_rows(
        [
            ("Rata-rata Historis:", f"{_format_num(comp['historical_avg'], 3)} {comp['unit']}"),
            ("Rata-rata Peramalan (Prediksi):", f"{_format_num(comp['forecast_avg'], 3)} {comp['unit']}"),
            ("Selisih Absolut (Prediksi - Hist):", diff_text),
            ("Persentase Perubahan:", pct_text),
            ("Cakupan Perbandingan:", f"{comp['available_days']}/{comp['expected_days']} hari kalender ({comp['coverage_status']})"),
        ]
    )
    if comp["incomplete_warning"]:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(180, 83, 9)
        pdf.multi_cell(0, 5, _pdf_text(f"Peringatan: {comp['incomplete_warning']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(15, 23, 42)

    # 11: Model Evaluation Metrics
    ev = report["evaluation"]
    pdf.section_title("6. Metrik Evaluasi Model")
    if ev["available"]:
        pdf.add_kv_rows(
            [
                ("RMSE:", f"{_format_num(ev['rmse'], 3)} {ev['unit']}"),
                ("MAE:", f"{_format_num(ev['mae'], 3)} {ev['unit']}"),
                ("Jumlah Sampel Evaluasi:", f"{ev['sample_count']} hari"),
                ("Periode Evaluasi:", f"{_format_date(ev['eval_start_date'])} s/d {_format_date(ev['eval_end_date'])}"),
                ("Metode Evaluasi:", str(ev["method"])),
            ]
        )
    else:
        pdf.add_kv_rows([("Status Evaluasi:", "Tidak tersedia untuk dataset/model aktif.")])
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.multi_cell(0, 5, _pdf_text(f"Catatan: {ev['disclaimer']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # 9: Historical Daily Detail Table
    pdf.section_title("7. Tabel Rincian Harian Historis")
    hist_df = report["historical_daily"]
    hist_rows = [
        [
            _format_date(row["date"]),
            _format_num(row["actual_value"], 3) if pd.notna(row["actual_value"]) else "-",
            str(row["availability_status"]),
            _format_num(row["derived_daily_energy_kwh"], 3) if pd.notna(row["derived_daily_energy_kwh"]) else "-",
        ]
        for _, row in hist_df.iterrows()
    ]
    pdf.add_data_table(
        ["Tanggal", f"Beban Aktual ({h_unit})", "Status Ketersediaan", "Energi Turunan (kWh)"],
        hist_rows,
        [38, 46, 54, 52],
        ["C", "R", "C", "R"],
    )

    # 10: Forecast Daily Detail Table
    pdf.section_title("8. Tabel Rincian Harian Peramalan (Hanya Tanggal Terpilih)")
    fc_df = report["forecast_daily"]
    fc_rows = [
        [
            _format_date(row["date"]),
            _format_num(row["predicted_value"], 3),
            str(row["range_label"]),
            _format_num(row["derived_daily_energy_kwh"], 3),
        ]
        for _, row in fc_df.iterrows()
    ]
    pdf.add_data_table(
        ["Tanggal", f"Prediksi ({c_unit})", "Rentang Terpilih", "Energi Turunan (kWh)"],
        fc_rows,
        [32, 42, 74, 42],
        ["C", "R", "L", "R"],
    )

    # 12: Data-Quality Notes and Limitations
    pdf.section_title("9. Catatan Kualitas Data & Keterbatasan")
    pdf.set_font("Helvetica", "", 8.8)
    for note in report["notes"]:
        pdf.multi_cell(0, 5, _pdf_text(f"- {note}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

    buffer = BytesIO()
    buffer.write(bytes(pdf.output()))
    return buffer.getvalue()


def _pdf_escape(text: str) -> str:
    clean = _pdf_text(text)
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _StdlibPDFWriter:
    """Penulis PDF 1.4 murni pustaka standar Python (fallback tanpa fpdf2)."""

    PAGE_WIDTH = 595.0
    PAGE_HEIGHT = 842.0
    MARGIN_X = 40.0
    TOP_Y = 800.0
    BOTTOM_Y = 48.0

    def __init__(self) -> None:
        self.pages: list[list[str]] = []
        self.y = self.TOP_Y
        self._new_page()

    def _new_page(self) -> None:
        self.pages.append([])
        self.y = self.TOP_Y

    def _ensure_space(self, needed: float) -> None:
        if self.y - needed < self.BOTTOM_Y:
            self._new_page()

    def _cmd(self, statement: str) -> None:
        self.pages[-1].append(statement)

    def add_banner(self, title: str, subtitle: str) -> None:
        self._ensure_space(48.0)
        box_h = 40.0
        box_y = self.y - box_h
        w = self.PAGE_WIDTH - 2 * self.MARGIN_X
        self._cmd(f"0.043 0.067 0.125 rg {self.MARGIN_X:.1f} {box_y:.1f} {w:.1f} {box_h:.1f} re f")
        self._cmd(f"BT /F2 14 Tf 0.973 0.980 0.988 rg {self.MARGIN_X + 12:.1f} {box_y + 22:.1f} Td ({_pdf_escape(title)}) Tj ET")
        self._cmd(f"BT /F1 9 Tf 0.063 0.725 0.506 rg {self.MARGIN_X + 12:.1f} {box_y + 8:.1f} Td ({_pdf_escape(subtitle)}) Tj ET")
        self.y = box_y - 10.0

    def add_section(self, title: str) -> None:
        self._ensure_space(26.0)
        self.y -= 4.0
        bar_h = 16.0
        bar_y = self.y - bar_h
        w = self.PAGE_WIDTH - 2 * self.MARGIN_X
        self._cmd(f"0.063 0.725 0.506 rg {self.MARGIN_X:.1f} {bar_y:.1f} {w:.1f} {bar_h:.1f} re f")
        self._cmd(f"BT /F2 10 Tf 0.043 0.067 0.125 rg {self.MARGIN_X + 6:.1f} {bar_y + 4.5:.1f} Td ({_pdf_escape(title)}) Tj ET")
        self.y = bar_y - 8.0

    def add_line(self, text: str, bold: bool = False, size: float = 9.0, color: tuple[float, float, float] = (0.059, 0.090, 0.165)) -> None:
        font = "/F2" if bold else "/F1"
        max_chars = int(92 * (9.0 / size))
        wrapped = textwrap.wrap(text, width=max_chars) or [""]
        line_h = size + 3.5
        r, g, b = color
        for chunk in wrapped:
            self._ensure_space(line_h)
            self._cmd(f"BT {font} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg {self.MARGIN_X:.1f} {self.y - size:.1f} Td ({_pdf_escape(chunk)}) Tj ET")
            self.y -= line_h

    def add_kv(self, label: str, value: str) -> None:
        self.add_line(f"{label} {value}", bold=False, size=9.0)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[int]) -> None:
        def fmt_row(cells: list[str]) -> str:
            parts = []
            for idx, cell in enumerate(cells):
                w = col_widths[idx]
                txt = str(cell)
                if len(txt) > w:
                    txt = txt[: max(1, w - 2)] + ".."
                parts.append(txt.ljust(w))
            return " | ".join(parts)

        self.add_line(fmt_row(headers), bold=True, size=8.0)
        self.add_line("-" * min(105, sum(col_widths) + 3 * max(0, len(col_widths) - 1)), bold=False, size=8.0)
        for row in rows:
            self.add_line(fmt_row(row), bold=False, size=8.0)
        self.y -= 4.0

    def to_bytes(self) -> bytes:
        total_pages = len(self.pages)
        for idx, page_cmds in enumerate(self.pages, start=1):
            footer = f"Halaman {idx} dari {total_pages} | Prediksi Beban Listrik (LSTM)"
            page_cmds.append(
                f"BT /F1 8 Tf 0.392 0.455 0.545 rg {self.MARGIN_X:.1f} 24.0 Td ({_pdf_escape(footer)}) Tj ET"
            )

        objects: list[bytes] = []
        # 1: Catalog, 2: Pages, 3: Font F1, 4: Font F2
        page_obj_ids = [5 + 2 * i for i in range(total_pages)]
        kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {total_pages} >>".encode("ascii"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        for idx, page_cmds in enumerate(self.pages):
            page_id = 5 + 2 * idx
            content_id = page_id + 1
            stream_data = "\n".join(page_cmds).encode("latin-1", errors="replace")
            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {int(self.PAGE_WIDTH)} {int(self.PAGE_HEIGHT)}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
            content_obj = (
                f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
                + stream_data
                + b"\nendstream"
            )
            objects.append(page_dict)
            objects.append(content_obj)

        out = BytesIO()
        out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for obj_num, obj_body in enumerate(objects, start=1):
            offsets.append(out.tell())
            out.write(f"{obj_num} 0 obj\n".encode("ascii"))
            out.write(obj_body)
            out.write(b"\nendobj\n")

        xref_offset = out.tell()
        out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.write(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.write(f"{off:010d} 00000 n \n".encode("ascii"))
        out.write(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
        )
        return out.getvalue()


def _export_report_pdf_stdlib(report: dict[str, Any]) -> bytes:
    """Menghasilkan laporan PDF valid dalam memori tanpa dependensi eksternal."""
    writer = _StdlibPDFWriter()
    generated_str = report["generated_at"].strftime("%Y-%m-%d %H:%M:%S")
    writer.add_banner(
        report["title"],
        f"Prediksi Beban Listrik (LSTM) | Dibuat pada: {generated_str}",
    )

    ds = report["dataset_info"]
    writer.add_section("1. Informasi Dataset & Cakupan Tanggal Historis")
    writer.add_kv("Sumber Dataset:", str(ds["source_label"]))
    writer.add_kv("Kolom & Satuan Sumber:", f"{ds['source_column']} ({ds['unit']})")
    writer.add_kv("Rentang Tanggal Dataset:", f"{_format_date(ds['start_date'])} s/d {_format_date(ds['end_date'])}")
    writer.add_kv(
        "Cakupan Dataset:",
        f"{ds['observed_days']} hari teramati / {ds['calendar_span_days']} hari kalender "
        f"({ds['missing_calendar_days']} hari hilang, {ds['coverage_pct']:.2f}%)",
    )

    comb = report["combined_forecast"]
    c_unit = comb["load_unit"]
    writer.add_section("2. Ringkasan Peramalan Gabungan (Hanya Tanggal Terpilih)")
    writer.add_kv("Mode Peramalan:", str(comb["mode"]))
    writer.add_kv("Periode Terpilih:", f"{_format_date(comb['start_date'])} s/d {_format_date(comb['end_date'])}")
    writer.add_kv("Jumlah Hari / Rentang:", f"{comb['selected_days']} hari dalam {comb['range_count']} rentang")
    writer.add_kv("Langkah Rekursif Internal:", f"{comb['internal_steps']} langkah")
    writer.add_kv("Total Energi Teramalkan:", f"{_format_num(comb['total_energy_kwh'], 3)} {comb['energy_unit']}")
    writer.add_kv("Rata-rata Beban Harian Prediksi:", f"{_format_num(comb['avg_load'], 3)} {c_unit}")
    writer.add_kv("Beban Prediksi Maksimum:", f"{_format_num(comb['max_load'], 3)} {c_unit} pada {_format_date(comb['max_date'])}")
    writer.add_kv("Beban Prediksi Minimum:", f"{_format_num(comb['min_load'], 3)} {c_unit} pada {_format_date(comb['min_date'])}")

    writer.add_section("3. Ringkasan Per Rentang Tanggal Terpilih")
    range_rows = [
        [
            f"R{rng['range_id']} {_format_date(rng['start_date'])}..{_format_date(rng['end_date'])}",
            str(rng["selected_days"]),
            _format_num(rng["avg_load"], 3),
            _format_num(rng["max_load"], 3),
            _format_date(rng["max_date"]),
            _format_num(rng["min_load"], 3),
            _format_date(rng["min_date"]),
            _format_num(rng["total_energy_kwh"], 2),
        ]
        for rng in report["range_summaries"]
    ]
    writer.add_table(
        ["Rentang", "Hari", f"Rata({c_unit})", f"Maks({c_unit})", "Tgl Maks", f"Min({c_unit})", "Tgl Min", "kWh"],
        range_rows,
        [24, 4, 9, 9, 10, 9, 10, 9],
    )

    hist = report["historical_summary"]
    h_unit = hist["load_unit"]
    writer.add_section("4. Ringkasan Konsumsi Historis (Periode Kalender Setara)")
    writer.add_kv(
        "Periode Pembanding:",
        f"{_format_date(hist['start_date'])} s/d {_format_date(hist['end_date'])} ({hist['expected_days']} hari kalender)",
    )
    writer.add_kv(
        "Observasi Tersedia:",
        f"{hist['available_days']}/{hist['expected_days']} hari ({hist['coverage_pct']:.1f}% - {hist['coverage_status']})",
    )
    writer.add_kv("Total Energi Historis (Teramati):", f"{_format_num(hist['total_energy_kwh'], 3)} {hist['energy_unit']}")
    writer.add_kv("Rata-rata Beban Harian Historis:", f"{_format_num(hist['avg_load'], 3)} {h_unit}")
    writer.add_kv("Beban Historis Maksimum:", f"{_format_num(hist['max_load'], 3)} {h_unit} pada {_format_date(hist['max_date'])}")
    writer.add_kv("Beban Historis Minimum:", f"{_format_num(hist['min_load'], 3)} {h_unit} pada {_format_date(hist['min_date'])}")

    comp = report["comparison"]
    writer.add_section("5. Perbandingan Historis vs. Peramalan")
    if comp["percentage_change_valid"]:
        pct_text = f"{comp['percentage_change']:+.2f}%"
        if not comp["is_complete"]:
            pct_text += " (Cakupan parsial - periode historis tidak lengkap)"
    else:
        pct_text = f"Tidak Tersedia ({comp['percentage_change_note']})"
    diff_text = f"{comp['difference']:+.3f} {comp['unit']}" if comp["difference"] is not None else "Tidak Tersedia"
    writer.add_kv("Rata-rata Historis:", f"{_format_num(comp['historical_avg'], 3)} {comp['unit']}")
    writer.add_kv("Rata-rata Peramalan (Prediksi):", f"{_format_num(comp['forecast_avg'], 3)} {comp['unit']}")
    writer.add_kv("Selisih Absolut:", diff_text)
    writer.add_kv("Persentase Perubahan:", pct_text)
    writer.add_kv("Cakupan Perbandingan:", f"{comp['available_days']}/{comp['expected_days']} hari ({comp['coverage_status']})")
    if comp["incomplete_warning"]:
        writer.add_line(f"Peringatan: {comp['incomplete_warning']}", bold=True, size=8.5, color=(0.706, 0.325, 0.035))

    ev = report["evaluation"]
    writer.add_section("6. Metrik Evaluasi Model")
    if ev["available"]:
        writer.add_kv("RMSE:", f"{_format_num(ev['rmse'], 3)} {ev['unit']}")
        writer.add_kv("MAE:", f"{_format_num(ev['mae'], 3)} {ev['unit']}")
        writer.add_kv("Jumlah Sampel Evaluasi:", f"{ev['sample_count']} hari")
        writer.add_kv("Periode Evaluasi:", f"{_format_date(ev['eval_start_date'])} s/d {_format_date(ev['eval_end_date'])}")
        writer.add_kv("Metode Evaluasi:", str(ev["method"]))
    else:
        writer.add_kv("Status Evaluasi:", "Tidak tersedia untuk dataset/model aktif.")
    writer.add_line(f"Catatan: {ev['disclaimer']}", bold=False, size=8.5)

    writer.add_section("7. Tabel Rincian Harian Historis")
    hist_rows = [
        [
            _format_date(row["date"]),
            _format_num(row["actual_value"], 3) if pd.notna(row["actual_value"]) else "-",
            str(row["availability_status"]),
            _format_num(row["derived_daily_energy_kwh"], 3) if pd.notna(row["derived_daily_energy_kwh"]) else "-",
        ]
        for _, row in report["historical_daily"].iterrows()
    ]
    writer.add_table(
        ["Tanggal", f"Aktual ({h_unit})", "Status", "Energi (kWh)"],
        hist_rows,
        [12, 16, 16, 16],
    )

    writer.add_section("8. Tabel Rincian Harian Peramalan (Hanya Tanggal Terpilih)")
    fc_rows = [
        [
            _format_date(row["date"]),
            _format_num(row["predicted_value"], 3),
            str(row["range_label"]),
            _format_num(row["derived_daily_energy_kwh"], 3),
        ]
        for _, row in report["forecast_daily"].iterrows()
    ]
    writer.add_table(
        ["Tanggal", f"Prediksi ({c_unit})", "Rentang Terpilih", "Energi (kWh)"],
        fc_rows,
        [12, 16, 36, 16],
    )

    writer.add_section("9. Catatan Kualitas Data & Keterbatasan")
    for note in report["notes"]:
        writer.add_line(f"- {note}", bold=False, size=8.5)

    return writer.to_bytes()


def export_report_pdf(report: dict[str, Any]) -> bytes:
    """Menghasilkan laporan PDF lengkap dalam memori (BytesIO)."""
    if _HAS_FPDF:
        return _export_report_pdf_fpdf(report)
    return _export_report_pdf_stdlib(report)
