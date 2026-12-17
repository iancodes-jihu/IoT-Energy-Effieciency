"""Perhitungan ringkasan laporan konsumsi listrik, perbandingan historis, dan metadata evaluasi."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

HOURS_PER_DAY = 24.0


def derive_daily_energy_kwh(load_value: float, unit: str) -> float:
    """Mengonversi nilai beban harian ke energi harian (kWh) sesuai satuan sumber."""
    if unit == "kW":
        return float(load_value) * HOURS_PER_DAY
    if unit == "kWh":
        return float(load_value)
    raise ValueError(f"Satuan beban tidak didukung untuk konversi energi: {unit}")


def _to_date(value: date | datetime | pd.Timestamp | str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Format tanggal tidak valid: {value}")
    return parsed.date()


def format_range_label(range_id: int, start_date: date, end_date: date) -> str:
    """Membentuk label identifier rentang tanggal terpilih yang konsisten."""
    return f"Rentang {range_id} ({start_date.isoformat()} s/d {end_date.isoformat()})"


def _summarize_load_series(
    dates: Sequence[date],
    values: Sequence[float],
    unit: str,
) -> dict[str, Any]:
    """Menghitung metrik statistik dasar untuk deret nilai harian yang valid."""
    if len(dates) == 0 or len(values) == 0:
        return {
            "total_energy_kwh": None,
            "avg_load": None,
            "max_load": None,
            "max_date": None,
            "min_load": None,
            "min_date": None,
        }

    numeric = np.asarray(values, dtype=np.float64)
    max_idx = int(np.argmax(numeric))
    min_idx = int(np.argmin(numeric))
    energy_values = [derive_daily_energy_kwh(v, unit) for v in numeric]

    return {
        "total_energy_kwh": float(np.sum(energy_values)),
        "avg_load": float(np.mean(numeric)),
        "max_load": float(numeric[max_idx]),
        "max_date": dates[max_idx],
        "min_load": float(numeric[min_idx]),
        "min_date": dates[min_idx],
    }


def build_forecast_summary(
    forecast_df: pd.DataFrame,
    selected_ranges: Sequence[tuple[date, date]],
    unit: str,
    mode: str,
    internal_steps: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    """Menyusun ringkasan gabungan, ringkasan per rentang, dan tabel harian terpilih saja."""
    if forecast_df is None or forecast_df.empty:
        raise ValueError("Data peramalan kosong.")
    if not selected_ranges:
        raise ValueError("Rentang tanggal terpilih tidak boleh kosong.")

    value_col = f"Prediksi LSTM ({unit})"
    if value_col not in forecast_df.columns:
        raise ValueError(f"Kolom prediksi '{value_col}' tidak ditemukan.")

    normalized_ranges = sorted(
        [(_to_date(start), _to_date(end)) for start, end in selected_ranges],
        key=lambda pair: (pair[0], pair[1]),
    )

    date_to_range: dict[date, tuple[int, str, date, date]] = {}
    for idx, (start_d, end_d) in enumerate(normalized_ranges, start=1):
        label = format_range_label(idx, start_d, end_d)
        cursor = start_d
        while cursor <= end_d:
            date_to_range[cursor] = (idx, label, start_d, end_d)
            cursor += timedelta(days=1)

    working = forecast_df.copy()
    working["_date"] = pd.to_datetime(working["Tanggal"]).dt.date
    working = working[working["_date"].isin(date_to_range.keys())].copy()
    working = working.drop_duplicates(subset=["_date"], keep="first").sort_values("_date")

    if working.empty:
        raise ValueError("Tidak ada baris peramalan yang cocok dengan rentang terpilih.")

    working["range_id"] = working["_date"].map(lambda d: date_to_range[d][0])
    working["range_label"] = working["_date"].map(lambda d: date_to_range[d][1])
    working["predicted_value"] = pd.to_numeric(working[value_col], errors="raise").astype(float)
    working["unit"] = unit
    working["derived_daily_energy_kwh"] = working["predicted_value"].map(
        lambda v: derive_daily_energy_kwh(v, unit)
    )

    forecast_daily_df = working[
        [
            "_date",
            "predicted_value",
            "unit",
            "range_id",
            "range_label",
            "derived_daily_energy_kwh",
        ]
    ].rename(columns={"_date": "date"}).reset_index(drop=True)

    range_summaries: list[dict[str, Any]] = []
    for idx, (start_d, end_d) in enumerate(normalized_ranges, start=1):
        label = format_range_label(idx, start_d, end_d)
        sub = forecast_daily_df[forecast_daily_df["range_id"] == idx]
        stats = _summarize_load_series(
            sub["date"].tolist(),
            sub["predicted_value"].tolist(),
            unit,
        )
        range_summaries.append(
            {
                "range_id": idx,
                "range_label": label,
                "start_date": start_d,
                "end_date": end_d,
                "selected_days": int(len(sub)),
                "load_unit": unit,
                "energy_unit": "kWh",
                **stats,
            }
        )

    combined_stats = _summarize_load_series(
        forecast_daily_df["date"].tolist(),
        forecast_daily_df["predicted_value"].tolist(),
        unit,
    )
    combined_summary: dict[str, Any] = {
        "mode": mode,
        "selected_days": int(len(forecast_daily_df)),
        "range_count": len(normalized_ranges),
        "internal_steps": int(internal_steps) if internal_steps is not None else int(len(forecast_daily_df)),
        "start_date": forecast_daily_df["date"].iloc[0],
        "end_date": forecast_daily_df["date"].iloc[-1],
        "load_unit": unit,
        "energy_unit": "kWh",
        "unit_conversion_applied": unit == "kW",
        "energy_derivation_note": (
            "Energi harian (kWh) = Rata-rata daya harian (kW) x 24 jam."
            if unit == "kW"
            else "Target harian sudah menggunakan satuan energi (kWh)."
        ),
        **combined_stats,
    }
    return combined_summary, range_summaries, forecast_daily_df


def build_historical_summary(
    historical_df: pd.DataFrame,
    selected_days: int,
    unit: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Menyusun ringkasan historis berbasis tanggal kalender (tanpa interpolasi/fill)."""
    if historical_df is None or historical_df.empty:
        raise ValueError("Data historis kosong.")
    if selected_days < 1:
        raise ValueError("Jumlah hari perbandingan historis minimal 1.")

    hist = historical_df.copy()
    hist["_date"] = pd.to_datetime(hist["day"]).dt.date
    hist["_val"] = pd.to_numeric(hist["avg_energy"], errors="coerce")
    hist = hist.dropna(subset=["_date"]).sort_values("_date")

    observed_map: dict[date, float | None] = {}
    for d, v in zip(hist["_date"], hist["_val"]):
        observed_map[d] = float(v) if pd.notna(v) and np.isfinite(v) else None

    last_historical_date = max(observed_map.keys())
    end_date = last_historical_date
    start_date = end_date - timedelta(days=selected_days - 1)

    rows: list[dict[str, Any]] = []
    available_dates: list[date] = []
    available_values: list[float] = []

    cursor = start_date
    while cursor <= end_date:
        val = observed_map.get(cursor)
        if val is not None:
            status = "Tersedia"
            available_dates.append(cursor)
            available_values.append(val)
            energy_kwh = derive_daily_energy_kwh(val, unit)
        else:
            status = "Tidak Tersedia"
            energy_kwh = np.nan
        rows.append(
            {
                "date": cursor,
                "actual_value": val if val is not None else np.nan,
                "availability_status": status,
                "unit": unit,
                "derived_daily_energy_kwh": energy_kwh,
            }
        )
        cursor += timedelta(days=1)

    historical_daily_df = pd.DataFrame(rows)
    available_days = len(available_dates)
    missing_days = selected_days - available_days
    coverage_pct = (available_days / selected_days) * 100.0
    is_complete = missing_days == 0 and available_days == selected_days

    stats = _summarize_load_series(available_dates, available_values, unit)
    summary: dict[str, Any] = {
        "start_date": start_date,
        "end_date": end_date,
        "expected_days": int(selected_days),
        "available_days": int(available_days),
        "missing_days": int(missing_days),
        "coverage_pct": float(coverage_pct),
        "is_complete": bool(is_complete),
        "coverage_status": "Lengkap" if is_complete else "Tidak Lengkap",
        "load_unit": unit,
        "energy_unit": "kWh",
        **stats,
    }
    return summary, historical_daily_df


def build_comparison_summary(
    forecast_summary: dict[str, Any],
    historical_summary: dict[str, Any],
) -> dict[str, Any]:
    """Menghitung perbandingan rata-rata historis vs peramalan dengan penanganan nol/data hilang."""
    hist_avg = historical_summary.get("avg_load")
    fc_avg = forecast_summary.get("avg_load")
    is_complete = bool(historical_summary.get("is_complete", False))
    available_days = int(historical_summary.get("available_days", 0))
    expected_days = int(historical_summary.get("expected_days", 0))
    missing_days = int(historical_summary.get("missing_days", 0))
    coverage_pct = float(historical_summary.get("coverage_pct", 0.0))
    unit = str(forecast_summary.get("load_unit", "kW"))

    difference: float | None = None
    pct_change: float | None = None
    pct_valid = False
    pct_note: str | None = None

    if hist_avg is not None and fc_avg is not None:
        difference = float(fc_avg) - float(hist_avg)
        if abs(float(hist_avg)) > 1e-12:
            pct_change = (difference / float(hist_avg)) * 100.0
            pct_valid = True
        else:
            pct_note = "Rata-rata historis bernilai 0; persentase perubahan tidak terdefinisi."
    else:
        pct_note = "Rata-rata historis tidak tersedia; perbandingan tidak dapat dihitung."

    incomplete_warning: str | None = None
    if not is_complete:
        incomplete_warning = (
            f"Cakupan historis tidak lengkap: hanya {available_days} dari {expected_days} "
            f"hari kalender yang tersedia ({missing_days} hari hilang). Tanggal yang hilang "
            "tidak diinterpolasi atau diisi maju (forward-fill); hasil perbandingan hanya "
            "mencerminkan periode parsial."
        )

    return {
        "historical_avg": hist_avg,
        "forecast_avg": fc_avg,
        "difference": difference,
        "percentage_change": pct_change,
        "percentage_change_valid": pct_valid,
        "percentage_change_note": pct_note,
        "unit": unit,
        "expected_days": expected_days,
        "available_days": available_days,
        "missing_days": missing_days,
        "coverage_pct": coverage_pct,
        "is_complete": is_complete,
        "coverage_status": "Lengkap" if is_complete else "Tidak Lengkap",
        "incomplete_warning": incomplete_warning,
    }


def build_evaluation_metadata(
    metrics: dict[str, float] | None,
    evaluation_df: pd.DataFrame | None,
    time_steps: int | None,
    unit: str,
    train_ratio: float = 0.8,
) -> dict[str, Any]:
    """Mengambil metadata evaluasi model secara dinamis dari pipeline evaluasi."""
    disclaimer = (
        "RMSE dan MAE mengukur akurasi evaluasi 1 langkah ke depan (teacher-forced) pada "
        "data uji historis saja; metrik ini tidak mengukur akurasi peramalan rekursif "
        "multi-hari di masa mendatang."
    )
    if metrics is None or evaluation_df is None or evaluation_df.empty:
        return {
            "available": False,
            "rmse": None,
            "mae": None,
            "sample_count": None,
            "eval_start_date": None,
            "eval_end_date": None,
            "method": None,
            "time_steps": time_steps,
            "unit": unit,
            "disclaimer": disclaimer,
        }

    eval_dates = pd.to_datetime(evaluation_df["Tanggal"], errors="coerce").dropna()
    eval_start = eval_dates.min().date() if not eval_dates.empty else None
    eval_end = eval_dates.max().date() if not eval_dates.empty else None
    holdout_pct = int(round((1.0 - train_ratio) * 100))
    window_text = f"sliding window {time_steps} hari" if time_steps else "sliding window"

    return {
        "available": True,
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "sample_count": int(len(evaluation_df)),
        "eval_start_date": eval_start,
        "eval_end_date": eval_end,
        "method": f"Holdout kronologis {holdout_pct}% data akhir (evaluasi 1 langkah ke depan, {window_text})",
        "time_steps": time_steps,
        "unit": unit,
        "disclaimer": disclaimer,
    }


def compute_dataset_coverage_info(
    historical_df: pd.DataFrame,
    source_label: str,
    unit: str,
    source_column: str | None = None,
) -> dict[str, Any]:
    """Menghitung metadata cakupan kalender untuk keseluruhan dataset historis."""
    dates = pd.to_datetime(historical_df["day"], errors="coerce").dropna().dt.date
    if dates.empty:
        return {
            "source_label": source_label,
            "source_column": source_column or "tidak diketahui",
            "unit": unit,
            "observed_days": 0,
            "start_date": None,
            "end_date": None,
            "calendar_span_days": 0,
            "missing_calendar_days": 0,
            "coverage_pct": 0.0,
        }

    unique_dates = sorted(set(dates.tolist()))
    start_date = unique_dates[0]
    end_date = unique_dates[-1]
    span_days = (end_date - start_date).days + 1
    observed_days = len(unique_dates)
    missing_days = span_days - observed_days
    coverage_pct = (observed_days / span_days) * 100.0 if span_days > 0 else 0.0

    return {
        "source_label": source_label,
        "source_column": source_column or "tidak diketahui",
        "unit": unit,
        "observed_days": int(observed_days),
        "start_date": start_date,
        "end_date": end_date,
        "calendar_span_days": int(span_days),
        "missing_calendar_days": int(missing_days),
        "coverage_pct": float(coverage_pct),
    }


def build_data_quality_notes(
    dataset_info: dict[str, Any],
    combined_forecast: dict[str, Any],
    historical_summary: dict[str, Any],
    evaluation_meta: dict[str, Any],
) -> list[str]:
    """Menghasilkan catatan kualitas data, satuan, dan keterbatasan model."""
    unit = combined_forecast["load_unit"]
    notes: list[str] = []

    if unit == "kW":
        notes.append(
            "Verifikasi Satuan: Nilai beban harian menyatakan rata-rata daya aktif 24 jam (kW). "
            "Total konsumsi energi (kWh) diturunkan per hari sebagai Rata-rata Daya (kW) x 24 jam, "
            "bukan dengan menjumlahkan nilai kW secara langsung."
        )
    else:
        notes.append(
            "Verifikasi Satuan: Nilai harian sudah berupa energi listrik harian (kWh); "
            "total energi dihitung langsung dari penjumlahan nilai kWh harian."
        )

    if dataset_info.get("missing_calendar_days", 0) > 0:
        notes.append(
            f"Cakupan Kalender Dataset: Deret historis penuh mencakup {dataset_info['calendar_span_days']} "
            f"hari kalender ({dataset_info['start_date']} s/d {dataset_info['end_date']}) dengan "
            f"{dataset_info['observed_days']} hari teramati dan {dataset_info['missing_calendar_days']} hari kalender hilang. "
            "Pembentukan jendela LSTM menggunakan pengindeksan baris posisional."
        )

    if not historical_summary["is_complete"]:
        notes.append(
            f"Cakupan Perbandingan Historis: Hanya {historical_summary['available_days']} dari "
            f"{historical_summary['expected_days']} hari kalender pada jendela perbandingan "
            f"({historical_summary['start_date']} s/d {historical_summary['end_date']}) yang memiliki observasi. "
            "Tanggal yang hilang tetap dipertahankan tanpa interpolasi atau forward-filling."
        )
    else:
        notes.append(
            f"Cakupan Perbandingan Historis: Lengkap ({historical_summary['available_days']}/"
            f"{historical_summary['expected_days']} hari kalender teramati pada "
            f"{historical_summary['start_date']} s/d {historical_summary['end_date']})."
        )

    if combined_forecast["internal_steps"] > combined_forecast["selected_days"]:
        notes.append(
            f"Ekstraksi Multi-Rentang: Model LSTM menghitung {combined_forecast['internal_steps']} langkah "
            f"rekursif secara internal untuk menjaga kesinambungan sliding window, sementara statistik "
            f"dan tabel laporan hanya memuat {combined_forecast['selected_days']} hari yang dipilih pengguna."
        )

    notes.append(
        "Interpretasi Peramalan: Nilai peramalan adalah hasil prediksi autoregresif model, bukan "
        "konsumsi terukur aktual. Rekursi multi-langkah dapat mengakumulasi galat pada horizon panjang, "
        "dan model LSTM univariat ini belum menyertakan faktor cuaca, tarif, atau hari libur."
    )
    notes.append(evaluation_meta["disclaimer"])
    return notes


def build_full_report(
    forecast_df: pd.DataFrame,
    selected_ranges: Sequence[tuple[date, date]],
    historical_df: pd.DataFrame,
    unit: str,
    mode: str,
    evaluation_metrics: dict[str, float] | None,
    evaluation_df: pd.DataFrame | None,
    time_steps: int | None,
    source_label: str,
    source_column: str | None = None,
    internal_steps: int | None = None,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Membangun struktur laporan terpadu untuk UI, PDF, dan CSV."""
    timestamp = generated_at or datetime.now()
    combined_forecast, range_summaries, forecast_daily_df = build_forecast_summary(
        forecast_df=forecast_df,
        selected_ranges=selected_ranges,
        unit=unit,
        mode=mode,
        internal_steps=internal_steps,
    )
    historical_summary, historical_daily_df = build_historical_summary(
        historical_df=historical_df,
        selected_days=combined_forecast["selected_days"],
        unit=unit,
    )
    comparison = build_comparison_summary(combined_forecast, historical_summary)
    evaluation_meta = build_evaluation_metadata(
        metrics=evaluation_metrics,
        evaluation_df=evaluation_df,
        time_steps=time_steps,
        unit=unit,
    )
    dataset_info = compute_dataset_coverage_info(
        historical_df=historical_df,
        source_label=source_label,
        unit=unit,
        source_column=source_column,
    )
    notes = build_data_quality_notes(
        dataset_info=dataset_info,
        combined_forecast=combined_forecast,
        historical_summary=historical_summary,
        evaluation_meta=evaluation_meta,
    )

    return {
        "title": "Laporan Rekapitulasi & Peramalan Konsumsi Listrik",
        "generated_at": timestamp,
        "dataset_info": dataset_info,
        "combined_forecast": combined_forecast,
        "range_summaries": range_summaries,
        "historical_summary": historical_summary,
        "comparison": comparison,
        "evaluation": evaluation_meta,
        "historical_daily": historical_daily_df,
        "forecast_daily": forecast_daily_df,
        "notes": notes,
    }
