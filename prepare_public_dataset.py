"""Unduh UCI Household Power dan susun rerata daya aktif listrik harian."""

import io
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd


DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = PROJECT_DIR / "dataset" / "beban_listrik_asli.csv"
SAMPLES_PER_DAY = 24 * 60
MINIMUM_DAILY_COVERAGE = 0.95


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily_chunks = []

    with tempfile.TemporaryFile() as archive_file:
        with urlopen(DATASET_URL, timeout=90) as response:
            shutil.copyfileobj(response, archive_file)
        archive_file.seek(0)

        with zipfile.ZipFile(archive_file) as archive:
            source_name = next(
                (
                    name
                    for name in archive.namelist()
                    if name.lower().endswith("household_power_consumption.txt")
                ),
                None,
            )
            if source_name is None:
                raise FileNotFoundError("Arsip UCI tidak berisi berkas pengukuran daya.")

            with io.TextIOWrapper(
                archive.open(source_name), encoding="utf-8"
            ) as text_file:
                for chunk in pd.read_csv(
                    text_file,
                    sep=";",
                    usecols=["Date", "Global_active_power"],
                    na_values=["?"],
                    chunksize=100_000,
                ):
                    chunk["Date"] = pd.to_datetime(
                        chunk["Date"], format="%d/%m/%Y", errors="coerce"
                    )
                    chunk["Global_active_power"] = pd.to_numeric(
                        chunk["Global_active_power"], errors="coerce"
                    )
                    chunk = chunk.dropna(subset=["Date", "Global_active_power"])
                    daily_chunks.append(
                        chunk.groupby("Date")["Global_active_power"]
                        .agg(["sum", "count"])
                    )

    if not daily_chunks:
        raise ValueError("Dataset UCI tidak memiliki pengukuran daya yang dapat digunakan.")

    daily = (
        pd.concat(daily_chunks)
        .groupby(level=0)
        .sum()
        .sort_index()
    )
    daily["coverage_pct"] = daily["count"] / SAMPLES_PER_DAY * 100
    daily["load_kw"] = daily["sum"] / daily["count"]
    daily = daily.loc[daily["count"] >= SAMPLES_PER_DAY * MINIMUM_DAILY_COVERAGE]
    result = daily[["load_kw", "count", "coverage_pct"]].rename(
        columns={"count": "sample_count"}
    )
    result.index.name = "datetime"
    result = result.reset_index()

    if result.empty or result.isna().any().any():
        raise ValueError("Dataset harian kosong atau memiliki nilai yang hilang.")
    if not np.isfinite(result[["load_kw", "sample_count", "coverage_pct"]].to_numpy()).all():
        raise ValueError("Dataset harian memuat nilai non-finite.")
    if (result["sample_count"] < SAMPLES_PER_DAY * MINIMUM_DAILY_COVERAGE).any():
        raise ValueError("Terdapat hari dengan cakupan pengukuran di bawah 95%.")

    result.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d", float_format="%.6f")
    print(f"Sumber: {DATASET_URL}")
    print(f"Berkas keluaran: {OUTPUT_PATH}")
    print(f"Jumlah hari valid: {len(result)}")
    print(f"Rentang tanggal: {result['datetime'].min()} hingga {result['datetime'].max()}")
    print(f"Cakupan minimum: {result['coverage_pct'].min():.2f}%")
    print(f"Nilai kosong: {int(result.isna().sum().sum())}")


if __name__ == "__main__":
    main()
