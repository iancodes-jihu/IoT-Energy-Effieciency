"""Menyusun deret harian beban listrik dari berkas data mentah."""

from glob import glob
from pathlib import Path

import pandas as pd


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    block_pattern = project_dir / "dataset" / "daily_dataset" / "daily_dataset" / "*.csv"
    block_files = sorted(glob(str(block_pattern)))
    if not block_files:
        raise FileNotFoundError(f"Tidak ada berkas data yang cocok dengan {block_pattern}")

    frames = [
        pd.read_csv(path, usecols=["day", "energy_sum"])
        for path in block_files
    ]
    energy = pd.concat(frames, ignore_index=True)
    energy["record_count"] = 1
    daily = (
        energy.groupby("day", as_index=False)
        .agg(
            total_beban=("energy_sum", "sum"),
            jumlah_catatan=("record_count", "sum"),
        )
    )
    daily["avg_energy"] = daily["total_beban"] / daily["jumlah_catatan"]
    daily["day"] = pd.to_datetime(daily["day"], errors="raise")
    daily = daily[["day", "avg_energy"]].dropna().sort_values("day")

    output_dir = project_dir / "temp_files"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "weather_energy.csv"
    daily.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    print(f"Berhasil menyimpan {len(daily)} hari data ke {output_path}")


if __name__ == "__main__":
    main()
