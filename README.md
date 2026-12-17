# Sistem Cerdas Prediksi Beban Listrik Menggunakan Long Short-Term Memory (LSTM)

## Identitas Proyek

- **Mata kuliah:** Sistem Cerdas
- **Semester:** 5
- **Program studi:** Teknik Komputer
- **Universitas:** Universitas Borneo Tarakan
- **Kelompok:** 6

## Tim Pengembang

- Muhammad Andrian Syukur
- Muthiya Riski Chahyani
- Muhammad Rizal
- Moh Ilham

## Deskripsi

Proyek ini mengembangkan sistem peramalan beban listrik harian menggunakan satu pendekatan pembelajaran deret waktu, yaitu **Long Short-Term Memory (LSTM)**. Dashboard menampilkan evaluasi pada data uji, grafik beban aktual dibandingkan prediksi LSTM, dan peramalan untuk beberapa hari mendatang.

## Alur dan Arsitektur

1. **Preprocessing:** pengukuran daya aktif per menit dari satu rumah diagregasi menjadi rerata beban harian.
2. **Normalisasi:** `MinMaxScaler` disesuaikan hanya pada data latih untuk mengubah rentang nilai beban.
3. **Sliding window:** tujuh nilai beban harian sebelumnya digunakan sebagai masukan untuk memprediksi nilai berikutnya.
4. **Model:** lapisan LSTM dengan 50 unit diikuti lapisan Dense satu keluaran. Parameter dapat diubah saat pelatihan.
5. **Evaluasi:** data kronologis dibagi menjadi 80% data latih dan 20% data uji. Performa dilaporkan menggunakan RMSE dan MAE dalam kW.
6. **Peramalan:** prediksi multi-hari dilakukan secara autoregresif, dengan keluaran sebelumnya menjadi bagian dari jendela berikutnya.

Dashboard memuat `lstm_inference.npz`, artefak inferensi NumPy yang mengemas bobot LSTM dan parameter normalisasi tanpa TensorFlow. Dataset bersih tersedia di `dataset/beban_listrik_asli.csv`.

## Struktur Proyek

```text
.
|-- streamlit_app.py        # Dashboard evaluasi dan peramalan
|-- prepare_public_dataset.py # Mengunduh dan membersihkan dataset publik UCI
|-- train_lstm.py           # Pelatihan lokal opsional dengan TensorFlow
|-- colab_train_lstm.py     # Pelatihan Colab dan ekspor model NumPy
|-- requirements.txt        # Dependensi proyek
|-- src/
|   `-- predictor.py        # Jendela waktu, evaluasi, dan inferensi LSTM
|-- dataset/
|   `-- beban_listrik_asli.csv # Dataset daya aktif harian bersih
`-- tests/
    `-- test_lstm_pipeline.py # Uji unit untuk pipeline
```

## Persiapan Lingkungan

Gunakan Python 3.11 atau lebih baru. Dari PowerShell pada direktori proyek, buat dan aktifkan lingkungan virtual:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Menyiapkan Data dan Model

Dataset yang telah dibersihkan disertakan pada `dataset/beban_listrik_asli.csv`. Untuk mengunduh ulang sumber asli dan membangun ulang dataset tersebut:

```powershell
python prepare_public_dataset.py
```

Dataset sumber adalah **Individual Household Electric Power Consumption** dari UCI Machine Learning Repository. Data aslinya berisi pengukuran daya aktif rumah tangga per menit dalam kW dan memiliki nilai hilang. Skrip mengabaikan pengukuran hilang, menghitung rerata daya harian, dan hanya menyimpan hari dengan sedikitnya 95% dari 1.440 pengukuran yang diharapkan. CSV keluaran berisi tanggal, beban dalam kW, jumlah sampel valid, serta persentase cakupan; tidak ada nilai kosong.

**Referensi data:** UCI Machine Learning Repository, [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

### Pelatihan di Google Colab

Unggah `dataset/beban_listrik_asli.csv` dan `colab_train_lstm.py` ke sesi Colab. Jalankan sel berikut:

```python
!python colab_train_lstm.py --data beban_listrik_asli.csv
from google.colab import files
files.download("lstm_inference.npz")
```

Salin `lstm_inference.npz` yang diunduh ke direktori utama proyek. Artefak tersebut dibuat dari dataset UCI harian, memakai sliding window tujuh hari, dan dapat digunakan aplikasi tanpa TensorFlow lokal.

### Pelatihan lokal opsional

Jika TensorFlow telah terpasang, pelatihan lokal berikut menghasilkan `lstm_model.keras` serta `scaler.pkl`:

```powershell
python -m pip install -r requirements-train.txt
python train_lstm.py
```

Parameter pelatihan dapat ditentukan melalui argumen:

```powershell
python train_lstm.py --time-steps 7 --units 50 --epochs 50 --batch-size 32
```

## Menjalankan Dashboard

```powershell
python -m streamlit run streamlit_app.py
```

Buka alamat yang ditampilkan Streamlit, biasanya `http://localhost:8501`. Dashboard menerima unggahan CSV lain yang memiliki kolom tanggal/waktu dan beban seperti `load_kw`, `load_mw`, atau `global_active_power`; data intrahari dirata-ratakan per tanggal.

## Metrik

- **RMSE (Root Mean Squared Error):** akar dari rata-rata kuadrat selisih beban aktual dan prediksi; lebih sensitif terhadap kesalahan besar.
- **MAE (Mean Absolute Error):** rata-rata nilai absolut selisih beban aktual dan prediksi.

Tema antarmuka menggunakan palet gelap **Midnight Emerald**, dengan aksen hijau emerald dan biru cyan.
