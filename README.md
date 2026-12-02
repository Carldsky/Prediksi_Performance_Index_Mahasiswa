## Project-ID : A04
## Nama Kelompok : Performa Mahasiswa
## Anggota :
### Edwin Valentino Tarigan 231111207
### Steven David Malau 231111408
### Eric Chandra 231110581

Rumusan Masalah : Capaian akademik biasanya baru diketahui setelah ujian, padahal pada saat itu sudah terlambat untuk memberi pendampingan. Data seperti jam belajar, nilai sebelumnya, jam tidur, dan jumlah latihan soal sebenarnya sudah tersedia lebih awal. Pertanyaannya adalah seberapa akurat data tersebut dapat dipakai untuk memperkirakan capaian akhir.

Tujuan Proyek : 
1.	Membangun model regresi yang galat prediksinya lebih kecil secara bermakna daripada baseline.
2.	Mengidentifikasi fitur yang paling berpengaruh terhadap Performance Index.
3.	Menyiapkan alur eksperimen yang dapat direproduksi sebagai dasar final project UAS.

# Milestone 1 (UTS) – Prediksi Performance Index Mahasiswa

Proyek regresi dengan classical machine learning untuk memprediksi **Performance Index** (skala 10–100) dari kebiasaan belajar mahasiswa.

## Dataset

- Nama: Student Performance (Multiple Linear Regression)
- Sumber: https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression
- File: `Student_Performance.csv` (10.000 baris, 6 kolom)
- Jika file tidak disertakan, unduh dari tautan di atas lalu letakkan di folder yang sama dengan `main.ipynb`.

## Struktur folder

```
Prediksi_Performance_Index_Mahasiswa/
├── main.ipynb                         # Milestone 1 (UTS): seluruh eksperimen (bagian 0–13)
├── milestone3_feature_engineering.ipynb  # Milestone 3: feature analysis, engineering, selection
├── Student_Performance.csv    # dataset
├── requirements.txt
├── README.md
└── outputs/                   # dibuat otomatis saat main.ipynb dijalankan
    ├── figures/               # 9 grafik EDA dan evaluasi
    ├── tabel_hasil_eksperimen.csv
    ├── log_eksperimen.csv
    ├── ... (CSV ringkasan lainnya)
    └── milestone3/            # hasil Milestone 3 (tabel 01–11 + 6 grafik)
```

## Cara menjalankan

**Jupyter / VS Code**

```bash
pip install -r requirements.txt
python main.py
```

Waktu eksekusi sekitar 30 detik untuk `main.ipynb` dan sekitar 4 menit untuk notebook Milestone 3. Seluruh hasil memakai `random_state = 42`, sehingga angka akan sama setiap kali dijalankan dengan versi library yang sama (lihat `outputs/versi_lingkungan.txt`).

## Pemetaan laporan ke kode dan artefak

| Bagian laporan | Bagian di `main.ipynb` | Artefak di `outputs/` |
|---|---|---|
| B. Dataset & data understanding | 1, 2 | `ringkasan_kualitas_data.csv`, `cek_rentang_nilai.csv` |
| C. EDA | 4 | `eda_*.csv`, `figures/01`–`06` |
| D. Preprocessing & pencegahan leakage | 2, 3, 5 | `info_pembagian_data.csv` |
| E. Feature engineering | 6 | baris E09–E11 di `tabel_hasil_eksperimen.csv` |
| F. Baseline & model kandidat | 7 | `tabel_hasil_eksperimen.csv` |
| G. Desain evaluasi | 3, 8, 9 | `hasil_validasi_silang.csv` |
| H. Hasil & analisis | 9, 10, 11 | `tabel_hasil_eksperimen.csv`, `ringkasan_residual.csv`, `koefisien_linear_regression.csv`, `permutation_importance.csv`, `figures/07`–`09` |
| I. Catatan eksperimen | 12 | `log_eksperimen.csv` |

## Daftar eksperimen

| ID | Model | Jenis |
|---|---|---|
| E01 | Dummy Regressor (mean) | Baseline |
| E02 | Linear Regression, hanya Previous Scores | Baseline |
| E03 | Linear Regression | Kandidat |
| E04 | Ridge Regression | Kandidat |
| E05 | KNN Regressor | Kandidat |
| E06 | Decision Tree | Kandidat |
| E07 | Random Forest | Kandidat |
| E08 | Gradient Boosting | Kandidat |
| E09 | Linear Regression + fitur interaksi & rasio | Feature engineering |
| E10 | Linear Regression + polinomial derajat 2 | Feature engineering |
| E11 | Random Forest + fitur interaksi & rasio | Feature engineering |
