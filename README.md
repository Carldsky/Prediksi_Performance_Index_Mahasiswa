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
pip install -r requirements.txt jupyter
jupyter notebook
```

Buka `main.ipynb` (Milestone 1) atau `milestone3_feature_engineering.ipynb` (Milestone 3), lalu pilih **Run All**. Notebook harus dibuka dari folder yang sama dengan `Student_Performance.csv`. Notebook Milestone 3 membaca `outputs/tabel_hasil_eksperimen.csv`, jadi `main.ipynb` sebaiknya dijalankan lebih dulu (file tersebut sudah disertakan di repository).

**Google Colab**

Unggah notebook dan `Student_Performance.csv` ke folder `/content`, lalu pilih **Runtime → Run all**.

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

# Milestone 3 – Feature Analysis, Feature Engineering, dan Feature Selection

Notebook: `milestone3_feature_engineering.ipynb` · Hasil: `outputs/milestone3/`

Data latih, pembagian data (`random_state = 42`), dan model kandidat sama dengan Milestone 1. Data uji **tidak dipakai** di Milestone 3 dan disimpan untuk evaluasi final.

## Desain eksperimen

| Eksperimen | Set fitur | Jumlah fitur |
|---|---|---|
| A – Original | 5 fitur asli | 5 |
| B – Engineered | Fitur asli + Hours_x_PrevScores, Papers_per_Hour, Hours_Squared, PrevScores_Squared | 9 |
| C – Selected | Fitur asli → correlation-based selection | 2 |
| D – Engineered + Selected | Fitur B → correlation-based selection | 4 |

- Model: Linear Regression, Ridge, KNN, Random Forest, Gradient Boosting (parameter sama dengan Milestone 1)
- Validasi: RepeatedKFold 5-fold × 5 ulangan pada data latih, fold sama untuk semua eksperimen
- Metrik: RMSE (utama), MAE, R², jumlah fitur, waktu latih; uji berpasangan *corrected resampled t-test*
- Feature engineering dan feature selection berada di dalam `Pipeline` (tanpa data leakage)

## Hasil utama (RMSE validasi silang)

| Model | A | B | C | D |
|---|---|---|---|---|
| Linear Regression | **2,0370** | 2,0382 | 2,2098 | 2,1773 |
| Ridge | **2,0370** | 2,0383 | 2,2098 | 2,1773 |
| KNN | 3,0030 | 2,7234 | **2,3798** | 2,4882 |
| Random Forest | 2,3511 | **2,3294** | 2,4168 | 2,4840 |
| Gradient Boosting | **2,1139** | 2,1493 | 2,2632 | 2,2422 |

Keputusan: fitur asli (A) + Linear Regression dibawa ke tahap berikutnya.

## Pemetaan laporan Milestone 3 ke notebook dan artefak

| Bagian laporan | Bagian notebook | Artefak di `outputs/milestone3/` |
|---|---|---|
| 1–2. Overview & review eksperimen sebelumnya | M3-1 | `01_review_milestone1.csv` |
| 3. Dataset & karakteristik fitur | M3-2a | `02_profil_fitur.csv`, `figures/01_distribusi_fitur.png` |
| 4. Feature analysis | M3-2b, M3-2c | `03_relevansi_fitur.csv`, `04_masalah_fitur.csv`, `figures/02_relevansi_fitur.png` |
| 5. Feature engineering (sebelum/sesudah) | M3-3 | `05_dokumentasi_feature_engineering.csv`, `figures/03_korelasi_fitur_engineering.png` |
| 6. Feature selection | M3-4, M3-4b | `06_hasil_feature_selection.csv`, `07_kurva_selectkbest.csv`, `figures/04_kurva_selectkbest.png` |
| 7–8. Desain & eksperimen perbandingan | M3-5, M3-5b | `08_hasil_eksperimen_ABCD.csv`, `08b_rmse_per_fold.csv`, `09_uji_berpasangan_vs_A.csv`, `figures/05`–`06` |
| 9–10. Hasil & keputusan | M3-6 | `10_set_fitur_terbaik_per_model.csv` |
| Catatan eksperimen | M3-6 | `11_log_eksperimen_m3.csv`, `versi_lingkungan.txt` |
