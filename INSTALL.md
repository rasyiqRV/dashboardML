# Panduan Instalasi dan Menjalankan Dashboard

## Prasyarat

- Python 3.8 atau lebih tinggi
- pip (package installer untuk Python)
- Koneksi internet (untuk download dataset pertama kali)

## Langkah-langkah Instalasi

### 1. Verifikasi Python

Pastikan Python terinstall:
```bash
python3 --version
```

Output yang diharapkan: `Python 3.8.x` atau lebih tinggi

### 2. Buat Virtual Environment (Opsional tapi Disarankan)

```bash
cd /home/rasyiq/Documents/dashboardML
python3 -m venv venv
source venv/bin/activate  # Untuk Linux/Mac
# atau
venv\Scripts\activate  # Untuk Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Proses ini akan menginstall:
- numpy, pandas, scikit-learn (untuk machine learning)
- datasets (untuk download dataset dari Hugging Face)
- streamlit (untuk dashboard)
- plotly (untuk visualisasi interaktif)
- joblib (untuk save/load model)

**Catatan:** Jika ada error saat install, coba update pip terlebih dahulu:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Training Model

Jalankan script training:
```bash
python3 train.py
```

**Proses ini akan:**
1. Download dataset dari Hugging Face (~280KB)
2. Preprocessing dan feature engineering
3. Training 5 model dengan grid search cross-validation
4. Menyimpan model terbaik dan data ke `model.joblib`

**Waktu eksekusi:** ~2-5 menit (tergantung spesifikasi komputer)

**Output yang diharapkan:**
```
Loading data...
Data shape: (1941, 28)
After removing duplicates: (1941, 28)
Feature engineering...
Splitting data...
Training samples: 1552, Test samples: 389

Training models...
  Training Baseline...
  Training PCA + LogReg...
  Training PCA + KNN...
  Training LDA...
  Training LDA + KNN...

=== Cross-Validation Results ===
          model  cv_f1_macro       std                           parameter
0     PCA + KNN     0.757026  0.011729  {'clf__n_neighbors': 9, ...}
...

=== Test Set Results ===
          model   akurasi  balanced_acc  f1_macro
0     PCA + KNN  0.722365      0.750585  0.732943
...

Best model: PCA + KNN

Generating embeddings...

Saving model and results...
Model saved to model.joblib

=== Summary ===
Total samples: 1941
Original features: 27
Best model: PCA + KNN
CV F1 macro: 0.757
Test F1 macro: 0.733
Test accuracy: 0.722
Test balanced accuracy: 0.751
Test samples: 389
PCA components for 95% variance: 13
```

### 5. Menjalankan Dashboard

Setelah `model.joblib` dibuat, jalankan dashboard:
```bash
python3 -m streamlit run app.py
```

atau

```bash
streamlit run app.py
```

**Dashboard akan terbuka otomatis di browser pada:**
```
http://localhost:8501
```

Jika tidak terbuka otomatis, copy URL tersebut dan paste di browser.

### 6. Menggunakan Dashboard

Dashboard memiliki beberapa bagian:

**A. Halaman Utama (Overview)**
- KPI cards: Total sampel, model terpilih, metrik
- Distribusi kelas
- Perbandingan F1 score
- Confusion matrix
- Metrik per kelas
- Proyeksi PCA dan LDA 2D

**B. Tab Prediksi Satu Data**
1. Scroll ke bawah ke bagian "Prediksi Cacat"
2. Klik tab "Prediksi Satu Data"
3. Input nilai untuk 27 fitur
4. Klik tombol "Prediksi"
5. Lihat hasil prediksi dan probabilitas

**C. Tab Prediksi dari CSV**
1. Klik tab "Prediksi dari CSV"
2. Upload file CSV dengan 27 kolom fitur
3. Klik "Prediksi Semua Data"
4. Download hasil prediksi
5. Lihat ringkasan distribusi

## Troubleshooting

### Error: ModuleNotFoundError

**Masalah:** Module tidak ditemukan (misalnya `joblib`, `streamlit`)

**Solusi:**
```bash
pip install -r requirements.txt
```

Pastikan Anda menjalankan command ini di direktori yang benar.

### Error: Unable to download dataset

**Masalah:** Koneksi internet lambat atau terputus saat download dataset

**Solusi 1:** Retry beberapa kali
```bash
python3 train.py
```

**Solusi 2:** Download CSV manual
1. Kunjungi: https://huggingface.co/datasets/mstz/steel_plates
2. Download file `train.csv`
3. Set environment variable:
   ```bash
   export STEEL_CSV="/path/to/train.csv"
   python3 train.py
   ```

### Error: model.joblib not found

**Masalah:** Dashboard tidak bisa load model

**Solusi:** Jalankan training terlebih dahulu
```bash
python3 train.py
```

Pastikan file `model.joblib` ter-create di direktori yang sama dengan `app.py`.

### Dashboard tidak menampilkan format angka Indonesia

**Masalah:** Angka tidak ter-format dengan pemisah titik/koma

**Solusi:** Sudah dihandle di function `format_number()` di `app.py`. Jika masih ada masalah, restart Streamlit:
```bash
# Tekan Ctrl+C untuk stop
streamlit run app.py
```

### Port 8501 sudah digunakan

**Masalah:** Error "Address already in use"

**Solusi:** Gunakan port lain
```bash
streamlit run app.py --server.port 8502
```

### Grafik tidak muncul di dashboard

**Masalah:** Bagian visualisasi kosong

**Solusi:**
1. Pastikan `model.joblib` sudah dibuat dengan training
2. Clear cache Streamlit: Klik menu (☰) > "Clear cache" di dashboard
3. Restart dashboard:
   ```bash
   # Tekan Ctrl+C untuk stop
   streamlit run app.py
   ```

## Verifikasi Hasil

Setelah training selesai, verifikasi output dengan yang diharapkan dari notebook:

| Metrik | Expected | Your Result |
|--------|----------|-------------|
| Total sampel | 1.941 | _____ |
| Model terpilih | PCA + KNN | _____ |
| CV macro F1 | ~0,757 | _____ |
| Test macro F1 | ~0,733 | _____ |
| Test accuracy | ~72,2% | _____ |
| Balanced accuracy | ~75,1% | _____ |
| PCA components (95%) | 13 | _____ |
| Test samples | 389 | _____ |

Jika ada perbedaan signifikan (>5%), kemungkinan penyebab:
- Random seed berbeda
- Versi library berbeda
- Dataset yang di-load berbeda

## Penutup

Jika semua langkah di atas sudah dilakukan dan masih ada masalah, periksa:
1. File log error
2. Versi Python dan library
3. Ketersediaan memori (minimal 2GB free RAM)

Untuk pertanyaan lebih lanjut, lihat README.md atau dokumentasi di notebook asli.
