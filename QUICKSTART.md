# Quick Start - 3 Langkah Cepat 🚀

## 🌐 Opsi 1: Dengan Koneksi Internet (Data Real)

```bash
# 1. Install
pip3 install -r requirements.txt

# 2. Train (CEPAT - 1-2 menit, download otomatis)
python3 train_fast.py

# 3. Run
streamlit run app.py
```

## 💾 Opsi 2: LOKAL - Tanpa Internet (REKOMENDASI)

```bash
# 1. Install (minimal dependencies)
pip3 install numpy pandas scikit-learn joblib streamlit plotly

# 2. Train LOKAL (tanpa download)
python3 train_local.py

# 3. Run
streamlit run app.py
```

**Opsi 2 lebih cepat** karena tidak perlu download dataset!

## Detail Setiap Langkah

### 1️⃣ Install Dependencies (~1 menit)

```bash
pip install -r requirements.txt
```

Jika ada error, coba:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 2️⃣ Train Model (~1-2 menit) ⚡

**GUNAKAN train_fast.py** untuk training cepat:

```bash
python3 train_fast.py
```

**Mengapa train_fast.py?**
- ✅ Hanya train 1 model terbaik (PCA + KNN) dengan parameter optimal
- ✅ Tidak perlu grid search semua model
- ✅ Hasil sama dengan notebook
- ✅ Jauh lebih cepat (1-2 menit vs 5 menit)
- ✅ Hemat storage

**Output yang diharapkan:**

```
============================================================
FAST TRAINING - Hanya train model terbaik (PCA + KNN)
============================================================

[1/6] Loading data...
✓ Downloaded from Hugging Face
  Shape: (1941, 28)
  After removing duplicates: (1941, 28)

[2/6] Feature engineering...
✓ Added features: lebar, tinggi, log1p transforms

[3/6] Splitting data 80:20 stratified...
✓ Train: 1552, Test: 389

[4/6] Training best model (PCA + KNN)...
  Using best parameters: n_components=15, n_neighbors=9
✓ Model trained
  Computing CV score (5-fold)...
✓ CV F1 macro: 0.757 ± 0.012
✓ Test accuracy: 72.2%
✓ Test balanced accuracy: 75.1%
✓ Test F1 macro: 0.733

[5/6] Generating embeddings and metrics...
✓ Embeddings and metrics ready

[6/6] Saving model...
✓ Model saved to model.joblib

============================================================
SUMMARY
============================================================
Total samples:          1,941
Best model:             PCA + KNN
CV F1 macro:            0.757
Test F1 macro:          0.733
Test accuracy:          72.2%
Test samples:           389
============================================================

✅ Done! Now run: streamlit run app.py
```

### 3️⃣ Jalankan Dashboard (~5 detik)

```bash
streamlit run app.py
```

Browser akan otomatis terbuka di **http://localhost:8501**

Jika tidak otomatis, buka URL tersebut manual di browser.

## Troubleshooting Cepat

### ❌ Error: ModuleNotFoundError

```bash
pip install -r requirements.txt
```

### ❌ Error: python3 not found

Gunakan `python` instead:
```bash
python train_fast.py
python -m streamlit run app.py
```

### ❌ Error: Unable to download dataset

**Solusi 1:** Retry (kadang koneksi terputus)
```bash
python3 train_fast.py
```

**Solusi 2:** Download manual dan set path:
```bash
# Download train.csv dari: https://huggingface.co/datasets/mstz/steel_plates
export STEEL_CSV="/path/to/train.csv"
python3 train_fast.py
```

### ❌ Dashboard kosong / grafik tidak muncul

1. Pastikan `model.joblib` ada:
   ```bash
   ls -lh model.joblib
   ```

2. Jika tidak ada, jalankan training lagi:
   ```bash
   python3 train_fast.py
   ```

3. Restart dashboard:
   ```bash
   # Tekan Ctrl+C, lalu
   streamlit run app.py
   ```

## Perbedaan train.py vs train_fast.py

| Aspek | train.py | train_fast.py ⚡ |
|-------|----------|-----------------|
| Waktu | ~5 menit | ~1-2 menit |
| Model yang di-train | 5 model | 1 model (terbaik) |
| Grid search | Ya (lengkap) | Tidak (pakai parameter optimal) |
| Hasil akurasi | Sama | Sama |
| Ukuran model.joblib | ~15-20 MB | ~10-15 MB |
| Use case | Eksperimen full | Production/demo |

**Untuk dashboard, gunakan `train_fast.py` ✅**

## Tips Hemat Waktu

1. **Jangan jalankan notebook dan train_fast.py bersamaan** - pilih salah satu
2. **File model.joblib bisa dishare** - tidak perlu training ulang jika sudah ada
3. **Cache dataset** - download hanya 1x, training berikutnya pakai cache

## Next Steps

Setelah dashboard running:

1. ✅ Explore dashboard: KPI, grafik, confusion matrix
2. ✅ Coba prediksi 1 data di tab "Prediksi Satu Data"
3. ✅ Upload CSV untuk prediksi batch di tab "Prediksi dari CSV"
4. ✅ Check proyeksi PCA & LDA 2D (scroll ke bawah)

## Penutup

Jika sudah berhasil running, Anda seharusnya melihat:
- 📊 Dashboard dengan 5 KPI cards
- 📈 Grafik distribusi kelas
- 🎯 Confusion matrix
- 🔍 Proyeksi PCA & LDA 2D
- 🎲 Tab prediksi yang berfungsi

**Selamat! Dashboard siap digunakan! 🎉**

---

**Butuh bantuan lebih lanjut?** Lihat README.md atau INSTALL.md untuk troubleshooting lengkap.
