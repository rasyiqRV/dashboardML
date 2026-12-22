# Dashboard Klasifikasi Cacat Pelat Baja - Mode LOKAL

## 🚀 Jalankan Dashboard TANPA Internet

### Langkah Super Cepat (3 menit total)

```bash
# 1. Install minimal dependencies (~1 menit)
pip3 install numpy pandas scikit-learn joblib streamlit plotly

# 2. Train lokal - TANPA download (~30 detik - 1 menit)
python3 train_local.py

# 3. Run dashboard (~5 detik)
streamlit run app.py
```

**Dashboard akan terbuka di: http://localhost:8501**

---

## 📊 Apa yang Terjadi?

### Script `train_local.py` akan:

1. ✅ **Cek apakah ada CSV lokal** di beberapa lokasi:
   - `steel_plates.csv` (direktori saat ini)
   - `train.csv` (direktori saat ini)
   - `~/Downloads/steel_plates.csv`
   - `~/Downloads/train.csv`
   - Path dari environment variable `STEEL_CSV`

2. ✅ **Jika CSV ditemukan**: Gunakan data real dari CSV

3. ✅ **Jika CSV tidak ditemukan**: 
   - Otomatis generate **sample data** untuk demo
   - Sample data punya karakteristik mirip data real
   - Dashboard tetap bisa jalan untuk testing

4. ✅ **Train model PCA + KNN** dengan parameter optimal

5. ✅ **Save `model.joblib`** untuk dashboard

---

## 🎯 Gunakan Data Real (Opsional)

Jika ingin gunakan data real dari UCI:

### Cara 1: Download Manual

1. Download CSV dari: https://huggingface.co/datasets/mstz/steel_plates
2. Simpan sebagai `steel_plates.csv` di folder `dashboardML`
3. Jalankan ulang:
   ```bash
   python3 train_local.py
   ```

### Cara 2: Set Path CSV

Jika sudah punya CSV di lokasi lain:

```bash
export STEEL_CSV="/path/ke/file/csv/anda.csv"
python3 train_local.py
```

---

## 💡 Keuntungan Mode Lokal

| Aspek | Mode Internet | Mode LOKAL ⭐ |
|-------|--------------|---------------|
| Butuh koneksi | ✅ Ya | ❌ Tidak |
| Waktu download | ~30 detik | 0 detik |
| Waktu training | ~1-2 menit | ~30 detik - 1 menit |
| Storage tambahan | ~5 MB dataset | 0 MB |
| Dashboard berfungsi | ✅ Ya | ✅ Ya |
| Data real | ✅ Ya | ✅ Ya (jika ada CSV) atau 🎲 Sample |

**Mode lokal lebih cepat dan hemat!** ✅

---

## 🔧 Troubleshooting

### ❌ Error: ModuleNotFoundError

Install dependencies minimal:
```bash
pip3 install numpy pandas scikit-learn joblib streamlit plotly
```

### ❌ Error: python3 not found

Gunakan `python`:
```bash
python train_local.py
python -m streamlit run app.py
```

### ⚠️ Dashboard pakai sample data

Ini normal jika tidak ada CSV lokal. Dashboard tetap berfungsi untuk demo!

Untuk data real:
1. Download CSV dari link di atas
2. Simpan sebagai `steel_plates.csv`
3. Jalankan ulang: `python3 train_local.py`

### 🎨 Dashboard tidak muncul/kosong

1. Pastikan `model.joblib` ada:
   ```bash
   ls -lh model.joblib
   ```

2. Jika tidak ada, training ulang:
   ```bash
   python3 train_local.py
   ```

3. Restart dashboard (Ctrl+C lalu):
   ```bash
   streamlit run app.py
   ```

---

## 📦 Minimal Dependencies

Jika koneksi sangat terbatas, install hanya ini:

```bash
pip3 install numpy pandas scikit-learn joblib streamlit plotly
```

**Total download: ~50-80 MB** (vs ~150-200 MB untuk full requirements.txt)

---

## ✨ Fitur Dashboard

Setelah dashboard running, Anda bisa:

✅ Lihat 5 KPI cards (total sampel, model, metrik)  
✅ Lihat distribusi kelas (bar chart)  
✅ Lihat confusion matrix dengan angka dan warna  
✅ Lihat precision, recall, F1 per kelas  
✅ Lihat proyeksi PCA & LDA 2D (scatter plot)  
✅ Prediksi 1 data dengan input manual  
✅ Upload CSV untuk prediksi batch  
✅ Download hasil prediksi  

---

## 🎉 Selesai!

Jika berhasil, Anda akan melihat:

```
============================================================
TRAINING LOKAL - Tanpa Download Dataset
============================================================

[1/6] Loading data...
🎲 Menggunakan SAMPLE DATA untuk demo...
⚠️  MEMBUAT SAMPLE DATA UNTUK DEMO
    Ini bukan data real, hanya untuk testing dashboard!
  
  Shape: (1941, 28)
  After removing duplicates: (1941, 28)

[2/6] Feature engineering...
✓ Added features: lebar, tinggi, log1p transforms

[3/6] Splitting data 80:20 stratified...
✓ Train: 1552, Test: 389

[4/6] Training best model (PCA + KNN)...
✓ Model trained
✓ CV F1 macro: 0.xxx ± 0.xxx
✓ Test accuracy: xx.x%

[5/6] Generating embeddings and metrics...
✓ Embeddings and metrics ready

[6/6] Saving model...
✓ Model saved to model.joblib

============================================================
SUMMARY
============================================================
Total samples:          1,941
Best model:             PCA + KNN
...
============================================================

✅ Done! Now run: streamlit run app.py
```

**Dashboard siap digunakan!** 🎊

---

**Butuh bantuan?** Lihat QUICKSTART.md atau README.md untuk info lengkap.
