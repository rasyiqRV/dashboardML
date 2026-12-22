# Dashboard Klasifikasi Cacat Pelat Baja

Dashboard interaktif untuk klasifikasi cacat pelat baja menggunakan PCA dan LDA. Dataset diambil dari UCI Steel Plates Faults via Hugging Face.

## Struktur File

```
dashboardML/
├── fitur.py                    # Fungsi feature engineering
├── train.py                    # Script training model
├── app.py                      # Dashboard Streamlit
├── model.joblib                # Model terlatih (akan dibuat setelah training)
├── requirements.txt            # Dependencies
├── .streamlit/
│   └── config.toml            # Konfigurasi tema Streamlit
└── README.md                   # File ini
```

## Cara Menjalankan

### 1. Install Dependencies

Pastikan Python 3.8+ terinstall, kemudian jalankan:

```bash
pip install -r requirements.txt
```

### 2. Training Model

**Ada 2 pilihan:**

#### Opsi A: Training Cepat (REKOMENDASI) ⚡

Hanya train model terbaik dengan parameter optimal:

```bash
python3 train_fast.py
```

**Keuntungan:**
- ⚡ **Lebih cepat**: ~1-2 menit (vs 5 menit)
- 💾 **Hemat storage**: Tidak perlu save semua model
- ✅ Hasil sama dengan notebook

#### Opsi B: Training Lengkap (Semua Model)

Train semua 5 kandidat model dengan grid search:

```bash
python3 train.py
```

**Script training lengkap akan:**
- Mengunduh dataset dari Hugging Face (atau membaca dari CSV lokal jika variabel lingkungan `STEEL_CSV` diatur)
- Melakukan feature engineering (menambah fitur `lebar`, `tinggi`, dan transformasi log1p)
- Membagi data 80:20 secara stratified
- Melatih 5 kandidat model dengan GridSearchCV 5-fold
- Menyimpan model terbaik dan semua data yang diperlukan dashboard ke `model.joblib`

**Output yang diharapkan:**
- Total samples: 1.941
- Original features: 27
- Best model: PCA + KNN
- CV F1 macro: ~0,757
- Test F1 macro: ~0,733
- Test accuracy: ~72,2%
- Test balanced accuracy: ~75,1%
- Test samples: 389
- PCA components for 95% variance: 13

### 3. Menjalankan Dashboard

Setelah training selesai, jalankan dashboard:

```bash
streamlit run app.py
```

Dashboard akan terbuka di browser pada `http://localhost:8501`

## Fitur Dashboard

### Bagian Utama

1. **Header Navy dengan Garis Oranye**
   - Judul dashboard dan subjudul

2. **Lima Kartu KPI**
   - Total Sampel
   - Model Terpilih
   - Macro F1 Test
   - Akurasi Test
   - Jumlah Komponen PCA untuk 95% Variansi

3. **Distribusi Kelas & Perbandingan F1**
   - Bar chart horizontal untuk distribusi kelas
   - Perbandingan Macro F1 validasi silang vs data uji

4. **Confusion Matrix & Metrik Per Kelas**
   - Confusion matrix dengan angka jumlah dan warna proporsi per baris
   - Bar chart precision, recall, F1 per kelas

5. **Proyeksi PCA & LDA 2D**
   - Scatter plot proyeksi PCA 2D dari data training
   - Scatter plot proyeksi LDA 2D dari data training
   - Warna kelas konsisten di kedua grafik

### Fitur Prediksi (Tab)

#### Tab 1: Prediksi Satu Data
- Input manual untuk 27 fitur
- Tombol prediksi untuk mendapatkan hasil klasifikasi
- Menampilkan prediksi kelas dan probabilitas per kelas

#### Tab 2: Prediksi dari CSV
- Upload file CSV dengan format yang sama dengan data training
- Validasi kolom otomatis
- Prediksi batch untuk semua baris
- Download hasil prediksi dalam format CSV
- Ringkasan distribusi prediksi

## Dataset

Dataset: [mstz/steel_plates](https://huggingface.co/datasets/mstz/steel_plates) (konfigurasi `steel_plates`)

**Jenis Cacat (7 kelas):**
- Pastry (158 sampel)
- Z_Scratch (190 sampel)
- K_Scratch (391 sampel)
- Stains (72 sampel)
- Dirtiness (55 sampel)
- Bumps (402 sampel)
- Other_Faults (402 sampel)

**Total:** 1.941 sampel (setelah duplikasi dihapus)
**Fitur Asli:** 27 fitur geometri dan luminositas

## Model

### Kandidat Model

1. **Baseline**: DummyClassifier (tebakan kelas mayoritas)
2. **PCA + Logistic Regression**: PCA sebagai reduksi dimensi + LogReg
3. **PCA + KNN**: PCA sebagai reduksi dimensi + KNN ✅ **Model Terpilih**
4. **LDA**: LDA sebagai classifier
5. **LDA + KNN**: LDA sebagai reduksi dimensi + KNN

### Hyperparameter Tuning

- Cross-validation: StratifiedKFold 5-fold
- Scoring: F1 macro
- Grid search untuk semua parameter

**Model Terpilih: PCA + KNN**
- PCA components: 15
- KNN neighbors: 9
- KNN weights: distance

### Feature Engineering

Fungsi `tambah_fitur()` di `fitur.py`:
- **lebar**: `x_maximum - x_minimum`
- **tinggi**: `y_maximum - y_minimum`
- **Transformasi log1p**: `pixels_areas`, `x_perimeter`, `y_perimeter`, `sum_of_luminosity`

## Desain

### Palet Warna

- **Navy**: `#14263F` (Header, text utama)
- **Blue**: `#1F5F99` (Aksen, grafik)
- **Orange**: `#E07B24` (Highlight, tombol)
- **Background**: `#EEF1F5` (Latar dashboard)
- **Gray**: `#A9B4C2` (Text sekunder)
- **White**: `#FFFFFF` (Kartu)

### Format Angka

- **Indonesia**: Pemisah ribuan titik (1.941) dan koma desimal (0,733)
- Implementasi via fungsi `format_number()`

### Responsif

- Layout wide mode
- Proporsional di layar 1366px dan 1920px
- Menggunakan Plotly untuk grafik interaktif

## Verifikasi

Setelah menjalankan `train.py`, periksa output berikut:

✅ Total sampel: **1.941**  
✅ Model terpilih: **PCA + KNN**  
✅ CV macro F1: **~0,757**  
✅ Macro F1 uji: **~0,733**  
✅ Akurasi: **~72,2%**  
✅ Balanced accuracy: **~75,1%**  
✅ Komponen PCA: **13**  
✅ Data uji: **389** sampel  

Jika ada perbedaan, periksa:
- Random seed (SEED=42)
- Versi library di requirements.txt
- Proses penghapusan duplikat

## Troubleshooting

### Error saat install dependencies

Jika terjadi error saat install `datasets`:
```bash
pip install --upgrade pip
pip install datasets==2.14.4
```

### Error saat load dataset

Jika koneksi internet lambat atau terbatas:
1. Download CSV manual dari Hugging Face
2. Set environment variable:
   ```bash
   export STEEL_CSV="/path/to/steel_plates.csv"
   python train.py
   ```

### Dashboard tidak menampilkan grafik

Pastikan `model.joblib` sudah dibuat dengan menjalankan `train.py` terlebih dahulu.

### Angka tidak ter-format dengan baik

Pastikan tema di `.streamlit/config.toml` sudah di-load dengan restart Streamlit:
```bash
streamlit run app.py --server.headless true
```

## Kontributor

Dashboard ini dibuat berdasarkan notebook PCA_LDA_SteelPlates.ipynb dengan modifikasi untuk deployment produksi.

## Lisensi

Dataset: UCI Steel Plates Faults (via Hugging Face)
