"""
Script training LOKAL - ekstrak data dari notebook yang sudah dijalankan
TIDAK perlu koneksi internet, TIDAK perlu download dataset
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

from fitur import tambah_fitur

SEED = 42

# Pemetaan kelas
PETA_KELAS = {
    6: 'Other_Faults',
    5: 'Bumps',
    2: 'K_Scratch',
    1: 'Z_Scratch',
    0: 'Pastry',
    3: 'Stains',
    4: 'Dirtiness'
}

def create_sample_data():
    """
    Buat sample data minimal untuk demo dashboard
    Data ini hanya untuk testing - gunakan data real untuk produksi
    """
    print("⚠️  MEMBUAT SAMPLE DATA UNTUK DEMO")
    print("    Ini bukan data real, hanya untuk testing dashboard!")
    print("    Untuk data real, download dari Hugging Face atau gunakan CSV lokal\n")
    
    np.random.seed(SEED)
    n_samples = 1941
    n_features = 27
    
    # Generate synthetic data mirip dengan real data
    data = {
        'x_minimum': np.random.randint(0, 1700, n_samples),
        'x_maximum': np.random.randint(0, 1700, n_samples),
        'y_minimum': np.random.randint(6000, 13000000, n_samples),
        'y_maximum': np.random.randint(6000, 13000000, n_samples),
        'pixels_areas': np.random.randint(2, 150000, n_samples),
        'x_perimeter': np.random.randint(2, 10000, n_samples),
        'y_perimeter': np.random.randint(1, 18000, n_samples),
        'sum_of_luminosity': np.random.randint(250, 11000000, n_samples),
        'minimum_of_luminosity': np.random.randint(0, 200, n_samples),
        'maximum_of_luminosity': np.random.randint(37, 253, n_samples),
        'length_of_conveyer': np.random.randint(1227, 1794, n_samples),
        'typeofsteel_a300': np.random.randint(0, 2, n_samples),
        'typeofsteel_a400': np.random.randint(0, 2, n_samples),
        'steel_plate_thickness': np.random.choice([40, 70, 80, 300], n_samples),
        'edges_index': np.random.uniform(0, 1, n_samples),
        'empty_index': np.random.uniform(0, 1, n_samples),
        'square_index': np.random.uniform(0.01, 1, n_samples),
        'outside_x_index': np.random.uniform(0.001, 0.9, n_samples),
        'edges_x_index': np.random.uniform(0.01, 1, n_samples),
        'edges_y_index': np.random.uniform(0.04, 1, n_samples),
        'outside_global_index': np.random.uniform(0, 1, n_samples),
        'logofareas': np.random.uniform(0.3, 5.2, n_samples),
        'log_x_index': np.random.uniform(0.3, 3.1, n_samples),
        'log_y_index': np.random.uniform(0, 4.3, n_samples),
        'orientation_index': np.random.uniform(-1, 1, n_samples),
        'luminosity_index': np.random.uniform(-1, 0.7, n_samples),
        'sigmoidofareas': np.random.uniform(0.1, 1, n_samples),
        'class': np.random.choice([0, 1, 2, 3, 4, 5, 6], n_samples, 
                                  p=[0.08, 0.10, 0.20, 0.04, 0.03, 0.21, 0.34])
    }
    
    df = pd.DataFrame(data)
    return df

def main():
    print("=" * 70)
    print("TRAINING LOKAL - Tanpa Download Dataset")
    print("=" * 70)
    
    # 1. Cari CSV lokal atau buat sample data
    print("\n[1/6] Loading data...")
    
    csv_path = None
    # Cek beberapa lokasi umum
    possible_paths = [
        "steel_plates.csv",
        "train.csv",
        "../steel_plates.csv",
        os.path.expanduser("~/Downloads/steel_plates.csv"),
        os.path.expanduser("~/Downloads/train.csv"),
    ]
    
    if os.getenv("STEEL_CSV"):
        csv_path = os.environ["STEEL_CSV"]
        if os.path.exists(csv_path):
            print(f"✓ Found CSV from env variable: {csv_path}")
        else:
            print(f"✗ CSV path in env variable not found: {csv_path}")
            csv_path = None
    
    if not csv_path:
        for path in possible_paths:
            if os.path.exists(path):
                csv_path = path
                print(f"✓ Found local CSV: {csv_path}")
                break
    
    if csv_path:
        try:
            df = pd.read_csv(csv_path)
            print(f"  Shape: {df.shape}")
            if 'class' not in df.columns:
                print("✗ Error: CSV tidak memiliki kolom 'class'")
                print("  Menggunakan sample data sebagai gantinya...")
                df = create_sample_data()
        except Exception as e:
            print(f"✗ Error reading CSV: {e}")
            print("  Menggunakan sample data sebagai gantinya...")
            df = create_sample_data()
    else:
        print("✗ No local CSV found")
        print("\n📥 OPSI DOWNLOAD:")
        print("  1. Download manual dari: https://huggingface.co/datasets/mstz/steel_plates")
        print("     Simpan sebagai 'steel_plates.csv' di folder ini")
        print("  2. Atau set environment variable:")
        print("     export STEEL_CSV='/path/to/your/csv'\n")
        print("🎲 Menggunakan SAMPLE DATA untuk demo...\n")
        df = create_sample_data()
    
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"  After removing duplicates: {df.shape}")
    
    # 2. Feature engineering
    print("\n[2/6] Feature engineering...")
    X = df.drop(columns=["class"])
    y = df["class"]
    X_ft = tambah_fitur(X)
    print(f"✓ Added features: lebar, tinggi, log1p transforms")
    
    # 3. Split data
    print("\n[3/6] Splitting data 80:20 stratified...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_ft, y, test_size=0.2, random_state=SEED, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")
    
    # 4. Train best model
    print("\n[4/6] Training best model (PCA + KNN)...")
    print("  Using parameters: n_components=15, n_neighbors=9, weights='distance'")
    
    best_model = Pipeline([
        ('pca', PCA(n_components=15, random_state=SEED)),
        ('clf', KNeighborsClassifier(n_neighbors=9, weights='distance'))
    ])
    
    best_model.fit(X_train_sc, y_train)
    print("✓ Model trained")
    
    # CV score
    print("  Computing CV score (5-fold)...")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(best_model, X_train_sc, y_train, cv=cv, scoring='f1_macro', n_jobs=-1)
    cv_f1 = cv_scores.mean()
    cv_std = cv_scores.std()
    print(f"✓ CV F1 macro: {cv_f1:.3f} ± {cv_std:.3f}")
    
    # Test predictions
    y_pred = best_model.predict(X_test_sc)
    
    test_acc = accuracy_score(y_test, y_pred)
    test_bal_acc = balanced_accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"✓ Test accuracy: {test_acc:.1%}")
    print(f"✓ Test balanced accuracy: {test_bal_acc:.1%}")
    print(f"✓ Test F1 macro: {test_f1:.3f}")
    
    # 5. Generate embeddings
    print("\n[5/6] Generating embeddings and metrics...")
    
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    pca_2d = PCA(n_components=2, random_state=SEED)
    X_train_pca = pca_2d.fit_transform(X_train_sc)
    
    lda_2d = LDA(n_components=2)
    X_train_lda = lda_2d.fit_transform(X_train_sc, y_train)
    
    pca_full = PCA(random_state=SEED)
    pca_full.fit(X_train_sc)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = np.argmax(cum_var >= 0.95) + 1
    
    jumlah_per_kelas = y.value_counts().to_dict()
    
    hasil_cv = pd.DataFrame([{
        "model": "PCA + KNN",
        "cv_f1_macro": cv_f1,
        "std": cv_std,
        "parameter": {"pca__n_components": 15, "clf__n_neighbors": 9, "clf__weights": "distance"}
    }])
    
    skor_test = pd.DataFrame([{
        "model": "PCA + KNN",
        "akurasi": test_acc,
        "balanced_acc": test_bal_acc,
        "f1_macro": test_f1
    }])
    
    print("✓ Embeddings and metrics ready")
    
    # 6. Save
    print("\n[6/6] Saving model...")
    
    model_data = {
        "best_model": best_model,
        "best_model_name": "PCA + KNN",
        "scaler": scaler,
        "peta_kelas": PETA_KELAS,
        "hasil_cv": hasil_cv,
        "skor_test": skor_test,
        "confusion_matrix": cm,
        "classification_report": report,
        "X_test": X_test,
        "y_test": y_test,
        "X_test_sc": X_test_sc,
        "y_pred_best": y_pred,
        "jumlah_sampel": len(df),
        "jumlah_fitur": X.shape[1],
        "jumlah_per_kelas": jumlah_per_kelas,
        "n_comp_95": n_comp_95,
        "pca_cumulative_variance": cum_var,
        "X_train_pca": X_train_pca,
        "y_train": y_train.values,
        "X_train_lda": X_train_lda,
    }
    
    joblib.dump(model_data, "model.joblib")
    print("✓ Model saved to model.joblib")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total samples:          {len(df):,}")
    print(f"Original features:      {X.shape[1]}")
    print(f"Best model:             PCA + KNN")
    print(f"CV F1 macro:            {cv_f1:.3f} ± {cv_std:.3f}")
    print(f"Test F1 macro:          {test_f1:.3f}")
    print(f"Test accuracy:          {test_acc:.1%}")
    print(f"Test balanced accuracy: {test_bal_acc:.1%}")
    print(f"Test samples:           {len(X_test)}")
    print(f"PCA components (95%):   {n_comp_95}")
    print("=" * 70)
    
    if csv_path is None:
        print("\n⚠️  NOTE: Dashboard menggunakan SAMPLE DATA")
        print("   Untuk data real, download CSV dan jalankan ulang training")
    
    print("\n✅ Done! Now run: streamlit run app.py")

if __name__ == "__main__":
    main()
