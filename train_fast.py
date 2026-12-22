"""
Script training CEPAT - hanya train model terbaik (PCA + KNN)
Tidak perlu grid search semua model, langsung pakai parameter terbaik dari notebook
"""
import os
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

# Pemetaan kelas berdasarkan jumlah sampel UCI
PETA_KELAS = {
    6: 'Other_Faults',
    5: 'Bumps',
    2: 'K_Scratch',
    1: 'Z_Scratch',
    0: 'Pastry',
    3: 'Stains',
    4: 'Dirtiness'
}

def main():
    print("=" * 60)
    print("FAST TRAINING - Hanya train model terbaik (PCA + KNN)")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1/6] Loading data...")
    if os.getenv("STEEL_CSV"):
        df = pd.read_csv(os.environ["STEEL_CSV"])
        print(f"✓ Loaded from local CSV: {os.environ['STEEL_CSV']}")
    else:
        from datasets import load_dataset
        print("  Downloading from Hugging Face...")
        df = load_dataset("mstz/steel_plates", "steel_plates")["train"].to_pandas()
        print("✓ Downloaded from Hugging Face")
    
    print(f"  Shape: {df.shape}")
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
    
    # 4. Train ONLY best model with best parameters from notebook
    print("\n[4/6] Training best model (PCA + KNN)...")
    print("  Using best parameters from notebook: n_components=15, n_neighbors=9, weights='distance'")
    
    best_model = Pipeline([
        ('pca', PCA(n_components=15, random_state=SEED)),
        ('clf', KNeighborsClassifier(n_neighbors=9, weights='distance'))
    ])
    
    # Train
    best_model.fit(X_train_sc, y_train)
    print("✓ Model trained")
    
    # Cross-validation score
    print("  Computing CV score (5-fold)...")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(best_model, X_train_sc, y_train, cv=cv, scoring='f1_macro', n_jobs=-1)
    cv_f1 = cv_scores.mean()
    cv_std = cv_scores.std()
    print(f"✓ CV F1 macro: {cv_f1:.3f} ± {cv_std:.3f}")
    
    # Test predictions
    y_pred = best_model.predict(X_test_sc)
    
    # Test metrics
    test_acc = accuracy_score(y_test, y_pred)
    test_bal_acc = balanced_accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"✓ Test accuracy: {test_acc:.1%}")
    print(f"✓ Test balanced accuracy: {test_bal_acc:.1%}")
    print(f"✓ Test F1 macro: {test_f1:.3f}")
    
    # 5. Generate embeddings and other data
    print("\n[5/6] Generating embeddings and metrics...")
    
    # Confusion matrix and report
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # PCA embedding (2D)
    pca_2d = PCA(n_components=2, random_state=SEED)
    X_train_pca = pca_2d.fit_transform(X_train_sc)
    
    # LDA embedding (2D)
    lda_2d = LDA(n_components=2)
    X_train_lda = lda_2d.fit_transform(X_train_sc, y_train)
    
    # Calculate cumulative variance for PCA
    pca_full = PCA(random_state=SEED)
    pca_full.fit(X_train_sc)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = np.argmax(cum_var >= 0.95) + 1
    
    # Count samples per class
    jumlah_per_kelas = y.value_counts().to_dict()
    
    # Create result DataFrames for dashboard compatibility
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
    
    # 6. Save everything
    print("\n[6/6] Saving model...")
    
    model_data = {
        # Model dan preprocessing
        "best_model": best_model,
        "best_model_name": "PCA + KNN",
        "scaler": scaler,
        "peta_kelas": PETA_KELAS,
        
        # Scores CV
        "hasil_cv": hasil_cv,
        
        # Scores test
        "skor_test": skor_test,
        
        # Metrik test
        "confusion_matrix": cm,
        "classification_report": report,
        
        # Data test
        "X_test": X_test,
        "y_test": y_test,
        "X_test_sc": X_test_sc,
        "y_pred_best": y_pred,
        
        # Info dataset
        "jumlah_sampel": len(df),
        "jumlah_fitur": X.shape[1],
        "jumlah_per_kelas": jumlah_per_kelas,
        
        # PCA info
        "n_comp_95": n_comp_95,
        "pca_cumulative_variance": cum_var,
        
        # Embeddings
        "X_train_pca": X_train_pca,
        "y_train": y_train.values,
        "X_train_lda": X_train_lda,
    }
    
    joblib.dump(model_data, "model.joblib")
    print("✓ Model saved to model.joblib")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total samples:          {len(df):,}")
    print(f"Original features:      {X.shape[1]}")
    print(f"Best model:             PCA + KNN")
    print(f"CV F1 macro:            {cv_f1:.3f} ± {cv_std:.3f}")
    print(f"Test F1 macro:          {test_f1:.3f}")
    print(f"Test accuracy:          {test_acc:.1%}")
    print(f"Test balanced accuracy: {test_bal_acc:.1%}")
    print(f"Test samples:           {len(X_test)}")
    print(f"PCA components (95%):   {n_comp_95}")
    print("=" * 60)
    print("\n✅ Done! Now run: streamlit run app.py")

if __name__ == "__main__":
    main()
