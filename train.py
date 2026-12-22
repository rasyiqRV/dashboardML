import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

from fitur import tambah_fitur

SEED = 42

# Pemetaan kelas berdasarkan jumlah sampel UCI
PETA_KELAS = {
    6: 'Other_Faults',  # 402 sampel
    5: 'Bumps',         # 402 sampel
    2: 'K_Scratch',     # 391 sampel
    1: 'Z_Scratch',     # 190 sampel
    0: 'Pastry',        # 158 sampel
    3: 'Stains',        # 72 sampel
    4: 'Dirtiness'      # 55 sampel
}

def main():
    # 1. Load data
    print("Loading data...")
    if os.getenv("STEEL_CSV"):
        df = pd.read_csv(os.environ["STEEL_CSV"])
    else:
        from datasets import load_dataset
        df = load_dataset("mstz/steel_plates", "steel_plates")["train"].to_pandas()
    
    print(f"Data shape: {df.shape}")
    
    # Hapus duplikat
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"After removing duplicates: {df.shape}")
    
    # 2. Feature engineering
    print("Feature engineering...")
    X = df.drop(columns=["class"])
    y = df["class"]
    
    X_ft = tambah_fitur(X)
    
    # 3. Split data 80:20 stratified
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_ft, y, test_size=0.2, random_state=SEED, stratify=y
    )
    
    # Standarisasi
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # 4. Train models
    print("\nTraining models...")
    
    # Setup pipeline
    pipa = lambda *steps: Pipeline(steps)
    logreg = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)
    
    kandidat = {
        "Baseline": (
            pipa(("clf", DummyClassifier(random_state=SEED))),
            {}
        ),
        "PCA + LogReg": (
            pipa(("pca", PCA(random_state=SEED)), ("clf", logreg)),
            {"pca__n_components": [5, 10, 15, 20], "clf__C": [0.1, 1, 10]}
        ),
        "PCA + KNN": (
            pipa(("pca", PCA(random_state=SEED)), ("clf", KNeighborsClassifier())),
            {"pca__n_components": [5, 10, 15, 20], "clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]}
        ),
        "LDA": (
            pipa(("clf", LDA(solver="lsqr"))),
            {"clf__shrinkage": [None, "auto", 0.01, 0.1]}
        ),
        "LDA + KNN": (
            pipa(("lda", LDA()), ("clf", KNeighborsClassifier())),
            {"lda__n_components": [2, 4, 6], "clf__n_neighbors": [5, 9, 15, 25]}
        ),
    }
    
    # Cross-validation setup
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    
    # Train and evaluate all models
    hasil_cv = []
    model_dict = {}
    skor_test = []
    
    for nama, (pipeline, grid) in kandidat.items():
        print(f"  Training {nama}...")
        
        g = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        g.fit(X_train_sc, y_train)
        
        model_dict[nama] = g.best_estimator_
        
        # CV scores
        hasil_cv.append({
            "model": nama,
            "cv_f1_macro": g.best_score_,
            "std": g.cv_results_["std_test_score"][g.best_index_],
            "parameter": g.best_params_
        })
        
        # Test scores
        y_pred = g.best_estimator_.predict(X_test_sc)
        skor_test.append({
            "model": nama,
            "akurasi": accuracy_score(y_test, y_pred),
            "balanced_acc": balanced_accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro")
        })
    
    # Create result DataFrames
    df_hasil_cv = pd.DataFrame(hasil_cv).sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)
    df_skor_test = pd.DataFrame(skor_test).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    
    print("\n=== Cross-Validation Results ===")
    print(df_hasil_cv)
    
    print("\n=== Test Set Results ===")
    print(df_skor_test)
    
    # 5. Best model
    best_model_name = df_hasil_cv.iloc[0]["model"]
    best_model = model_dict[best_model_name]
    
    print(f"\nBest model: {best_model_name}")
    
    # 6. Get predictions and metrics for best model
    y_pred_best = best_model.predict(X_test_sc)
    cm = confusion_matrix(y_test, y_pred_best)
    report = classification_report(y_test, y_pred_best, output_dict=True)
    
    # 7. Prepare embeddings for visualization
    print("\nGenerating embeddings...")
    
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
    
    # 8. Count samples per class
    jumlah_per_kelas = y.value_counts().to_dict()
    
    # 9. Save everything
    print("\nSaving model and results...")
    
    model_data = {
        # Model dan preprocessing
        "best_model": best_model,
        "best_model_name": best_model_name,
        "scaler": scaler,
        "peta_kelas": PETA_KELAS,
        
        # Scores CV
        "hasil_cv": df_hasil_cv,
        
        # Scores test untuk semua model
        "skor_test": df_skor_test,
        
        # Metrik test untuk best model
        "confusion_matrix": cm,
        "classification_report": report,
        
        # Data test (seluruhnya, bukan hanya 50 baris)
        "X_test": X_test,
        "y_test": y_test,
        "X_test_sc": X_test_sc,
        "y_pred_best": y_pred_best,
        
        # Info dataset
        "jumlah_sampel": len(df),
        "jumlah_fitur": X.shape[1],
        "jumlah_per_kelas": jumlah_per_kelas,
        
        # PCA info
        "n_comp_95": n_comp_95,
        "pca_cumulative_variance": cum_var,
        
        # Embeddings untuk visualisasi (data training)
        "X_train_pca": X_train_pca,
        "y_train": y_train.values,
        "X_train_lda": X_train_lda,
        
        # Models dict (semua model)
        "all_models": model_dict
    }
    
    joblib.dump(model_data, "model.joblib")
    print("Model saved to model.joblib")
    
    print("\n=== Summary ===")
    print(f"Total samples: {len(df)}")
    print(f"Original features: {X.shape[1]}")
    print(f"Best model: {best_model_name}")
    print(f"CV F1 macro: {df_hasil_cv.iloc[0]['cv_f1_macro']:.3f}")
    print(f"Test F1 macro: {df_skor_test[df_skor_test['model']==best_model_name]['f1_macro'].values[0]:.3f}")
    print(f"Test accuracy: {df_skor_test[df_skor_test['model']==best_model_name]['akurasi'].values[0]:.3f}")
    print(f"Test balanced accuracy: {df_skor_test[df_skor_test['model']==best_model_name]['balanced_acc'].values[0]:.3f}")
    print(f"Test samples: {len(X_test)}")
    print(f"PCA components for 95% variance: {n_comp_95}")

if __name__ == "__main__":
    main()
