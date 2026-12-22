import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO

from fitur import tambah_fitur

# Set page config
st.set_page_config(
    page_title="Dashboard Klasifikasi Cacat Pelat Baja",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Format angka Indonesia
def format_number(num, decimals=0):
    """Format angka dengan pemisah ribuan titik"""
    if decimals == 0:
        return f"{int(num):,}".replace(",", ".")
    else:
        formatted = f"{num:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return formatted

@st.cache_resource
def load_model():
    """Load model dan data dari file"""
    return joblib.load("model.joblib")

# Load model
model_data = load_model()

# Extract data
best_model = model_data["best_model"]
best_model_name = model_data["best_model_name"]
scaler = model_data["scaler"]
peta_kelas = model_data["peta_kelas"]
hasil_cv = model_data["hasil_cv"]
skor_test = model_data["skor_test"]
cm = model_data["confusion_matrix"]
report = model_data["classification_report"]
X_test = model_data["X_test"]
y_test = model_data["y_test"]
y_pred_best = model_data["y_pred_best"]
jumlah_sampel = model_data["jumlah_sampel"]
jumlah_fitur = model_data["jumlah_fitur"]
jumlah_per_kelas = model_data["jumlah_per_kelas"]
n_comp_95 = model_data["n_comp_95"]
X_train_pca = model_data["X_train_pca"]
y_train = model_data["y_train"]
X_train_lda = model_data["X_train_lda"]

# Get metrics for best model
best_test_scores = skor_test[skor_test["model"] == best_model_name].iloc[0]
best_cv_scores = hasil_cv[hasil_cv["model"] == best_model_name].iloc[0]

# ==== HEADER ====
st.markdown("""
<div style='background-color: #14263F; padding: 20px; border-bottom: 4px solid #E07B24; margin-bottom: 30px;'>
    <h1 style='color: white; margin: 0; font-size: 32px;'>Dashboard Klasifikasi Cacat Pelat Baja</h1>
    <p style='color: #A9B4C2; margin: 10px 0 0 0; font-size: 16px;'>
        Sistem klasifikasi otomatis menggunakan PCA dan LDA
    </p>
</div>
""", unsafe_allow_html=True)

# ==== KPI CARDS ====
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div style='background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
        <p style='color: #A9B4C2; font-size: 14px; margin: 0;'>Total Sampel</p>
        <h2 style='color: #14263F; margin: 10px 0 0 0; font-size: 32px;'>{format_number(jumlah_sampel)}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div style='background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
        <p style='color: #A9B4C2; font-size: 14px; margin: 0;'>Model Terpilih</p>
        <h2 style='color: #1F5F99; margin: 10px 0 0 0; font-size: 24px;'>{best_model_name}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div style='background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
        <p style='color: #A9B4C2; font-size: 14px; margin: 0;'>Macro F1 (Test)</p>
        <h2 style='color: #E07B24; margin: 10px 0 0 0; font-size: 32px;'>{format_number(best_test_scores["f1_macro"], 3)}</h2>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div style='background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
        <p style='color: #A9B4C2; font-size: 14px; margin: 0;'>Akurasi (Test)</p>
        <h2 style='color: #14263F; margin: 10px 0 0 0; font-size: 32px;'>{format_number(best_test_scores["akurasi"]*100, 1)}%</h2>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div style='background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
        <p style='color: #A9B4C2; font-size: 14px; margin: 0;'>Komponen PCA (95%)</p>
        <h2 style='color: #14263F; margin: 10px 0 0 0; font-size: 32px;'>{n_comp_95}</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==== DISTRIBUSI KELAS & PERBANDINGAN F1 ====
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Distribusi Kelas")
    
    # Prepare data untuk bar chart
    kelas_counts = pd.DataFrame(list(jumlah_per_kelas.items()), columns=["kelas_id", "jumlah"])
    kelas_counts["nama_kelas"] = kelas_counts["kelas_id"].map(peta_kelas)
    kelas_counts = kelas_counts.sort_values("jumlah", ascending=True)
    
    fig_dist = go.Figure(go.Bar(
        y=kelas_counts["nama_kelas"],
        x=kelas_counts["jumlah"],
        orientation='h',
        marker=dict(color='#1F5F99'),
        text=kelas_counts["jumlah"],
        textposition='auto',
    ))
    
    fig_dist.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Jumlah Sampel",
        yaxis_title="Jenis Cacat",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#14263F')
    )
    
    st.plotly_chart(fig_dist, use_container_width=True)

with col2:
    st.markdown("#### Perbandingan Macro F1: CV vs Test")
    
    # Prepare comparison data
    comp_data = pd.merge(
        hasil_cv[["model", "cv_f1_macro"]],
        skor_test[["model", "f1_macro"]],
        on="model"
    )
    comp_data = comp_data.sort_values("cv_f1_macro", ascending=True)
    
    fig_comp = go.Figure()
    
    fig_comp.add_trace(go.Bar(
        name='CV F1 Macro',
        y=comp_data["model"],
        x=comp_data["cv_f1_macro"],
        orientation='h',
        marker=dict(color='#1F5F99'),
        text=comp_data["cv_f1_macro"].apply(lambda x: format_number(x, 3)),
        textposition='auto',
    ))
    
    fig_comp.add_trace(go.Bar(
        name='Test F1 Macro',
        y=comp_data["model"],
        x=comp_data["f1_macro"],
        orientation='h',
        marker=dict(color='#E07B24'),
        text=comp_data["f1_macro"].apply(lambda x: format_number(x, 3)),
        textposition='auto',
    ))
    
    fig_comp.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="F1 Macro Score",
        yaxis_title="Model",
        barmode='group',
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#14263F'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig_comp, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==== CONFUSION MATRIX & METRICS PER CLASS ====
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Confusion Matrix")
    
    # Prepare confusion matrix with class names
    kelas_names = [peta_kelas[i] for i in sorted(peta_kelas.keys())]
    
    # Normalize per row (actual class) for color
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create annotations with actual counts
    annotations = []
    for i in range(len(kelas_names)):
        for j in range(len(kelas_names)):
            annotations.append(
                dict(
                    x=j,
                    y=i,
                    text=str(cm[i, j]),
                    showarrow=False,
                    font=dict(color='white' if cm_normalized[i, j] > 0.5 else 'black', size=14)
                )
            )
    
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm_normalized,
        x=kelas_names,
        y=kelas_names,
        colorscale='Blues',
        showscale=False
    ))
    
    fig_cm.update_layout(
        annotations=annotations,
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Prediksi",
        yaxis_title="Aktual",
        xaxis=dict(side='bottom'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#14263F')
    )
    
    st.plotly_chart(fig_cm, use_container_width=True)

with col2:
    st.markdown("#### Metrik Per Kelas")
    
    # Extract per-class metrics
    metrics_per_class = []
    for kelas_id, kelas_nama in peta_kelas.items():
        if kelas_nama in report:
            metrics_per_class.append({
                "Kelas": kelas_nama,
                "Precision": report[kelas_nama]["precision"],
                "Recall": report[kelas_nama]["recall"],
                "F1-Score": report[kelas_nama]["f1-score"]
            })
    
    df_metrics = pd.DataFrame(metrics_per_class)
    
    # Create grouped bar chart
    fig_metrics = go.Figure()
    
    for metric, color in [("Precision", "#1F5F99"), ("Recall", "#E07B24"), ("F1-Score", "#A9B4C2")]:
        fig_metrics.add_trace(go.Bar(
            name=metric,
            x=df_metrics["Kelas"],
            y=df_metrics[metric],
            marker=dict(color=color),
            text=df_metrics[metric].apply(lambda x: format_number(x, 2)),
            textposition='auto',
        ))
    
    fig_metrics.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Jenis Cacat",
        yaxis_title="Score",
        barmode='group',
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#14263F'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig_metrics, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==== PROYEKSI PCA & LDA ====
col1, col2 = st.columns(2)

# Color palette untuk 7 kelas
color_palette = {
    0: '#E07B24',  # Pastry - Orange
    1: '#1F5F99',  # Z_Scratch - Blue
    2: '#14263F',  # K_Scratch - Navy
    3: '#A9B4C2',  # Stains - Gray
    4: '#FF6B6B',  # Dirtiness - Red
    5: '#4ECDC4',  # Bumps - Teal
    6: '#95E1D3'   # Other_Faults - Mint
}

with col1:
    st.markdown("#### Proyeksi PCA 2D")
    
    # Create DataFrame for PCA
    df_pca = pd.DataFrame({
        'PC1': X_train_pca[:, 0],
        'PC2': X_train_pca[:, 1],
        'Kelas': y_train
    })
    df_pca['Nama Kelas'] = df_pca['Kelas'].map(peta_kelas)
    df_pca['Color'] = df_pca['Kelas'].map(color_palette)
    
    fig_pca = go.Figure()
    
    for kelas_id in sorted(peta_kelas.keys()):
        df_subset = df_pca[df_pca['Kelas'] == kelas_id]
        fig_pca.add_trace(go.Scatter(
            x=df_subset['PC1'],
            y=df_subset['PC2'],
            mode='markers',
            name=peta_kelas[kelas_id],
            marker=dict(
                color=color_palette[kelas_id],
                size=6,
                opacity=0.7
            )
        ))
    
    fig_pca.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="PC1",
        yaxis_title="PC2",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#14263F'),
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
    )
    
    st.plotly_chart(fig_pca, use_container_width=True)

with col2:
    st.markdown("#### Proyeksi LDA 2D")
    
    # Create DataFrame for LDA
    df_lda = pd.DataFrame({
        'LD1': X_train_lda[:, 0],
        'LD2': X_train_lda[:, 1],
        'Kelas': y_train
    })
    df_lda['Nama Kelas'] = df_lda['Kelas'].map(peta_kelas)
    df_lda['Color'] = df_lda['Kelas'].map(color_palette)
    
    fig_lda = go.Figure()
    
    for kelas_id in sorted(peta_kelas.keys()):
        df_subset = df_lda[df_lda['Kelas'] == kelas_id]
        fig_lda.add_trace(go.Scatter(
            x=df_subset['LD1'],
            y=df_subset['LD2'],
            mode='markers',
            name=peta_kelas[kelas_id],
            marker=dict(
                color=color_palette[kelas_id],
                size=6,
                opacity=0.7
            )
        ))
    
    fig_lda.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="LD1",
        yaxis_title="LD2",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#14263F'),
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
    )
    
    st.plotly_chart(fig_lda, use_container_width=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ==== PREDIKSI (TABS) ====
st.markdown("---")
st.markdown("### Prediksi Cacat")

tab1, tab2 = st.tabs(["Prediksi Satu Data", "Prediksi dari CSV"])

with tab1:
    st.markdown("#### Input Fitur untuk Prediksi")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        x_minimum = st.number_input("x_minimum", value=0, step=1)
        x_maximum = st.number_input("x_maximum", value=10, step=1)
        y_minimum = st.number_input("y_minimum", value=0, step=1)
        y_maximum = st.number_input("y_maximum", value=10, step=1)
        pixels_areas = st.number_input("pixels_areas", value=100, step=1)
        x_perimeter = st.number_input("x_perimeter", value=10, step=1)
        y_perimeter = st.number_input("y_perimeter", value=10, step=1)
        sum_of_luminosity = st.number_input("sum_of_luminosity", value=10000, step=100)
        minimum_of_luminosity = st.number_input("minimum_of_luminosity", value=50, step=1)
    
    with col2:
        maximum_of_luminosity = st.number_input("maximum_of_luminosity", value=150, step=1)
        length_of_conveyer = st.number_input("length_of_conveyer", value=1400, step=10)
        typeofsteel_a300 = st.number_input("typeofsteel_a300", value=0, min_value=0, max_value=1, step=1)
        typeofsteel_a400 = st.number_input("typeofsteel_a400", value=1, min_value=0, max_value=1, step=1)
        steel_plate_thickness = st.number_input("steel_plate_thickness", value=70, step=1)
        edges_index = st.number_input("edges_index", value=0.5, format="%.4f")
        empty_index = st.number_input("empty_index", value=0.4, format="%.4f")
        square_index = st.number_input("square_index", value=0.5, format="%.4f")
        outside_x_index = st.number_input("outside_x_index", value=0.01, format="%.4f")
    
    with col3:
        edges_x_index = st.number_input("edges_x_index", value=0.6, format="%.4f")
        edges_y_index = st.number_input("edges_y_index", value=0.8, format="%.4f")
        outside_global_index = st.number_input("outside_global_index", value=1.0, format="%.4f")
        logofareas = st.number_input("logofareas", value=2.5, format="%.4f")
        log_x_index = st.number_input("log_x_index", value=1.3, format="%.4f")
        log_y_index = st.number_input("log_y_index", value=1.4, format="%.4f")
        orientation_index = st.number_input("orientation_index", value=0.1, format="%.4f")
        luminosity_index = st.number_input("luminosity_index", value=-0.13, format="%.4f")
        sigmoidofareas = st.number_input("sigmoidofareas", value=0.5, format="%.4f")
    
    if st.button("Prediksi", type="primary"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'x_minimum': [x_minimum],
            'x_maximum': [x_maximum],
            'y_minimum': [y_minimum],
            'y_maximum': [y_maximum],
            'pixels_areas': [pixels_areas],
            'x_perimeter': [x_perimeter],
            'y_perimeter': [y_perimeter],
            'sum_of_luminosity': [sum_of_luminosity],
            'minimum_of_luminosity': [minimum_of_luminosity],
            'maximum_of_luminosity': [maximum_of_luminosity],
            'length_of_conveyer': [length_of_conveyer],
            'typeofsteel_a300': [typeofsteel_a300],
            'typeofsteel_a400': [typeofsteel_a400],
            'steel_plate_thickness': [steel_plate_thickness],
            'edges_index': [edges_index],
            'empty_index': [empty_index],
            'square_index': [square_index],
            'outside_x_index': [outside_x_index],
            'edges_x_index': [edges_x_index],
            'edges_y_index': [edges_y_index],
            'outside_global_index': [outside_global_index],
            'logofareas': [logofareas],
            'log_x_index': [log_x_index],
            'log_y_index': [log_y_index],
            'orientation_index': [orientation_index],
            'luminosity_index': [luminosity_index],
            'sigmoidofareas': [sigmoidofareas]
        })
        
        # Feature engineering
        input_ft = tambah_fitur(input_data)
        
        # Scale
        input_scaled = scaler.transform(input_ft)
        
        # Predict
        pred_class = best_model.predict(input_scaled)[0]
        pred_proba = best_model.predict_proba(input_scaled)[0]
        
        # Display result
        st.markdown("#### Hasil Prediksi")
        st.success(f"**Prediksi: {peta_kelas[pred_class]}**")
        
        # Probabilitas per kelas
        st.markdown("**Probabilitas per Kelas:**")
        prob_df = pd.DataFrame({
            'Kelas': [peta_kelas[i] for i in range(len(pred_proba))],
            'Probabilitas': pred_proba
        }).sort_values('Probabilitas', ascending=False)
        
        for _, row in prob_df.iterrows():
            st.write(f"{row['Kelas']}: {format_number(row['Probabilitas']*100, 1)}%")

with tab2:
    st.markdown("#### Upload File CSV untuk Prediksi Batch")
    st.markdown("File CSV harus memiliki kolom yang sama dengan data training (27 fitur).")
    
    uploaded_file = st.file_uploader("Pilih file CSV", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df_upload = pd.read_csv(uploaded_file)
            
            st.markdown(f"**Data yang diupload: {len(df_upload)} baris**")
            st.dataframe(df_upload.head())
            
            # Validasi kolom
            expected_cols = X_test.columns.tolist()
            if not all(col in df_upload.columns for col in expected_cols):
                st.error("❌ File CSV tidak memiliki semua kolom yang diperlukan!")
                st.write("Kolom yang diperlukan:", expected_cols)
            else:
                # Reorder columns
                df_upload = df_upload[expected_cols]
                
                if st.button("Prediksi Semua Data", type="primary"):
                    # Feature engineering
                    df_upload_ft = tambah_fitur(df_upload)
                    
                    # Scale
                    df_upload_scaled = scaler.transform(df_upload_ft)
                    
                    # Predict
                    predictions = best_model.predict(df_upload_scaled)
                    predictions_proba = best_model.predict_proba(df_upload_scaled)
                    
                    # Add predictions to dataframe
                    df_upload['Prediksi_ID'] = predictions
                    df_upload['Prediksi_Nama'] = [peta_kelas[p] for p in predictions]
                    
                    # Add max probability
                    df_upload['Probabilitas'] = predictions_proba.max(axis=1)
                    
                    st.markdown("#### Hasil Prediksi")
                    st.dataframe(df_upload)
                    
                    # Download result
                    csv_buffer = BytesIO()
                    df_upload.to_csv(csv_buffer, index=False)
                    csv_buffer.seek(0)
                    
                    st.download_button(
                        label="Download Hasil Prediksi (CSV)",
                        data=csv_buffer,
                        file_name="hasil_prediksi.csv",
                        mime="text/csv"
                    )
                    
                    # Summary
                    st.markdown("#### Ringkasan Prediksi")
                    summary = df_upload['Prediksi_Nama'].value_counts()
                    st.bar_chart(summary)
                    
        except Exception as e:
            st.error(f"❌ Error saat memproses file: {str(e)}")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #A9B4C2; font-size: 14px;'>"
    "Dashboard Klasifikasi Cacat Pelat Baja | Dataset: UCI Steel Plates Faults"
    "</p>",
    unsafe_allow_html=True
)
