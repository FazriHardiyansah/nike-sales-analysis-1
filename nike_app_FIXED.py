import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Nike Sales Predictor",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# DARK MODE GLOBAL CSS  (persis seperti gambar)
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global background ── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .main {
    background-color: #1a1a2e !important;
    color: #e0e0e0 !important;
}
[data-testid="stSidebar"] {
    background-color: #16213e !important;
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

/* ── Hide default Streamlit header ── */
header[data-testid="stHeader"] { background: transparent !important; }

/* ── Card / form box ── */
.card {
    background: #16213e;
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
    border: 1px solid #0f3460;
}

/* ── App header ── */
.app-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 1.4rem 1.8rem;
    background: #16213e;
    border-radius: 14px;
    margin-bottom: 1.4rem;
    border-left: 5px solid #e94560;
}
.app-header h1 {
    font-size: 1.8rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0;
}
.app-header span { font-size: 2rem; }

/* ── Section label (like "Gender:", "Umur:") ── */
.field-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: #a0a8c0;
    margin-bottom: 4px;
    letter-spacing: 0.03em;
}

/* ── Streamlit widgets dark override ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div > input,
[data-testid="stTextInput"] > div > div > input {
    background-color: #0f3460 !important;
    border: 1px solid #1a4a8a !important;
    border-radius: 8px !important;
    color: #ffffff !important;
    font-size: 1rem !important;
}
[data-testid="stSlider"] .stSlider { color: #e0e0e0; }
div[data-baseweb="slider"] [role="slider"] {
    background: #e94560 !important;
    border-color: #e94560 !important;
}
div[data-baseweb="slider"] [data-testid="stSliderTrackFill"] {
    background: #e94560 !important;
}

/* ── Primary button ── */
[data-testid="stButton"] > button {
    background: #e94560 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    padding: 0.6rem 2rem !important;
    width: 100%;
    transition: opacity .2s;
}
[data-testid="stButton"] > button:hover { opacity: 0.88; }

/* ── Result box ── */
.result-box {
    background: #0f3460;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-top: 1rem;
    border: 1px solid #e94560;
    text-align: center;
}
.result-title { font-size: 0.85rem; color: #a0a8c0; margin-bottom: 4px; }
.result-value { font-size: 2rem; font-weight: 800; color: #ffffff; }
.result-badge-high {
    display:inline-block; background:#22c55e; color:#fff;
    border-radius:30px; padding:6px 22px; font-weight:700; font-size:1rem;
}
.result-badge-low {
    display:inline-block; background:#e94560; color:#fff;
    border-radius:30px; padding:6px 22px; font-weight:700; font-size:1rem;
}

/* ── Metric cards ── */
.metric-row { display:flex; gap:1rem; margin-bottom:1rem; flex-wrap:wrap; }
.metric-card {
    flex:1; min-width:130px; background:#0f3460; border-radius:12px;
    padding:1rem; text-align:center; border:1px solid #1a4a8a;
}
.metric-card .mc-label { font-size:0.78rem; color:#a0a8c0; }
.metric-card .mc-value { font-size:1.5rem; font-weight:800; color:#e94560; }

/* ── Tab styling ── */
[data-testid="stTabs"] [role="tablist"] {
    background:#16213e; border-radius:10px; padding:4px;
}
[data-testid="stTabs"] [role="tab"] {
    color:#a0a8c0 !important; font-weight:600;
    border-radius:8px !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background:#e94560 !important; color:#fff !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Divider ── */
hr { border-color: #0f3460 !important; }

/* ── Info / success / warning boxes ── */
[data-testid="stAlert"] {
    background: #0f3460 !important; border-radius: 10px !important;
    border: 1px solid #1a4a8a !important; color: #e0e0e0 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MATPLOTLIB DARK THEME
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#16213e",
    "axes.facecolor":    "#0f3460",
    "axes.edgecolor":    "#1a4a8a",
    "axes.labelcolor":   "#e0e0e0",
    "xtick.color":       "#a0a8c0",
    "ytick.color":       "#a0a8c0",
    "text.color":        "#e0e0e0",
    "grid.color":        "#1a4a8a",
    "axes.grid":         True,
    "legend.facecolor":  "#16213e",
    "legend.edgecolor":  "#1a4a8a",
})
ACCENT   = "#e94560"
ACCENT2  = "#4cc9f0"
PALETTE  = [ACCENT, ACCENT2, "#f72585", "#7209b7", "#3a0ca3", "#4361ee"]

# ─────────────────────────────────────────────
# APP HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <span>👟</span>
  <h1>Analisis &amp; Prediksi Penjualan Nike U.S. (2020–2021)</h1>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — UPLOAD (OPSIONAL)
# ─────────────────────────────────────────────
import os
DEFAULT_CSV = "Nike Dataset.csv"

with st.sidebar:
    st.markdown("## 📂 Dataset")

    default_exists = os.path.exists(DEFAULT_CSV)

    if default_exists:
        st.success(f"✅ Dataset default ditemukan: {DEFAULT_CSV}")
    else:
        st.warning("⚠️ File default tidak ditemukan. Silakan upload CSV di bawah.")

    uploaded_file = st.file_uploader(
        "📤 Upload CSV lain (opsional)",
        type=["csv"],
        help="Biarkan kosong untuk memakai Nike Dataset.csv di folder yang sama"
    )

    if uploaded_file:
        st.info("📌 Memakai file yang di-upload.")
    elif default_exists:
        st.info(f"📌 Memakai file default: {DEFAULT_CSV}")

    st.markdown("---")
    st.markdown("""
    **Panduan:**
    1. Simpan `Nike Dataset.csv` di folder yang sama dengan app ini
    2. App otomatis load tanpa perlu upload manual
    3. Atau upload CSV lain untuk ganti dataset
    4. Gunakan tab **Prediksi** untuk input manual

    🔗 [Link Dataset Kaggle](https://www.kaggle.com/datasets/nikolaireeds/nike-us-sales-dataset)
    """)

# ─────────────────────────────────────────────
# LOAD & PREPROCESS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    # Bersihkan kolom uang ($ , )
    for col in df.columns:
        if df[col].dtype == object:
            samp = df[col].dropna().astype(str).str.strip()
            if samp.str.startswith("$").any():
                df[col] = (df[col].astype(str)
                           .str.replace("$", "", regex=False)
                           .str.replace(",", "", regex=False)
                           .str.strip())
                df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse tanggal
    date_col = next((c for c in df.columns
                     if any(k in c.lower() for k in ["date", "invoice"])), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["Year"]      = df[date_col].dt.year
        df["Month"]     = df[date_col].dt.month
        df["YearMonth"] = df[date_col].dt.to_period("M").astype(str)

    # Missing value
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    df = df.drop_duplicates().reset_index(drop=True)

    # Deteksi kolom penting
    target_col = next((c for c in df.columns
                       if "total" in c.lower() and "sale" in c.lower()), None)
    units_col  = next((c for c in df.columns
                       if "unit" in c.lower() and "sold" in c.lower()), None)
    price_col  = next((c for c in df.columns
                       if "price" in c.lower()), None)
    region_col = next((c for c in ["Region", "State"] if c in df.columns), None)

    # Encoding
    cat_features = [c for c in ["Retailer", region_col, "Product", "Sales Method"]
                    if c and c in df.columns]
    label_encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    return df, target_col, units_col, price_col, region_col, cat_features, label_encoders

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────

# Tentukan sumber data: upload atau file default
if uploaded_file:
    data_source = uploaded_file
elif os.path.exists(DEFAULT_CSV):
    data_source = DEFAULT_CSV
else:
    st.markdown("""
    <div class="card" style="text-align:center; padding:3rem;">
        <div style="font-size:4rem;">👆</div>
        <h2 style="color:#fff; margin-top:1rem;">Dataset Tidak Ditemukan</h2>
        <p style="color:#a0a8c0;">
            Simpan file <b>Nike Dataset.csv</b> di folder yang sama dengan app ini,
            atau upload CSV lewat sidebar kiri.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Load data
with st.spinner("Memuat dan memproses data..."):
    df, target_col, units_col, price_col, region_col, cat_features, label_encoders = load_data(data_source)

if not target_col:
    st.error("Kolom 'Total Sales' tidak ditemukan. Pastikan dataset yang diupload benar.")
    st.stop()

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊  EDA & Visualisasi",
    "🔧  Preprocessing",
    "📈  Regresi",
    "🏷️  Klasifikasi",
    "🎯  Prediksi Interaktif"
])

# ══════════════════════════════════════════════
# TAB 1 — EDA
# ══════════════════════════════════════════════
with tab1:
    st.markdown("### 📊 Exploratory Data Analysis")

    # KPI row
    med_sales = df[target_col].median()
    total_sales = df[target_col].sum()
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card"><div class="mc-label">Total Baris</div>
            <div class="mc-value">{len(df):,}</div></div>
        <div class="metric-card"><div class="mc-label">Total Kolom</div>
            <div class="mc-value">{len(df.columns)}</div></div>
        <div class="metric-card"><div class="mc-label">Total Sales</div>
            <div class="mc-value">${total_sales/1e6:.1f}M</div></div>
        <div class="metric-card"><div class="mc-label">Median Sales</div>
            <div class="mc-value">${med_sales:,.0f}</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🔍 Preview Data")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("#### 📋 Statistik Deskriptif")
    st.dataframe(df.describe(), use_container_width=True)

    # Tren bulanan
    if "YearMonth" in df.columns:
        st.markdown("#### 📅 Tren Total Penjualan per Bulan")
        monthly = df.groupby("YearMonth")[target_col].sum().reset_index()
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(monthly["YearMonth"], monthly[target_col],
                marker="o", color=ACCENT, linewidth=2.5, markersize=7)
        ax.fill_between(range(len(monthly)), monthly[target_col],
                        alpha=0.15, color=ACCENT)
        ax.set_xticks(range(len(monthly)))
        ax.set_xticklabels(monthly["YearMonth"], rotation=45, ha="right")
        ax.set_title("Tren Total Sales per Bulan (2020–2021)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Periode"); ax.set_ylabel("Total Sales ($)")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    c1, c2 = st.columns(2)

    if "Retailer" in df.columns:
        with c1:
            st.markdown("#### 🏪 Total Sales per Retailer")
            ret = (df.groupby("Retailer")[target_col].sum()
                   .sort_values(ascending=True).reset_index())
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            bars = ax2.barh(ret["Retailer"], ret[target_col], color=ACCENT, edgecolor="none")
            ax2.bar_label(bars, fmt="$%.0f", label_type="edge",
                          color="#e0e0e0", padding=4, fontsize=8)
            ax2.set_title("Total Sales per Retailer", fontsize=12, fontweight="bold")
            plt.tight_layout(); st.pyplot(fig2); plt.close()

    if region_col:
        with c2:
            st.markdown(f"#### 🗺️ Total Sales per {region_col}")
            reg = (df.groupby(region_col)[target_col].sum()
                   .sort_values(ascending=True).tail(10).reset_index())
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            ax3.barh(reg[region_col], reg[target_col], color=ACCENT2, edgecolor="none")
            ax3.set_title(f"Top Sales per {region_col}", fontsize=12, fontweight="bold")
            plt.tight_layout(); st.pyplot(fig3); plt.close()

    if "Sales Method" in df.columns:
        st.markdown("#### 💳 Distribusi Total Sales per Sales Method")
        fig4, ax4 = plt.subplots(figsize=(9, 4))
        groups = df.groupby("Sales Method")[target_col].apply(list)
        colors = PALETTE[:len(groups)]
        parts = ax4.violinplot([g for g in groups], showmedians=True)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col); pc.set_alpha(0.7)
        ax4.set_xticks(range(1, len(groups)+1))
        ax4.set_xticklabels(groups.index, fontsize=10)
        ax4.set_title("Distribusi Total Sales per Sales Method", fontsize=12, fontweight="bold")
        plt.tight_layout(); st.pyplot(fig4); plt.close()

    st.markdown("#### 🌡️ Heatmap Korelasi")
    num_df = df.select_dtypes(include=np.number).drop(
        columns=[c for c in ["Year","Month"] if c in df.columns], errors="ignore")
    fig5, ax5 = plt.subplots(figsize=(8, 5))
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    sns.heatmap(num_df.corr(), annot=True, cmap="RdBu_r", fmt=".2f",
                mask=mask, ax=ax5, linewidths=0.5, linecolor="#0f3460",
                cbar_kws={"shrink": 0.8})
    ax5.set_title("Korelasi Antar Variabel Numerik", fontsize=12, fontweight="bold")
    plt.tight_layout(); st.pyplot(fig5); plt.close()

# ══════════════════════════════════════════════
# TAB 2 — PREPROCESSING
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### 🔧 Hasil Preprocessing Data")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ✅ Missing Value (setelah cleaning)")
        mv = pd.DataFrame({
            "Kolom": df.columns,
            "Missing": df.isnull().sum().values,
            "Tipe Data": df.dtypes.astype(str).values
        })
        st.dataframe(mv, use_container_width=True)

    with c2:
        st.markdown("#### 🔤 Kolom Encoding Kategorikal")
        enc_cols = [c for c in df.columns if c.endswith("_enc")]
        if enc_cols:
            st.dataframe(df[enc_cols].head(15), use_container_width=True)
        else:
            st.info("Tidak ada kolom encoding ditemukan.")

    st.markdown("#### 📦 Distribusi Label Encoding per Kolom")
    for col in cat_features:
        if col in label_encoders:
            le = label_encoders[col]
            mapping = pd.DataFrame({
                "Label Asli": le.classes_,
                "Nilai Encoding": range(len(le.classes_))
            })
            with st.expander(f"🔑 Encoding: {col}"):
                st.dataframe(mapping, use_container_width=True)

    st.markdown("#### 📊 Distribusi Variabel Numerik")
    num_cols = [c for c in [price_col, units_col, target_col] if c]
    if num_cols:
        fig6, axes = plt.subplots(1, len(num_cols), figsize=(5*len(num_cols), 4))
        if len(num_cols) == 1: axes = [axes]
        for ax, col in zip(axes, num_cols):
            ax.hist(df[col].dropna(), bins=30, color=ACCENT, edgecolor="none", alpha=0.85)
            ax.set_title(col, fontsize=11, fontweight="bold")
            ax.set_xlabel("Nilai"); ax.set_ylabel("Frekuensi")
        plt.tight_layout(); st.pyplot(fig6); plt.close()

# ══════════════════════════════════════════════
# TAB 3 — REGRESI
# ══════════════════════════════════════════════
with tab3:
    st.markdown("### 📈 Model Regresi — Prediksi Total Sales")

    enc_cols  = [c for c in df.columns if c.endswith("_enc")]
    num_feats = [c for c in [price_col, units_col] if c]
    feat_reg  = enc_cols + num_feats

    X = df[feat_reg].dropna()
    y = df.loc[X.index, target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with st.spinner("Melatih Linear Regression & Random Forest..."):
        lin = LinearRegression().fit(X_train, y_train)
        rf  = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train, y_train)
        st.session_state["rf_reg"]       = rf
        st.session_state["feat_reg"]     = feat_reg
        st.session_state["label_encoders"] = label_encoders

    yp_lin = lin.predict(X_test)
    yp_rf  = rf.predict(X_test)

    def reg_eval(yt, yp):
        return {
            "MAE":  mean_absolute_error(yt, yp),
            "RMSE": np.sqrt(mean_squared_error(yt, yp)),
            "R²":   r2_score(yt, yp)
        }

    ml = reg_eval(y_test, yp_lin)
    mr = reg_eval(y_test, yp_rf)

    st.markdown("#### 📊 Perbandingan Evaluasi Regresi")
    met_df = pd.DataFrame([ml, mr], index=["Linear Regression", "Random Forest Regressor"])
    st.dataframe(met_df.style.format({"MAE":"{:,.2f}","RMSE":"{:,.2f}","R²":"{:.4f}"}),
                 use_container_width=True)

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card"><div class="mc-label">MAE (RF)</div>
            <div class="mc-value">${mr['MAE']:,.0f}</div></div>
        <div class="metric-card"><div class="mc-label">RMSE (RF)</div>
            <div class="mc-value">${mr['RMSE']:,.0f}</div></div>
        <div class="metric-card"><div class="mc-label">R² (RF)</div>
            <div class="mc-value">{mr['R²']:.4f}</div></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🎯 Actual vs Predicted (Random Forest)")
        fig7, ax7 = plt.subplots(figsize=(6, 5))
        ax7.scatter(y_test, yp_rf, alpha=0.45, color=ACCENT, s=20, label="Prediksi RF")
        lim = [y_test.min(), y_test.max()]
        ax7.plot(lim, lim, "--", color=ACCENT2, linewidth=1.8, label="Garis Ideal")
        ax7.set_xlabel("Actual"); ax7.set_ylabel("Predicted")
        ax7.set_title("Actual vs Predicted (RF Regressor)", fontweight="bold")
        ax7.legend()
        plt.tight_layout(); st.pyplot(fig7); plt.close()

    with c2:
        st.markdown("#### 🔑 Feature Importance")
        imp = pd.Series(rf.feature_importances_, index=feat_reg).sort_values()
        fig8, ax8 = plt.subplots(figsize=(6, 5))
        colors_imp = [ACCENT if v == imp.max() else ACCENT2 for v in imp.values]
        ax8.barh(imp.index, imp.values, color=colors_imp, edgecolor="none")
        ax8.set_title("Feature Importance (RF Regressor)", fontweight="bold")
        ax8.set_xlabel("Importance")
        plt.tight_layout(); st.pyplot(fig8); plt.close()

# ══════════════════════════════════════════════
# TAB 4 — KLASIFIKASI
# ══════════════════════════════════════════════
with tab4:
    st.markdown("### 🏷️ Model Klasifikasi — Kategori Performa Penjualan")
    st.info(f"Threshold (median Total Sales): **${df[target_col].median():,.2f}**  →  ≥ threshold = **Tinggi**, < threshold = **Rendah**")

    threshold = df[target_col].median()
    df["Performa"] = np.where(df[target_col] >= threshold, "Tinggi", "Rendah")
    le_perf = LabelEncoder()
    df["Performa_enc"] = le_perf.fit_transform(df["Performa"])

    enc_cols  = [c for c in df.columns if c.endswith("_enc") and c != "Performa_enc"]
    num_feats = [c for c in [price_col, units_col] if c]
    feat_clf  = enc_cols + num_feats

    Xc = df[feat_clf].dropna()
    yc = df.loc[Xc.index, "Performa_enc"]
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        Xc, yc, test_size=0.2, random_state=42, stratify=yc)

    with st.spinner("Melatih Decision Tree & Random Forest Classifier..."):
        dt  = DecisionTreeClassifier(max_depth=6, random_state=42).fit(Xc_tr, yc_tr)
        rfc = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(Xc_tr, yc_tr)
        st.session_state["rfc"]       = rfc
        st.session_state["le_perf"]   = le_perf
        st.session_state["feat_clf"]  = feat_clf
        st.session_state["threshold"] = threshold

    yp_dt  = dt.predict(Xc_te)
    yp_rfc = rfc.predict(Xc_te)

    def clf_eval(yt, yp, name):
        return {
            "Model": name,
            "Accuracy":  accuracy_score(yt, yp),
            "Precision": precision_score(yt, yp, zero_division=0),
            "Recall":    recall_score(yt, yp, zero_division=0),
            "F1-Score":  f1_score(yt, yp, zero_division=0),
        }

    me_dt  = clf_eval(yc_te, yp_dt,  "Decision Tree")
    me_rfc = clf_eval(yc_te, yp_rfc, "Random Forest Classifier")

    st.markdown("#### 📊 Perbandingan Evaluasi Klasifikasi")
    clf_df = pd.DataFrame([me_dt, me_rfc]).set_index("Model")
    st.dataframe(clf_df.style.format("{:.4f}"), use_container_width=True)

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card"><div class="mc-label">Accuracy</div>
            <div class="mc-value">{me_rfc['Accuracy']:.4f}</div></div>
        <div class="metric-card"><div class="mc-label">Precision</div>
            <div class="mc-value">{me_rfc['Precision']:.4f}</div></div>
        <div class="metric-card"><div class="mc-label">Recall</div>
            <div class="mc-value">{me_rfc['Recall']:.4f}</div></div>
        <div class="metric-card"><div class="mc-label">F1-Score</div>
            <div class="mc-value">{me_rfc['F1-Score']:.4f}</div></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🗂️ Confusion Matrix (Random Forest)")
        cm = confusion_matrix(yc_te, yp_rfc)
        fig9, ax9 = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d",
                    cmap=sns.color_palette(["#0f3460", "#e94560"], as_cmap=True),
                    xticklabels=le_perf.classes_, yticklabels=le_perf.classes_,
                    linewidths=1, linecolor="#16213e", ax=ax9)
        ax9.set_xlabel("Predicted", fontsize=10)
        ax9.set_ylabel("Actual",    fontsize=10)
        ax9.set_title("Confusion Matrix (RF Classifier)", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig9); plt.close()

    with c2:
        st.markdown("#### 📋 Classification Report (Random Forest)")
        rpt = classification_report(yc_te, yp_rfc,
                                    target_names=le_perf.classes_, output_dict=True)
        st.dataframe(pd.DataFrame(rpt).T.style.format("{:.4f}"), use_container_width=True)

# ══════════════════════════════════════════════
# TAB 5 — PREDIKSI INTERAKTIF
# ══════════════════════════════════════════════
with tab5:
    st.markdown("### 🎯 Prediksi Total Sales — Input Manual")
    st.markdown('<div class="card">', unsafe_allow_html=True)

    # ── Row 1
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="field-label">Retailer:</div>', unsafe_allow_html=True)
        retailer_list = sorted(df["Retailer"].unique()) if "Retailer" in df.columns else ["N/A"]
        sel_retailer  = st.selectbox("Retailer", retailer_list, label_visibility="collapsed")

    with col2:
        st.markdown(f'<div class="field-label">{region_col or "Region"}:</div>', unsafe_allow_html=True)
        region_list = sorted(df[region_col].unique()) if region_col else ["N/A"]
        sel_region  = st.selectbox(f"{region_col}", region_list, label_visibility="collapsed")

    # ── Row 2
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="field-label">Produk:</div>', unsafe_allow_html=True)
        product_list = sorted(df["Product"].unique()) if "Product" in df.columns else ["N/A"]
        sel_product  = st.selectbox("Produk", product_list, label_visibility="collapsed")

    with col4:
        st.markdown('<div class="field-label">Sales Method:</div>', unsafe_allow_html=True)
        method_list = sorted(df["Sales Method"].unique()) if "Sales Method" in df.columns else ["N/A"]
        sel_method  = st.selectbox("Sales Method", method_list, label_visibility="collapsed")

    # ── Price slider
    st.markdown('<div class="field-label">Price per Unit ($):</div>', unsafe_allow_html=True)
    p_min = float(df[price_col].min()) if price_col else 10.0
    p_max = float(df[price_col].max()) if price_col else 500.0
    p_med = float(df[price_col].median()) if price_col else 50.0
    sel_price = st.slider("Price per Unit", min_value=p_min, max_value=p_max,
                          value=p_med, step=1.0, label_visibility="collapsed")

    # ── Units Sold input
    st.markdown('<div class="field-label">Units Sold:</div>', unsafe_allow_html=True)
    u_min = int(df[units_col].min()) if units_col else 0
    u_max = int(df[units_col].max()) if units_col else 1000
    u_med = int(df[units_col].median()) if units_col else 100
    sel_units = st.number_input("Units Sold", min_value=u_min, max_value=u_max,
                                value=u_med, step=1, label_visibility="collapsed")

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Tombol prediksi
    if st.button("🔮  Prediksi Total Sales"):
        # Build input row
        mapping_cols = {
            "Retailer":      sel_retailer,
            region_col:      sel_region,
            "Product":       sel_product,
            "Sales Method":  sel_method,
        }
        input_data = {}
        for col_name, val in mapping_cols.items():
            if col_name and col_name in label_encoders:
                try:
                    input_data[col_name + "_enc"] = label_encoders[col_name].transform([val])[0]
                except Exception:
                    input_data[col_name + "_enc"] = 0
        if price_col:  input_data[price_col] = sel_price
        if units_col:  input_data[units_col]  = sel_units

        input_df = pd.DataFrame([input_data])

        # Regresi
        rf_model = st.session_state.get("rf_reg")
        f_reg    = st.session_state.get("feat_reg", [])
        if rf_model and f_reg:
            for c in f_reg:
                if c not in input_df.columns:
                    input_df[c] = 0
            pred_sales = rf_model.predict(input_df[f_reg])[0]
        else:
            pred_sales = sel_price * sel_units

        # Klasifikasi
        rfc_model = st.session_state.get("rfc")
        f_clf     = st.session_state.get("feat_clf", [])
        le_p      = st.session_state.get("le_perf")
        thr       = st.session_state.get("threshold", df[target_col].median())

        if rfc_model and f_clf and le_p:
            for c in f_clf:
                if c not in input_df.columns:
                    input_df[c] = 0
            pred_cls   = rfc_model.predict(input_df[f_clf])[0]
            pred_label = le_p.inverse_transform([pred_cls])[0]
        else:
            pred_label = "Tinggi" if pred_sales >= thr else "Rendah"

        badge = ("result-badge-high" if pred_label == "Tinggi" else "result-badge-low")

        st.markdown(f"""
        <div class="result-box">
            <div style="display:flex; justify-content:space-around; flex-wrap:wrap; gap:1.5rem;">
                <div>
                    <div class="result-title">💰 Prediksi Total Sales</div>
                    <div class="result-value">${pred_sales:,.2f}</div>
                </div>
                <div>
                    <div class="result-title">🏷️ Kategori Performa</div>
                    <div style="margin-top:8px;">
                        <span class="{badge}">{pred_label}</span>
                    </div>
                </div>
                <div>
                    <div class="result-title">📦 Units Sold</div>
                    <div class="result-value">{sel_units:,}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if pred_label == "Tinggi":
            st.success("✅ Kombinasi ini diprediksi menghasilkan performa penjualan **TINGGI**!")
        else:
            st.warning("⚠️ Kombinasi ini diprediksi menghasilkan performa penjualan **RENDAH**.")

# ── Footer
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#a0a8c0; font-size:0.8rem;'>
    👟 Nike U.S. Sales Analysis Dashboard &nbsp;|&nbsp;
    Dataset: Kaggle Nike US Sales 2020–2021 &nbsp;|&nbsp;
    Metode: CRISP-DM + Random Forest
</p>
""", unsafe_allow_html=True)
