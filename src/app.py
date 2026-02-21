# ─────────────────────────────────────────────────────────────────────────────
# app.py  ·  Breach Risk Explorer  ·  Master's Project
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io, zipfile, os, time
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ══════════════════════════════════════════════════════════════════════════════
# 1. PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Breach Risk Explorer",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# 2. GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif !important;
}
.stApp { background: #f4f6fb; }

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}
[data-testid="stSidebar"] * { color: #1e293b !important; }

.hero-title {
    font-size: 2rem; font-weight: 700; color: #1e293b;
    letter-spacing: -0.5px; margin-bottom: 0.15rem;
}
.hero-sub { font-size: 0.92rem; color: #64748b; font-weight: 400; }
.hero-badge {
    display: inline-block; background: #ede9fe; color: #4f46e5;
    border-radius: 6px; padding: 2px 10px; font-size: 0.75rem;
    font-weight: 600; letter-spacing: 0.5px;
    text-transform: uppercase; margin-bottom: 0.6rem;
}

[data-testid="stMetric"] {
    background: #ffffff; border-radius: 12px;
    padding: 1.1rem 1.3rem; border: 1px solid #e2e8f0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
[data-testid="stMetricLabel"] {
    color: #64748b !important; font-size: 0.78rem !important;
    font-weight: 500 !important; text-transform: uppercase; letter-spacing: 0.5px;
}
[data-testid="stMetricValue"]  { color: #1e293b !important; font-size: 1.7rem !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"]  { color: #10b981 !important; font-weight: 500 !important; }

.stTabs [data-baseweb="tab-list"] {
    background: #ffffff; border-radius: 10px;
    padding: 5px 8px; gap: 6px;
    border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 7px; color: #64748b;
    font-weight: 500; font-size: 0.85rem;
    padding: 6px 18px; letter-spacing: 0.1px;
}
.stTabs [data-baseweb="tab"]:hover { background: #f1f5f9; color: #1e293b; }
.stTabs [aria-selected="true"] {
    background: #4f46e5 !important; color: #ffffff !important; font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab-border"]    { display: none !important; }

.sec-title {
    font-size: 1.05rem; font-weight: 600; color: #1e293b;
    margin-bottom: 1rem; padding-bottom: 0.5rem;
    border-bottom: 2px solid #e2e8f0;
}
.sec-label {
    font-size: 0.75rem; font-weight: 600; color: #4f46e5;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.3rem;
}

[data-testid="stFileUploader"] {
    background: #f8faff; border: 1.5px dashed #a5b4fc;
    border-radius: 10px; padding: 0.5rem; transition: all 0.2s;
}
[data-testid="stFileUploader"]:hover { border-color: #4f46e5; background: #ede9fe22; }

.badge-ok {
    display: inline-block; background: #d1fae5; color: #065f46;
    border-radius: 6px; padding: 3px 10px; font-size: 0.75rem; font-weight: 600;
}
.badge-warn {
    display: inline-block; background: #fef3c7; color: #92400e;
    border-radius: 6px; padding: 3px 10px; font-size: 0.75rem; font-weight: 600;
}

.insight-box {
    background: #f8faff; border-radius: 10px;
    padding: 1rem 1.2rem; border: 1px solid #c7d2fe;
    font-size: 0.85rem; color: #3730a3; line-height: 1.7;
}
.insight-box strong { color: #1e293b; }

.ml-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #0891b2 100%);
    border-radius: 10px; padding: 1rem 1.4rem;
    color: white; font-size: 0.85rem; font-weight: 500; margin-bottom: 1rem;
}

hr { border-color: #e2e8f0 !important; margin: 1.2rem 0 !important; }

[data-testid="stDataFrame"] {
    border-radius: 10px; border: 1px solid #e2e8f0; overflow: hidden;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# 3. CHART THEME
# ══════════════════════════════════════════════════════════════════════════════
CHART = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,1)",
    font=dict(color="#1e293b", family="Inter, sans-serif", size=12),
    margin=dict(l=20, r=20, t=50, b=20),
    coloraxis_showscale=False,
)
PALETTE = ["#4f46e5","#0891b2","#10b981","#f59e0b","#ef4444","#8b5cf6","#06b6d4","#84cc16"]

# ══════════════════════════════════════════════════════════════════════════════
# 4. DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

# ── UPDATED: cloud-safe path resolution ──────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_default():
    # __file__ always points to app.py itself — works locally AND on cloud
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        # 1. Real project data (local: src/../data/processed/)
        os.path.join(base, "..", "data", "processed", "kaggle_cleaned.csv"),
        # 2. Cloud fallback: data/ subfolder next to app.py
        os.path.join(base, "data", "kaggle_cleaned.csv"),
        # 3. Bundled sample sitting right next to app.py (always present on cloud)
        os.path.join(base, "sample_breach_dataset.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return pd.read_csv(p), os.path.basename(p)
    return None, None


@st.cache_data(show_spinner=False)
def read_uploaded(file_bytes: bytes, filename: str):
    ext = filename.rsplit(".", 1)[-1].lower()
    buf = io.BytesIO(file_bytes)
    try:
        if ext == "csv":           return pd.read_csv(buf)
        if ext in ("xls","xlsx"):  return pd.read_excel(buf)
        if ext == "json":          return pd.read_json(buf)
        if ext == "parquet":       return pd.read_parquet(buf)
        if ext == "zip":
            with zipfile.ZipFile(buf) as z:
                csvs = [n for n in z.namelist() if n.endswith(".csv")]
                return pd.read_csv(z.open(csvs[0])) if csvs else None
    except Exception as e:
        st.error(f"Parse error: {e}")
    return None


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(how="all").dropna(axis=1, how="all")
    for col in df.columns:
        if "year" in col.lower():
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[df[col].gt(1900) | df[col].isna()]
    for col in df.select_dtypes(include="object").columns:
        df = df[df[col] != "0"]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def run_ml_analysis(df_bytes: bytes):
    df = pd.read_json(io.BytesIO(df_bytes), orient="records")
    results = {}
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    all_cols = num_cols + cat_cols

    df_enc = df[all_cols].copy()
    for c in cat_cols:
        le = LabelEncoder()
        df_enc[c] = le.fit_transform(df_enc[c].astype(str))
    df_enc = df_enc.fillna(df_enc.median(numeric_only=True))

    # Feature Importance
    if len(all_cols) >= 2:
        target_col   = cat_cols[0] if cat_cols else num_cols[-1]
        feature_cols = [c for c in all_cols if c != target_col]
        X = df_enc[feature_cols].values
        y = df_enc[target_col].values
        model = (RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)
                 if len(np.unique(y)) <= 20
                 else RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1))
        model.fit(X, y)
        results["feature_importance"] = {
            "features":    feature_cols,
            "importances": model.feature_importances_.tolist(),
            "target":      target_col,
            "model_type":  "Classifier" if hasattr(model, "classes_") else "Regressor",
            "n_classes":   int(len(np.unique(y))),
        }

    # PCA + K-Means
    if len(num_cols) >= 2:
        X_num    = df_enc[num_cols].values
        X_scaled = StandardScaler().fit_transform(X_num)
        k        = min(4, len(df) // 5) if len(df) >= 20 else 2
        clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
        pca      = PCA(n_components=2)
        coords   = pca.fit_transform(X_scaled)
        results["clustering"] = {
            "pca_x":     coords[:, 0].tolist(),
            "pca_y":     coords[:, 1].tolist(),
            "cluster":   clusters.tolist(),
            "var_exp":   pca.explained_variance_ratio_.tolist(),
            "k":         k,
            "n_samples": len(df),
        }

    # Correlation
    if len(num_cols) >= 2:
        corr = df_enc[num_cols].corr().round(3)
        results["correlation"] = {
            "matrix": corr.values.tolist(),
            "cols":   num_cols,
        }

    return results


def health_row(df):
    cells = df.shape[0] * df.shape[1]
    miss  = df.isnull().sum().sum()
    comp  = round((1 - miss / max(cells, 1)) * 100, 1)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows",           f"{df.shape[0]:,}")
    c2.metric("Columns",         df.shape[1])
    c3.metric("Completeness",    f"{comp}%")
    c4.metric("Duplicate Rows",  int(df.duplicated().sum()))


def col_profile(df):
    rows = []
    for col in df.columns:
        rows.append({
            "Column": col,
            "Type":   str(df[col].dtype),
            "Nulls":  int(df[col].isnull().sum()),
            "Unique": int(df[col].nunique()),
            "Sample": str(df[col].dropna().iloc[0]) if df[col].dropna().size else "—",
        })
    st.dataframe(
        pd.DataFrame(rows), use_container_width=True, hide_index=True,
        column_config={
            "Nulls":  st.column_config.ProgressColumn("Nulls",  max_value=len(df), format="%d"),
            "Unique": st.column_config.NumberColumn("Unique Values"),
        },
    )

# ══════════════════════════════════════════════════════════════════════════════
# 5. SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## Risk Explorer")
    st.markdown("---")

    st.markdown('<div class="sec-label">Load Dataset</div>', unsafe_allow_html=True)
    st.caption("CSV · Excel · JSON · Parquet · ZIP")

    uploaded = st.file_uploader(
        "Upload dataset",
        type=["csv","xlsx","xls","json","parquet","zip"],
        label_visibility="collapsed",
    )

    df_raw, src_label = None, ""

    if uploaded:
        fb     = uploaded.read()
        df_raw = read_uploaded(fb, uploaded.name)
        if df_raw is not None:
            src_label = uploaded.name
            st.markdown(f'<span class="badge-ok">Loaded: {uploaded.name}</span>',
                        unsafe_allow_html=True)
            st.session_state["active_bytes"] = df_raw.to_json(orient="records").encode()
            st.session_state["active_src"]   = src_label
        else:
            st.markdown('<span class="badge-warn">Could not parse file</span>',
                        unsafe_allow_html=True)
    else:
        if "active_bytes" not in st.session_state:
            df_default, lbl = load_default()
            if df_default is not None:
                st.session_state["active_bytes"] = df_default.to_json(orient="records").encode()
                st.session_state["active_src"]   = lbl

        if "active_bytes" in st.session_state:
            df_raw    = pd.read_json(io.BytesIO(st.session_state["active_bytes"]), orient="records")
            src_label = st.session_state.get("active_src", "dataset.csv")
            st.markdown(f'<span class="badge-ok">Default: {src_label}</span>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-warn">No dataset found</span>',
                        unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="sec-label">Project Phases</div>', unsafe_allow_html=True)
    for ph in ["Phase 1: Data Cleaning","Phase 2: Exploratory Analysis",
               "Phase 3: ML Modeling","Phase 4: Dashboard"]:
        st.markdown(f"&#10003; {ph}")

    if df_raw is not None:
        df_c = basic_clean(df_raw)
        st.markdown("---")
        st.markdown('<div class="sec-label">Active Dataset</div>', unsafe_allow_html=True)
        st.caption(f"`{src_label}`")
        st.caption(f"{df_c.shape[0]:,} rows  ·  {df_c.shape[1]} columns")

# ══════════════════════════════════════════════════════════════════════════════
# 6. GUARD
# ══════════════════════════════════════════════════════════════════════════════
if df_raw is None:
    st.error("No dataset loaded — upload a file in the sidebar or place `kaggle_cleaned.csv` in `data/processed/`.")
    st.stop()

df       = basic_clean(df_raw)
HAS_IND  = "victim_industry" in df.columns
HAS_VEC  = "attack_vector"   in df.columns
HAS_YR   = "year"            in df.columns
NUM_COLS = df.select_dtypes(include=np.number).columns.tolist()
CAT_COLS = df.select_dtypes(include="object").columns.tolist()

ml_results = run_ml_analysis(st.session_state["active_bytes"])

# ══════════════════════════════════════════════════════════════════════════════
# 7. HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-badge">Master\'s Project · Data Science</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Organizational Cyber Risk Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Quantifying risk factors using statistical and machine learning models</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# 8. TABS
# ══════════════════════════════════════════════════════════════════════════════
tab0, tab1, tab2, tab3, tab4 = st.tabs([
    "  Dataset Overview  ",
    "  Industry Explorer  ",
    "  Historical Trends  ",
    "  Risk Flow  ",
    "  ML Analysis  ",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 0  DATASET OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tab0:
    st.markdown('<div class="sec-title">Dataset Health &amp; Profile</div>',
                unsafe_allow_html=True)
    health_row(df)
    st.markdown("<br>", unsafe_allow_html=True)

    p1, p2, p3 = st.tabs(["  Preview  ","  Column Profile  ","  Numeric Stats  "])

    with p1:
        n = st.slider("Rows to preview", 5, min(200, len(df)), 20, key="prev_n")
        st.dataframe(df.head(n), use_container_width=True)

    with p2:
        col_profile(df)

    with p3:
        if NUM_COLS:
            st.dataframe(df[NUM_COLS].describe().T.round(3), use_container_width=True)
        else:
            st.info("No numeric columns detected in this dataset.")

    st.markdown("---")
    _, dl = st.columns([4, 1])
    with dl:
        st.download_button(
            "Download Processed CSV",
            data=df.to_csv(index=False).encode(),
            file_name="breach_processed.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1  INDUSTRY EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    if not (HAS_IND and HAS_VEC):
        st.info("This tab requires `victim_industry` and `attack_vector` columns.")
    else:
        st.markdown('<div class="sec-title">Threat Profile by Industry</div>',
                    unsafe_allow_html=True)
        counts     = df["victim_industry"].value_counts()
        industries = sorted(counts[counts >= 5].index)
        sel        = st.selectbox("Select Industry", industries, key="ind_sel")
        idf        = df[df["victim_industry"] == sel]
        rp         = idf["attack_vector"].value_counts(normalize=True).reset_index()
        rp.columns = ["Risk Factor", "Probability"]
        rp["Probability"] = (rp["Probability"] * 100).round(1)
        top        = rp.iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Industry Sector",      sel.title())
        c2.metric("Total Incidents",       f"{len(idf):,}")
        c3.metric("Primary Attack Vector", top["Risk Factor"].title(),
                  f"{top['Probability']}% likelihood")

        st.markdown("---")
        col_l, col_r = st.columns([2, 1])

        with col_l:
            st.markdown('<div class="sec-label">Attack Vector Distribution</div>',
                        unsafe_allow_html=True)
            fig = px.bar(
                rp, x="Probability", y="Risk Factor", orientation="h",
                text="Probability", color="Probability",
                color_continuous_scale=[[0,"#e0e7ff"],[1,"#4f46e5"]],
                labels={"Probability": "Likelihood (%)"},
            )
            fig.update_traces(texttemplate="%{text}%", textposition="outside",
                              marker_line_width=0)
            fig.update_layout(**CHART, height=420,
                              yaxis={"categoryorder":"total ascending"})
            fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown('<div class="sec-label">Strategic Insight</div>',
                        unsafe_allow_html=True)
            rv, ind = str(rp["Risk Factor"].values).lower(), sel.lower()
            if   "healthcare" in ind and "lost"         in rv:
                msg = f"<strong>{sel.title()}</strong> shows elevated risk of Physical Asset Loss. Recommend physical security audits."
            elif "tech"       in ind and "poor security" in rv:
                msg = f"<strong>{sel.title()}</strong> is vulnerable to Configuration Errors. Enforce hardening policies."
            elif "web"        in ind:
                msg = f"<strong>{sel.title()}</strong> faces predominant risk from Web Application exploits. Prioritize WAF and patching."
            else:
                msg = (f"Primary driver for <strong>{sel.title()}</strong> is "
                       f"<strong>{top['Risk Factor'].title()}</strong>, accounting for "
                       f"{top['Probability']}% of observed incidents.")

            st.markdown(f'<div class="insight-box">{msg}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="sec-label">Top 3 Vectors</div>', unsafe_allow_html=True)

            for _, row in rp.head(3).iterrows():
                w = int(row["Probability"])
                st.markdown(f"""
                <div style="margin-top:10px">
                  <div style="display:flex;justify-content:space-between;
                              color:#1e293b;font-size:0.82rem;font-weight:500">
                    <span>{row['Risk Factor'].title()}</span>
                    <span style="color:#4f46e5;font-weight:600">{row['Probability']}%</span>
                  </div>
                  <div style="background:#e2e8f0;border-radius:4px;height:6px;margin-top:4px">
                    <div style="background:#4f46e5;width:{w}%;height:6px;
                                border-radius:4px"></div>
                  </div>
                </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2  HISTORICAL TRENDS
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="sec-title">Exploratory Data Analysis</div>',
                unsafe_allow_html=True)
    st.caption("Historical breach patterns analyzed before ML modeling.")

    if HAS_IND:
        st.markdown('<div class="sec-label">Most Targeted Industries</div>',
                    unsafe_allow_html=True)
        ti = df["victim_industry"].value_counts().head(10).reset_index()
        ti.columns = ["Industry", "Count"]
        fig1 = px.bar(ti, x="Count", y="Industry", orientation="h",
                      color="Count",
                      color_continuous_scale=[[0,"#e0e7ff"],[1,"#4f46e5"]],
                      title="Top 10 Most Targeted Industries")
        fig1.update_layout(**CHART, height=400,
                           yaxis={"categoryorder":"total ascending"})
        fig1.update_traces(marker_line_width=0)
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown("---")

    col1, col2 = st.columns(2)

    if HAS_YR:
        with col1:
            st.markdown('<div class="sec-label">Breach Volume Over Time</div>',
                        unsafe_allow_html=True)
            yr = df["year"].value_counts().sort_index().reset_index()
            yr.columns = ["Year", "Incidents"]
            fig2 = px.area(yr, x="Year", y="Incidents",
                           title="Annual Breach Trend",
                           color_discrete_sequence=["#4f46e5"])
            fig2.update_traces(fillcolor="rgba(79,70,229,0.1)",
                               line=dict(color="#4f46e5", width=2.5))
            fig2.update_layout(**CHART, height=360)
            fig2.update_xaxes(showgrid=False)
            fig2.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
            st.plotly_chart(fig2, use_container_width=True)

    if HAS_VEC:
        with col2:
            st.markdown('<div class="sec-label">Top Attack Vectors</div>',
                        unsafe_allow_html=True)
            tv = df["attack_vector"].value_counts().head(8).reset_index()
            tv.columns = ["Attack Vector", "Count"]
            fig3 = px.bar(tv, x="Count", y="Attack Vector", orientation="h",
                          color="Count",
                          color_continuous_scale=[[0,"#cffafe"],[1,"#0891b2"]],
                          title="Top 8 Global Attack Vectors")
            fig3.update_layout(**CHART, height=360,
                               yaxis={"categoryorder":"total ascending"})
            fig3.update_traces(marker_line_width=0)
            st.plotly_chart(fig3, use_container_width=True)

    if HAS_IND and HAS_VEC:
        st.markdown("---")
        st.markdown('<div class="sec-label">Industry × Attack Vector Heatmap</div>',
                    unsafe_allow_html=True)
        ti_l = df["victim_industry"].value_counts().head(10).index
        tv_l = df["attack_vector"].value_counts().head(8).index
        heat = (df[df["victim_industry"].isin(ti_l) & df["attack_vector"].isin(tv_l)]
                  .pivot_table(index="victim_industry", columns="attack_vector",
                               aggfunc="size", fill_value=0))
        fig4 = px.imshow(heat,
                         color_continuous_scale=[[0,"#f8faff"],[0.5,"#818cf8"],[1,"#3730a3"]],
                         title="Incident Density: Industry vs. Attack Vector",
                         aspect="auto")
        fig4.update_layout(**CHART, height=430)
        st.plotly_chart(fig4, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3  RISK FLOW (SANKEY)
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="sec-title">Global Risk Flow Diagram</div>',
                unsafe_allow_html=True)

    if not (HAS_IND and HAS_VEC):
        st.info("Sankey diagram requires `victim_industry` and `attack_vector` columns.")
    else:
        ctrl, chart = st.columns([1, 3])
        with ctrl:
            top_i = st.slider("Industries",     5, 15, 10, key="sk_i")
            top_v = st.slider("Attack Vectors", 4, 12,  8, key="sk_v")

        with chart:
            ni  = df["victim_industry"].value_counts().head(top_i).index
            nv  = df["attack_vector"].value_counts().head(top_v).index
            dsk = df[df["victim_industry"].isin(ni) & df["attack_vector"].isin(nv)]
            skd = dsk.groupby(["victim_industry","attack_vector"]).size().reset_index(name="count")

            nodes  = list(skd["victim_industry"].unique()) + list(skd["attack_vector"].unique())
            nmap   = {n: i for i, n in enumerate(nodes)}
            colors = (["#4f46e5"] * len(skd["victim_industry"].unique()) +
                      ["#0891b2"] * len(skd["attack_vector"].unique()))

            fig_sk = go.Figure(go.Sankey(
                node=dict(
                    pad=25, thickness=20,
                    line=dict(color="#e2e8f0", width=0.5),
                    label=[n.title() for n in nodes], color=colors,
                ),
                link=dict(
                    source=[nmap[s] for s in skd["victim_industry"]],
                    target=[nmap[t] for t in skd["attack_vector"]],
                    value=skd["count"], color="rgba(79,70,229,0.12)",
                ),
                textfont=dict(color="#1e293b", size=12, family="Inter"),
            ))
            fig_sk.update_layout(
                title_text="Industry to Attack Vector Flow",
                font=dict(size=13, color="#1e293b", family="Inter"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=650, margin=dict(l=20, r=20, t=55, b=20),
            )
            st.plotly_chart(fig_sk, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4  ML ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="sec-title">Machine Learning Analysis</div>',
                unsafe_allow_html=True)

    fi   = ml_results.get("feature_importance", {})
    clus = ml_results.get("clustering", {})
    corr = ml_results.get("correlation", {})

    model_type = fi.get("model_type", "Model")
    target_col = fi.get("target", "target")
    n_samples  = clus.get("n_samples", len(df))
    k_clusters = clus.get("k", 3)

    st.markdown(f"""
    <div class="ml-banner">
        Auto-detected {len(NUM_COLS)} numeric and {len(CAT_COLS)} categorical features.
        Trained Random Forest {model_type} targeting <strong>{target_col}</strong>
        on {n_samples:,} samples &middot; K-Means clustering with k={k_clusters}
        &middot; PCA 2D projection computed.
    </div>
    """, unsafe_allow_html=True)

    ml_t1, ml_t2, ml_t3 = st.tabs([
        "  Feature Importance  ",
        "  Cluster Analysis  ",
        "  Correlation Matrix  ",
    ])

    with ml_t1:
        if fi:
            feat_df = pd.DataFrame({
                "Feature":    fi["features"],
                "Importance": fi["importances"],
            }).sort_values("Importance", ascending=True)
            feat_df["Importance_pct"] = (feat_df["Importance"] * 100).round(1)

            col_fi, col_txt = st.columns([3, 1])
            with col_fi:
                fig_fi = px.bar(
                    feat_df, x="Importance_pct", y="Feature", orientation="h",
                    text="Importance_pct", color="Importance_pct",
                    color_continuous_scale=[[0,"#e0e7ff"],[1,"#4f46e5"]],
                    title=f"RF {model_type} — Feature Importance (target: {target_col})",
                    labels={"Importance_pct": "Importance (%)"},
                )
                fig_fi.update_traces(texttemplate="%{text}%", textposition="outside",
                                     marker_line_width=0)
                fig_fi.update_layout(**CHART,
                                     height=max(300, len(fi["features"]) * 45),
                                     yaxis={"categoryorder":"total ascending"})
                st.plotly_chart(fig_fi, use_container_width=True)

            with col_txt:
                top3 = feat_df.tail(3).iloc[::-1]
                st.markdown('<div class="sec-label">Top Predictors</div>',
                            unsafe_allow_html=True)
                for _, r in top3.iterrows():
                    st.markdown(f"""
                    <div style="margin-top:10px">
                      <div style="font-size:0.82rem;font-weight:600;color:#1e293b">
                        {r['Feature'].replace('_',' ').title()}</div>
                      <div style="font-size:0.78rem;color:#64748b">{r['Importance_pct']}% importance</div>
                      <div style="background:#e2e8f0;border-radius:4px;height:5px;margin-top:4px">
                        <div style="background:#4f46e5;width:{int(r['Importance_pct'])}%;
                                    height:5px;border-radius:4px"></div>
                      </div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class="insight-box">
                    Random Forest {model_type} trained on
                    <strong>{len(fi['features'])} features</strong>
                    predicting <strong>{target_col}</strong>.
                    Top feature drives {feat_df['Importance_pct'].iloc[-1]}%
                    of predictive weight.
                </div>""", unsafe_allow_html=True)
        else:
            st.info("Not enough columns for feature importance analysis.")

    with ml_t2:
        if clus:
            pca_df = pd.DataFrame({
                "PC1":     clus["pca_x"],
                "PC2":     clus["pca_y"],
                "Cluster": [f"Cluster {c+1}" for c in clus["cluster"]],
            })
            var1 = round(clus["var_exp"][0] * 100, 1)
            var2 = round(clus["var_exp"][1] * 100, 1)

            fig_cl = px.scatter(
                pca_df, x="PC1", y="PC2", color="Cluster",
                title=f"K-Means Clustering (k={k_clusters})  —  PCA Projection",
                labels={
                    "PC1": f"PC1 ({var1}% variance)",
                    "PC2": f"PC2 ({var2}% variance)",
                },
                color_discrete_sequence=PALETTE, opacity=0.8,
            )
            fig_cl.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
            fig_cl.update_layout(**CHART, height=500)
            fig_cl.update_xaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=False)
            fig_cl.update_yaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=False)
            st.plotly_chart(fig_cl, use_container_width=True)
            st.caption(
                f"PCA explains {round(var1+var2,1)}% of total variance. "
                f"Each point is one record, colored by K-Means cluster assignment."
            )
        else:
            st.info("At least 2 numeric columns are required for cluster analysis.")

    with ml_t3:
        if corr:
            cols_c = corr["cols"]
            matrix = np.array(corr["matrix"])
            fig_co = px.imshow(
                matrix, x=cols_c, y=cols_c,
                zmin=-1, zmax=1,
                color_continuous_scale=[[0,"#ef4444"],[0.5,"#f8faff"],[1,"#4f46e5"]],
                title="Feature Correlation Matrix",
                text_auto=".2f", aspect="auto",
            )
            fig_co.update_layout(**CHART, height=max(350, len(cols_c) * 55))
            st.plotly_chart(fig_co, use_container_width=True)
            st.caption(
                "Values near +1 indicate strong positive correlation; "
                "near -1 indicate inverse relationship."
            )
        else:
            st.info("At least 2 numeric columns are required for correlation analysis.")
