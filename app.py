"""
VPN Traffic Intelligence Dashboard
────────────────────────────────────
Run locally :  streamlit run app.py
Deploy      :  push to GitHub → connect to share.streamlit.io
"""

import os, json, glob
import numpy as np
import joblib
import streamlit as st
from PIL import Image

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VPN Traffic Intelligence",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1628 !important;
    border-right: 1px solid #1e2d4a;
}
[data-testid="stSidebar"] .stRadio label {
    color: #94a3b8 !important;
    font-size: 0.9rem;
    padding: 6px 0;
}
[data-testid="stSidebar"] .stRadio div[data-checked="true"] label {
    color: #38bdf8 !important;
    font-weight: 700;
}

/* Headers */
h1 { font-family: 'Space Mono', monospace !important; color: #38bdf8 !important; }
h2 { font-family: 'Space Mono', monospace !important; color: #7dd3fc !important; }
h3 { color: #94a3b8 !important; font-weight: 500 !important; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #0f1e35 0%, #0d1a2e 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
}
.metric-label {
    font-size: 0.75rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
    font-family: 'Space Mono', monospace;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #38bdf8;
    font-family: 'Space Mono', monospace;
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.7rem;
    color: #475569;
    margin-top: 6px;
}

/* Prediction result */
.pred-vpn {
    background: linear-gradient(135deg, #1a0a2e, #0f1628);
    border: 2px solid #f43f5e;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.pred-nonvpn {
    background: linear-gradient(135deg, #0a1f1a, #0f1628);
    border: 2px solid #10b981;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.pred-label {
    font-family: 'Space Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.pred-confidence {
    font-size: 0.9rem;
    color: #94a3b8;
    margin-top: 8px;
}

/* Section divider */
.section-header {
    border-left: 3px solid #38bdf8;
    padding-left: 14px;
    margin: 28px 0 18px 0;
}

/* Input form */
.stNumberInput input, .stSlider {
    background: #0f1e35 !important;
    border-color: #1e3a5f !important;
    color: #e2e8f0 !important;
}
.stButton>button {
    background: linear-gradient(135deg, #0284c7, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 28px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s !important;
    width: 100%;
}
.stButton>button:hover {
    opacity: 0.85 !important;
    transform: translateY(-1px) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0f1628;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #64748b;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
}
.stTabs [aria-selected="true"] {
    background: #1e3a5f !important;
    color: #38bdf8 !important;
}

/* Image container */
.plot-container {
    background: #0f1e35;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
}

/* Warning / Info boxes */
.info-box {
    background: #0f2840;
    border: 1px solid #1d4ed8;
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 0.88rem;
    color: #93c5fd;
    margin: 12px 0;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─── Load model + metadata ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model_path  = "model/best_model.joblib"
    meta_path   = "model/model_meta.json"
    scaler_path = "model/scaler.joblib"

    if not os.path.exists(model_path):
        return None, None, None

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    meta   = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return model, scaler, meta


model, scaler, meta = load_model()
features = meta.get("features", []) if meta else []


# ─── Plot discovery ────────────────────────────────────────────────────────────
PLOT_DIR = "plots"

PLOT_GROUPS = {
    "📊 Data Overview": {
        "Missing Values"        : "2_missing_values.png",
        "Class Distribution"    : "4_class_distribution.png",
        "Feature Distributions" : "4_distributions.png",
    },
    "🔧 Preprocessing": {
        "Imputation Comparison" : "3_imputation_comparison.png",
        "Outlier Box-Plots"     : "5_1_outlier_boxplots.png",
        "Outlier Methods"       : "5_2_outlier_comparison.png",
        "Scaling Methods"       : "8_scaling_comparison.png",
        "Correlation Heatmap"   : "6_correlation_heatmap.png",
    },
    "🤖 Model Results": {
        "ROC-AUC All Models"    : "10_1_roc_auc_all.png",
        "All Metrics"           : "10_2_all_metrics.png",
        "Base vs Ensemble"      : "10_3_base_vs_ensemble.png",
        "Confusion Matrix"      : "11_confusion_matrices.png",
        "ROC Curve"             : "11_roc_curve.png",
        "Feature Importance"    : "11_feature_importance.png",
    },
    "⚡ Hyperparameter Tuning": {
        "Tuning Comparison"       : "12_1_tuning_comparison.png",
        "Tuned Confusion Matrix"  : "12_2_tuned_confusion.png",
        "Tuned ROC Curve"         : "12_3_tuned_roc.png",
        "Tuned Feature Importance": "12_4_tuned_feature_importance.png",
    },
}


def plot_path(fname):
    return os.path.join(PLOT_DIR, fname)


def plot_exists(fname):
    return os.path.exists(plot_path(fname))


def show_plot(fname, caption=""):
    p = plot_path(fname)
    if os.path.exists(p):
        img = Image.open(p)
        st.image(img, caption=caption, use_container_width=True)
    else:
        st.markdown(
            f'<div class="info-box">⚠️ Plot not found: <code>{fname}</code> — '
            f'run the pipeline to generate it.</div>',
            unsafe_allow_html=True
        )


# ─── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔐 VPN Traffic\n### Intelligence")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Overview",
         "📊 Data & EDA",
         "🔧 Preprocessing",
         "🤖 Model Comparison",
         "⚡ Tuning & Final Results",
         "🔍 Classify Traffic"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    if meta:
        st.markdown(
            f"<div style='font-family:Space Mono,monospace;font-size:0.7rem;"
            f"color:#64748b;'>"
            f"Model: {meta.get('model_name','—')}<br>"
            f"AUC: {meta.get('test_auc','—')}<br>"
            f"Accuracy: {meta.get('test_accuracy','—')}<br>"
            f"Features: {len(features)}"
            f"</div>", unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="info-box" style="font-size:0.75rem;">Run the pipeline first to load model artefacts.</div>',
            unsafe_allow_html=True
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("# 🔐 VPN Traffic Intelligence")
    st.markdown("#### Network traffic classification · ML pipeline results")
    st.markdown("---")

    if meta:
        cols = st.columns(4)
        cards = [
            ("ROC-AUC",      f"{meta.get('test_auc','—')}",      "Test set"),
            ("Accuracy",     f"{meta.get('test_accuracy','—')}",  "Test set"),
            ("F1 · VPN",     f"{meta.get('f1_vpn','—')}",        "Class 1"),
            ("F1 · Non-VPN", f"{meta.get('f1_nonvpn','—')}",     "Class 0"),
        ]
        for col, (label, value, sub) in zip(cols, cards):
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{value}</div>'
                    f'<div class="metric-sub">{sub}</div>'
                    f'</div>', unsafe_allow_html=True
                )

        st.markdown("<br>", unsafe_allow_html=True)
        col_a, col_b = st.columns([1.2, 1])

        with col_a:
            st.markdown('<div class="section-header"><h3>Pipeline Summary</h3></div>',
                        unsafe_allow_html=True)
            summary_items = [
                ("Model",            meta.get('model_name', '—')),
                ("Scaler",           meta.get('scaler', '—')),
                ("Features used",    str(len(features))),
                ("CV AUC (tuned)",   str(meta.get('cv_auc_tuned', '—'))),
            ]
            for k, v in summary_items:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"padding:8px 0;border-bottom:1px solid #1e2d4a;'>"
                    f"<span style='color:#64748b;font-size:0.85rem;'>{k}</span>"
                    f"<span style='color:#38bdf8;font-family:Space Mono,monospace;"
                    f"font-size:0.85rem;font-weight:700;'>{v}</span></div>",
                    unsafe_allow_html=True
                )
            if meta.get("best_params"):
                st.markdown("<br>**Best Hyperparameters (GridSearchCV):**")
                for k, v in meta["best_params"].items():
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;"
                        f"padding:6px 0;border-bottom:1px solid #1e2d4a;'>"
                        f"<span style='color:#64748b;font-size:0.8rem;'>{k}</span>"
                        f"<span style='color:#94a3b8;font-family:Space Mono,monospace;"
                        f"font-size:0.8rem;'>{v}</span></div>",
                        unsafe_allow_html=True
                    )

        with col_b:
            st.markdown('<div class="section-header"><h3>Quick Look</h3></div>',
                        unsafe_allow_html=True)
            if plot_exists("12_3_tuned_roc.png"):
                show_plot("12_3_tuned_roc.png", "ROC Curve — Tuned Model (GridSearchCV)")
            elif plot_exists("11_roc_curve.png"):
                show_plot("11_roc_curve.png", "ROC Curve — Best Base Model")
    else:
        st.info("Run the full ML pipeline to populate this dashboard.")
        st.markdown("""
        **Steps:**
        1. Run `pipeline.py`
        2. Ensure `model/` and `plots/` folders are in the same directory as `app.py`
        3. Refresh this page
        """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA & EDA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data & EDA":
    st.markdown("# 📊 Data & Exploratory Analysis")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Missing Values", "Class Distribution", "Feature Distributions"])

    with tab1:
        st.markdown("### Missing Values (after -1 → NaN replacement)")
        show_plot("2_missing_values.png")
        st.markdown(
            '<div class="info-box">Columns with -1 were treated as invalid sensor readings '
            'and replaced with NaN before imputation.</div>',
            unsafe_allow_html=True
        )

    with tab2:
        st.markdown("### Class & Traffic Type Distribution")
        show_plot("4_class_distribution.png")

    with tab3:
        st.markdown("### Feature Distributions (after imputation)")
        show_plot("4_distributions.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔧 Preprocessing":
    st.markdown("# 🔧 Preprocessing Steps")
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Imputation", "Outlier Detection", "Outlier Handling",
        "Scaling", "Correlation"
    ])

    with tab1:
        st.markdown("### Imputation Strategy Comparison (5-fold CV, RF proxy)")
        show_plot("3_imputation_comparison.png")
        st.markdown(
            '<div class="info-box">Mode (most_frequent) imputation was chosen as it achieved '
            'the highest cross-validated ROC-AUC while preserving natural sensor-reading values.</div>',
            unsafe_allow_html=True
        )

    with tab2:
        st.markdown("### Top 6 Outlier-Heavy Features")
        show_plot("5_1_outlier_boxplots.png")

    with tab3:
        st.markdown("### Outlier Handling Method Comparison")
        show_plot("5_2_outlier_comparison.png")
        st.markdown(
            '<div class="info-box">IQR Row Removal discards ~81.7% of data — unacceptable. '
            'IQR Capping retains all rows with near-equivalent AUC and was chosen.</div>',
            unsafe_allow_html=True
        )

    with tab4:
        st.markdown("### Scaling Method Comparison")
        show_plot("8_scaling_comparison.png")

    with tab5:
        st.markdown("### Correlation Heatmap (after pruning ρ > 0.95)")
        show_plot("6_correlation_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Comparison":
    st.markdown("# 🤖 Model Comparison")
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "ROC-AUC Ranking", "All Metrics", "Base vs Ensemble",
        "Confusion Matrix", "ROC Curve"
    ])

    with tab1:
        st.markdown("### All Models — ROC-AUC (Base vs Ensemble)")
        show_plot("10_1_roc_auc_all.png")

    with tab2:
        st.markdown("### Accuracy · ROC-AUC · F1 Scores")
        show_plot("10_2_all_metrics.png")

    with tab3:
        st.markdown("### Average Performance: Base vs Ensemble")
        show_plot("10_3_base_vs_ensemble.png")

    with tab4:
        st.markdown("### Confusion Matrix — Best Base Model")
        show_plot("11_confusion_matrices.png")

    with tab5:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### ROC Curve — Best Base Model")
            show_plot("11_roc_curve.png")
        with col_b:
            st.markdown("### Feature Importance")
            show_plot("11_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: TUNING & FINAL RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ Tuning & Final Results":
    st.markdown("# ⚡ Hyperparameter Tuning — GridSearchCV")
    st.markdown("#### Exhaustive search across all parameter combinations · Random Forest")
    st.markdown("---")

    if meta:
        cols = st.columns(4)
        cards = [
            ("CV AUC (tuned)",  f"{meta.get('cv_auc_tuned','—')}",    "GridSearchCV"),
            ("Test AUC",        f"{meta.get('test_auc','—')}",         "Hold-out set"),
            ("Test Accuracy",   f"{meta.get('test_accuracy','—')}",    "Hold-out set"),
            ("F1 · VPN",        f"{meta.get('f1_vpn','—')}",           "Class 1"),
        ]
        for col, (label, value, sub) in zip(cols, cards):
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{value}</div>'
                    f'<div class="metric-sub">{sub}</div>'
                    f'</div>', unsafe_allow_html=True
                )
        st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Before vs After Tuning", "Confusion Matrix", "ROC Curve", "Feature Importance"
    ])

    with tab1:
        st.markdown("### GridSearchCV Results & Metric Comparison")
        show_plot("12_1_tuning_comparison.png")
        st.markdown(
            '<div class="info-box">GridSearchCV exhaustively evaluated all parameter '
            'combinations in the grid. The best configuration was then refit on the full '
            'training set before final evaluation on the hold-out test set.</div>',
            unsafe_allow_html=True
        )

    with tab2:
        st.markdown("### Confusion Matrices — Tuned Model (GridSearchCV)")
        show_plot("12_2_tuned_confusion.png")

    with tab3:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### ROC Curve — Before vs After GridSearchCV Tuning")
            show_plot("12_3_tuned_roc.png")
        with col_b:
            if meta and meta.get("best_params"):
                st.markdown("### Best Hyperparameters (GridSearchCV)")
                for k, v in meta["best_params"].items():
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;"
                        f"padding:8px 0;border-bottom:1px solid #1e2d4a;'>"
                        f"<span style='color:#64748b;font-size:0.85rem;'>{k}</span>"
                        f"<span style='color:#38bdf8;font-family:Space Mono,monospace;"
                        f"font-size:0.85rem;'>{v}</span></div>",
                        unsafe_allow_html=True
                    )

    with tab4:
        st.markdown("### Top-15 Feature Importances — Tuned Model (GridSearchCV)")
        show_plot("12_4_tuned_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CLASSIFY TRAFFIC
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Classify Traffic":
    st.markdown("# 🔍 Classify Network Traffic")
    st.markdown("#### Enter flow features below to predict VPN or Non-VPN traffic")
    st.markdown("---")

    if model is None or not features:
        st.error("Model not loaded. Run the pipeline first.")
        st.stop()

    # ── Default values (median-ish values for a generic flow) ─────────────────
    DEFAULTS = {
        "duration"             : 1.0,
        "total_fiat"           : 500000.0,
        "total_biat"           : 500000.0,
        "min_active"           : 100000.0,
        "mean_active"          : 500000.0,
        "max_active"           : 2000000.0,
        "std_active"           : 300000.0,
        "min_idle"             : 100000.0,
        "mean_idle"            : 500000.0,
        "max_idle"             : 2000000.0,
        "std_idle"             : 300000.0,
        "mean_flowiat"         : 10000.0,
        "std_flowiat"          : 5000.0,
        "max_flowiat"          : 100000.0,
        "min_flowiat"          : 100.0,
        "flowBytesPerSecond"   : 50000.0,
        "flowPktsPerSecond"    : 100.0,
        "fiat_biat_ratio"      : 1.0,
        "flow_iat_cv"          : 0.5,
        "active_idle_ratio"    : 1.0,
        "pkt_byte_ratio"       : 0.002,
    }

    # Build columns for input
    st.markdown('<div class="section-header"><h3>Flow Features</h3></div>',
                unsafe_allow_html=True)

    n_cols   = 3
    col_sets = [st.columns(n_cols) for _ in range((len(features) + n_cols - 1) // n_cols)]
    inputs   = {}

    for idx, feat in enumerate(features):
        row_i = idx // n_cols
        col_i = idx % n_cols
        default_val = float(DEFAULTS.get(feat, 0.0))
        with col_sets[row_i][col_i]:
            inputs[feat] = st.number_input(
                label=feat,
                value=default_val,
                format="%.4f",
                key=f"feat_{feat}",
                help=f"Feature: {feat}"
            )

    st.markdown("<br>", unsafe_allow_html=True)
    col_btn, _, _ = st.columns([1, 2, 2])
    with col_btn:
        predict_btn = st.button("🔍  CLASSIFY", use_container_width=True)

    if predict_btn:
        # Assemble feature vector
        x_input = np.array([[inputs[f] for f in features]])

        # Scale if scaler is available (may be None for tree models)
        if scaler is not None:
            try:
                x_scaled = scaler.transform(x_input)
            except Exception:
                x_scaled = x_input
        else:
            x_scaled = x_input

        pred     = model.predict(x_scaled)[0]
        label    = meta.get("label_map", {}).get(str(pred), str(pred))
        is_vpn   = int(pred) == 1

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x_scaled)[0]
            conf  = proba[pred]
        else:
            conf  = None

        st.markdown("<br>", unsafe_allow_html=True)
        col_r, col_s = st.columns([1, 1])

        with col_r:
            css_class = "pred-vpn" if is_vpn else "pred-nonvpn"
            emoji     = "🚨" if is_vpn else "✅"
            color     = "#f43f5e" if is_vpn else "#10b981"
            conf_text = f"Confidence: {conf*100:.1f}%" if conf is not None else ""

            st.markdown(
                f'<div class="{css_class}">'
                f'<div style="font-size:3rem;">{emoji}</div>'
                f'<div class="pred-label" style="color:{color};">{label}</div>'
                f'<div class="pred-confidence">{conf_text}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        with col_s:
            st.markdown("**Input Summary**")
            st.markdown(
                '<div style="background:#0f1e35;border:1px solid #1e3a5f;'
                'border-radius:8px;padding:16px;max-height:260px;overflow-y:auto;">',
                unsafe_allow_html=True
            )
            for feat in features:
                val = inputs[feat]
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"padding:4px 0;border-bottom:1px solid #0f2840;font-size:0.8rem;'>"
                    f"<span style='color:#64748b;'>{feat}</span>"
                    f"<span style='color:#94a3b8;font-family:Space Mono,monospace;'>"
                    f"{val:.4f}</span></div>",
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                proba_full = model.predict_proba(x_scaled)[0]
                st.markdown("<br>**Class Probabilities**")
                label_map = meta.get("label_map", {"0": "Non-VPN", "1": "VPN"})
                for ci, p in enumerate(proba_full):
                    lbl  = label_map.get(str(ci), str(ci))
                    clr  = "#f43f5e" if ci == 1 else "#10b981"
                    pct  = p * 100
                    st.markdown(
                        f"<div style='margin:6px 0;'>"
                        f"<div style='display:flex;justify-content:space-between;"
                        f"font-size:0.8rem;margin-bottom:4px;'>"
                        f"<span style='color:#94a3b8;'>{lbl}</span>"
                        f"<span style='color:{clr};font-family:Space Mono,monospace;"
                        f"font-weight:700;'>{pct:.1f}%</span></div>"
                        f"<div style='background:#0a0e1a;border-radius:4px;height:6px;'>"
                        f"<div style='background:{clr};width:{pct:.1f}%;height:100%;"
                        f"border-radius:4px;transition:width 0.4s;'></div></div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )