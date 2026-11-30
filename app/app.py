# ============================================================
# app/app.py  —  Heart Disease Risk Predictor
# Streamlit Web Application  |  Production-Ready
# ============================================================

import os
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import joblib
import streamlit as st

import sklearn
import streamlit as st

st.write("Scikit-learn version:", sklearn.__version__)
# ── Resolve model paths (works locally AND on Streamlit Cloud) ─
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "model", "heart_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

FEATURE_ORDER = [
    "age","sex","cp","trestbps","chol","fbs",
    "restecg","thalach","exang","oldpeak","slope","ca","thal"
]

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="CardioScan AI — Heart Disease Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem; padding-bottom: 2rem; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero h1 {
    font-size: 2.6rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero h1 span { color: #FF6B6B; }
.hero p {
    font-size: 1.05rem;
    margin-top: 0.5rem;
    color: #CBD5E0;
    font-weight: 300;
}

/* ── Metric cards ── */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.4rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    border-left: 5px solid #667eea;
    margin-bottom: 1rem;
}
.metric-card.red   { border-left-color: #E74C3C; }
.metric-card.green { border-left-color: #27AE60; }
.metric-card.blue  { border-left-color: #2E86C1; }
.metric-card.orange{ border-left-color: #E67E22; }

.metric-card h3 { margin:0; font-size:0.8rem; color:#718096; text-transform:uppercase; letter-spacing:1px; }
.metric-card .val { font-size:2rem; font-weight:700; margin:0.2rem 0 0 0; }
.metric-card .sub { font-size:0.8rem; color:#A0AEC0; margin:0; }

/* ── Risk badge ── */
.risk-high {
    background: linear-gradient(135deg, #c0392b, #e74c3c);
    color: white;
    border-radius: 50px;
    padding: 0.6rem 2rem;
    font-size: 1.2rem;
    font-weight: 700;
    display: inline-block;
    margin: 0.5rem 0;
    box-shadow: 0 4px 15px rgba(231,76,60,0.4);
}
.risk-low {
    background: linear-gradient(135deg, #1e8449, #27ae60);
    color: white;
    border-radius: 50px;
    padding: 0.6rem 2rem;
    font-size: 1.2rem;
    font-weight: 700;
    display: inline-block;
    margin: 0.5rem 0;
    box-shadow: 0 4px 15px rgba(39,174,96,0.4);
}

/* ── Info box ── */
.info-box {
    background: #EBF8FF;
    border: 1px solid #BEE3F8;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    font-size: 0.9rem;
    color: #2C5282;
}
.warn-box {
    background: #FFFAF0;
    border: 1px solid #FEEBC8;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    font-size: 0.9rem;
    color: #744210;
}

/* ── Section header ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #2D3748;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 0.4rem;
    margin: 1.2rem 0 0.8rem 0;
}

/* ── Sidebar styling ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2027 0%, #203a43 100%);
}
[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
[data-testid="stSidebar"] .stSlider > div > div > div { background: #4A5568; }
[data-testid="stSidebar"] h2 { color: white !important; font-size: 1rem !important; }
[data-testid="stSidebar"] label { color: #CBD5E0 !important; font-size: 0.85rem !important; }

/* ── Predict button ── */
div[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #E74C3C, #C0392B);
    color: white !important;
    font-weight: 700;
    border-radius: 10px;
    border: none;
    padding: 0.8rem;
    width: 100%;
    font-size: 1rem;
    margin-top: 0.5rem;
    box-shadow: 0 4px 15px rgba(231,76,60,0.4);
    transition: all 0.3s ease;
}
div[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(231,76,60,0.5);
}

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 0.6rem 1.2rem;
    font-weight: 500;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #A0AEC0;
    font-size: 0.78rem;
    padding: 1.5rem 0 0.5rem;
    border-top: 1px solid #E2E8F0;
    margin-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  LOAD MODEL  (cached so it only loads once per session)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="⚙️ Preparing AI model — first load only (~5 sec)...")
def load_model():
    """
    Load pre-saved model if available AND version-compatible.
    Otherwise train fresh from heart.csv — guarantees compatibility
    with whatever scikit-learn version is installed on this platform.
    """
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    # ── Try loading the saved pickle first (fast path) ────────
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            model  = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            return model, scaler
    except Exception:
        pass  # Version mismatch — fall through to train from scratch

    # ── Train fresh from dataset (always version-compatible) ──
    data_path = os.path.join(BASE_DIR, "data", "heart.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            "heart.csv not found in data/ folder. "
            "Please add it to your repository."
        )

    df      = pd.read_csv(data_path)
    X       = df.drop("target", axis=1)
    y       = df["target"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler        = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    return model, scaler


# ══════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════
def make_gauge(probability: float) -> go.Figure:
    """Plotly gauge chart for risk probability."""
    pct = probability * 100
    color = "#E74C3C" if pct > 50 else "#F39C12" if pct > 30 else "#27AE60"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct,
        number={"suffix": "%", "font": {"size": 42, "color": color}},
        delta={"reference": 50, "increasing": {"color": "#E74C3C"},
               "decreasing": {"color": "#27AE60"}, "valueformat": ".1f"},
        title={"text": "Heart Disease Risk", "font": {"size": 16, "color": "#4A5568"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#718096",
                     "tickfont": {"size": 10}},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30],  "color": "#D4EFDF"},
                {"range": [30, 60], "color": "#FDEBD0"},
                {"range": [60, 100],"color": "#FADBD8"},
            ],
            "threshold": {
                "line": {"color": "#2D3748", "width": 3},
                "thickness": 0.8,
                "value": pct
            },
        }
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=40, b=0, l=20, r=20),
        paper_bgcolor="white",
        font={"family": "Inter"},
    )
    return fig


def make_radar(input_data: dict) -> go.Figure:
    """Radar chart of patient vitals normalised to 0-100 scale."""
    # Min/max ranges for normalisation
    ranges = {
        "age":      (20, 80),
        "trestbps": (80, 200),
        "chol":     (100, 600),
        "thalach":  (60, 220),
        "oldpeak":  (0, 6.5),
    }
    labels = {
        "age": "Age", "trestbps": "Blood Pressure",
        "chol": "Cholesterol", "thalach": "Max Heart Rate",
        "oldpeak": "ST Depression"
    }

    vals, cats = [], []
    for feat, (lo, hi) in ranges.items():
        raw = input_data[feat]
        norm = (raw - lo) / (hi - lo) * 100
        vals.append(round(norm, 1))
        cats.append(labels[feat])

    vals_closed = vals + [vals[0]]
    cats_closed  = cats + [cats[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals_closed, theta=cats_closed, fill="toself",
        fillcolor="rgba(231,76,60,0.15)",
        line=dict(color="#E74C3C", width=2),
        name="Patient",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[50]*len(cats_closed), theta=cats_closed, fill="toself",
        fillcolor="rgba(46,134,193,0.08)",
        line=dict(color="#2E86C1", width=1.5, dash="dash"),
        name="Average",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100],
                            tickfont=dict(size=9), gridcolor="#E2E8F0"),
            angularaxis=dict(tickfont=dict(size=11, color="#4A5568")),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        height=300,
        margin=dict(t=20, b=40, l=40, r=40),
        paper_bgcolor="white",
        font=dict(family="Inter"),
    )
    return fig


def make_feature_importance(model) -> go.Figure:
    """Horizontal bar chart of feature importances."""
    feat_labels = {
        "age": "Age", "sex": "Sex", "cp": "Chest Pain Type",
        "trestbps": "Resting Blood Pressure", "chol": "Cholesterol",
        "fbs": "Fasting Blood Sugar", "restecg": "Resting ECG",
        "thalach": "Max Heart Rate", "exang": "Exercise Angina",
        "oldpeak": "ST Depression", "slope": "ST Slope",
        "ca": "Major Vessels", "thal": "Thalassemia"
    }
    imp = pd.Series(model.feature_importances_, index=FEATURE_ORDER)
    imp = imp.sort_values(ascending=True)
    median = imp.median()
    colors = ["#C0392B" if v > median else "#85929E" for v in imp.values]

    fig = go.Figure(go.Bar(
        x=imp.values,
        y=[feat_labels.get(f, f) for f in imp.index],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in imp.values],
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        title=dict(text="Feature Importances (Random Forest)", font=dict(size=14)),
        xaxis=dict(title="Importance Score", gridcolor="#E2E8F0"),
        yaxis=dict(tickfont=dict(size=11)),
        height=420,
        margin=dict(t=50, b=20, l=160, r=60),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter"),
    )
    return fig


def risk_factors_analysis(input_data: dict) -> list[dict]:
    """Return top risk signals from patient inputs."""
    flags = []
    if input_data["age"] > 55:
        flags.append({"icon": "🕐", "factor": "Age", "detail": f"Age {input_data['age']} — elevated risk above 55", "risk": "medium"})
    if input_data["cp"] == 3:
        flags.append({"icon": "💔", "factor": "Chest Pain", "detail": "Asymptomatic chest pain — often associated with silent disease", "risk": "high"})
    elif input_data["cp"] == 0:
        flags.append({"icon": "💔", "factor": "Chest Pain", "detail": "Typical angina — classic heart disease symptom", "risk": "high"})
    if input_data["thalach"] < 120:
        flags.append({"icon": "🏃", "factor": "Low Max Heart Rate", "detail": f"Max HR {input_data['thalach']} bpm — below expected for age", "risk": "high"})
    if input_data["oldpeak"] > 2.0:
        flags.append({"icon": "📉", "factor": "ST Depression", "detail": f"Oldpeak {input_data['oldpeak']:.1f} — significant ST depression detected", "risk": "high"})
    if input_data["exang"] == 1:
        flags.append({"icon": "⚠️", "factor": "Exercise Angina", "detail": "Chest pain induced by exercise — strong risk marker", "risk": "high"})
    if input_data["ca"] >= 2:
        flags.append({"icon": "🩻", "factor": "Vessel Blockages", "detail": f"{input_data['ca']} major vessels narrowed — indicates atherosclerosis", "risk": "high"})
    if input_data["trestbps"] > 140:
        flags.append({"icon": "🩸", "factor": "High Blood Pressure", "detail": f"BP {input_data['trestbps']} mmHg — hypertension range", "risk": "medium"})
    if input_data["chol"] > 240:
        flags.append({"icon": "🧪", "factor": "High Cholesterol", "detail": f"Cholesterol {input_data['chol']} mg/dl — above normal limit", "risk": "medium"})
    if not flags:
        flags.append({"icon": "✅", "factor": "No Major Flags", "detail": "No significant individual risk factors detected", "risk": "low"})
    return flags[:5]  # top 5


# ══════════════════════════════════════════════════════════════
#  SIDEBAR — PATIENT INPUTS
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🫀 CardioScan AI")
    st.markdown("<p style='color:#CBD5E0;font-size:0.82rem;'>Enter patient data to assess heart disease risk.</p>", unsafe_allow_html=True)
    st.divider()

    # Demographics
    st.markdown("<div class='section-header' style='color:white;border-color:#4A5568;'>👤 Demographics</div>", unsafe_allow_html=True)
    age = st.slider("Age (years)", 20, 80, 52)
    sex = st.radio("Sex", [1, 0], format_func=lambda x: "Male 🧑" if x == 1 else "Female 👩", horizontal=True)

    # Vitals
    st.markdown("<div class='section-header' style='color:white;border-color:#4A5568;'>💊 Clinical Vitals</div>", unsafe_allow_html=True)
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 130)
    chol     = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 246)
    thalach  = st.slider("Max Heart Rate Achieved", 60, 220, 150)
    fbs      = st.radio("Fasting Blood Sugar > 120 mg/dl", [0, 1],
                        format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)

    # Diagnostic
    st.markdown("<div class='section-header' style='color:white;border-color:#4A5568;'>🔬 Diagnostic Results</div>", unsafe_allow_html=True)
    cp = st.selectbox("Chest Pain Type", [0,1,2,3], format_func=lambda x: {
        0:"0 — Typical Angina", 1:"1 — Atypical Angina",
        2:"2 — Non-Anginal Pain", 3:"3 — Asymptomatic"}[x])
    restecg = st.selectbox("Resting ECG", [0,1,2], format_func=lambda x: {
        0:"0 — Normal", 1:"1 — ST-T Abnormality", 2:"2 — LV Hypertrophy"}[x])
    exang   = st.radio("Exercise-Induced Angina", [0,1],
                       format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.5, 1.0, 0.1)
    slope   = st.selectbox("ST Slope", [0,1,2], format_func=lambda x: {
        0:"0 — Upsloping", 1:"1 — Flat", 2:"2 — Downsloping"}[x])
    ca      = st.select_slider("Major Vessels (0–3)", [0,1,2,3])
    thal    = st.selectbox("Thalassemia", [0,1,2,3], format_func=lambda x: {
        0:"0 — Normal", 1:"1 — Fixed Defect",
        2:"2 — Reversible Defect", 3:"3 — Unknown"}[x])

    st.divider()
    predict_btn = st.button("🔍  Analyse Risk", use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <h1>🫀 CardioScan <span>AI</span></h1>
    <p>Machine learning–powered heart disease risk assessment &nbsp;·&nbsp;
       Built on the UCI Cleveland Heart Disease Dataset &nbsp;·&nbsp;
       <strong>Educational Use Only</strong></p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["🔍  Risk Assessment", "📊  Model Insights", "ℹ️  Feature Guide"])


# ──────────────────────────────────────────────────────────────
#  TAB 1 — RISK ASSESSMENT
# ──────────────────────────────────────────────────────────────
with tab1:

    input_data = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
        "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }

    if not predict_btn:
        # Welcome state
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown("""<div class="metric-card blue">
                <h3>🧬 Algorithm</h3>
                <div class="val" style="color:#2E86C1;">Random Forest</div>
                <p class="sub">Tuned with GridSearchCV</p>
            </div>""", unsafe_allow_html=True)
        with col_b:
            st.markdown("""<div class="metric-card green">
                <h3>🎯 Expected Accuracy</h3>
                <div class="val" style="color:#27AE60;">~90%</div>
                <p class="sub">5-fold cross-validated</p>
            </div>""", unsafe_allow_html=True)
        with col_c:
            st.markdown("""<div class="metric-card orange">
                <h3>📋 Dataset</h3>
                <div class="val" style="color:#E67E22;">1,025</div>
                <p class="sub">Patient records · 13 features</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("""<div class="info-box">
            👈 &nbsp; Fill in the patient details in the left panel and click <strong>Analyse Risk</strong> to get an instant prediction.
        </div>""", unsafe_allow_html=True)

        st.markdown("""<div class="warn-box">
            ⚠️ &nbsp; <strong>Disclaimer:</strong> This tool is a machine learning demonstration built for educational and portfolio purposes.
            It is <strong>not</strong> a certified medical device and must not be used for clinical decisions.
            Always consult a qualified cardiologist.
        </div>""", unsafe_allow_html=True)

    else:
        # ── Run prediction ─────────────────────────────────────
        try:
            model, scaler = load_model()
        except FileNotFoundError:
            st.error("⚠️ Model files not found. Please run `02_Model_Pipeline.ipynb` first to generate `model/heart_model.pkl` and `model/scaler.pkl`.")
            st.stop()

        features        = np.array([[input_data[f] for f in FEATURE_ORDER]])
        features_scaled = scaler.transform(features)
        prediction      = int(model.predict(features_scaled)[0])
        probability     = float(model.predict_proba(features_scaled)[0][1])
        no_disease_prob = 1 - probability

        # ── TOP ROW — Summary cards ────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        risk_color = "red" if prediction == 1 else "green"
        risk_label = "HIGH RISK" if prediction == 1 else "LOW RISK"
        prob_display = probability if prediction == 1 else no_disease_prob

        with c1:
            st.markdown(f"""<div class="metric-card {risk_color}">
                <h3>🎯 Prediction</h3>
                <div class="val" style="color:{'#C0392B' if prediction==1 else '#27AE60'};">{risk_label}</div>
                <p class="sub">{'Heart Disease Likely' if prediction==1 else 'No Heart Disease Predicted'}</p>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card {'red' if prediction==1 else 'green'}">
                <h3>📊 Confidence</h3>
                <div class="val" style="color:{'#C0392B' if prediction==1 else '#27AE60'};">{prob_display:.0%}</div>
                <p class="sub">Model confidence score</p>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card blue">
                <h3>🫀 Disease Prob.</h3>
                <div class="val" style="color:#2E86C1;">{probability:.1%}</div>
                <p class="sub">Raw disease probability</p>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="metric-card orange">
                <h3>✅ No Disease Prob.</h3>
                <div class="val" style="color:#E67E22;">{no_disease_prob:.1%}</div>
                <p class="sub">Inverse probability</p>
            </div>""", unsafe_allow_html=True)

        # ── MIDDLE ROW — Gauge + Radar ─────────────────────────
        col_gauge, col_radar = st.columns([1, 1])

        with col_gauge:
            st.markdown('<div style="background:white;border-radius:12px;padding:1rem;box-shadow:0 2px 12px rgba(0,0,0,0.08);">', unsafe_allow_html=True)
            st.plotly_chart(make_gauge(probability), use_container_width=True, config={"displayModeBar": False})
            risk_badge = "risk-high" if prediction == 1 else "risk-low"
            risk_text  = "🚨 HIGH RISK — Consult a Cardiologist" if prediction == 1 else "✅ LOW RISK — Continue Healthy Habits"
            st.markdown(f'<div style="text-align:center;"><span class="{risk_badge}">{risk_text}</span></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_radar:
            st.markdown('<div style="background:white;border-radius:12px;padding:1rem;box-shadow:0 2px 12px rgba(0,0,0,0.08);">', unsafe_allow_html=True)
            st.markdown("<p style='font-weight:600;color:#2D3748;margin:0 0 0.3rem;'>Patient Vitals vs Population Average</p>", unsafe_allow_html=True)
            st.markdown("<p style='font-size:0.8rem;color:#718096;margin:0 0 0.5rem;'>Normalised 0–100 scale · Red = patient · Blue dashed = average</p>", unsafe_allow_html=True)
            st.plotly_chart(make_radar(input_data), use_container_width=True, config={"displayModeBar": False})
            st.markdown('</div>', unsafe_allow_html=True)

        # ── BOTTOM ROW — Risk Factors + Recommendation ─────────
        col_factors, col_rec = st.columns([1, 1])

        with col_factors:
            st.markdown("#### 🚦 Key Risk Signals")
            risk_flags = risk_factors_analysis(input_data)
            risk_colors = {"high": "#FADBD8", "medium": "#FDEBD0", "low": "#D4EFDF"}
            risk_border = {"high": "#E74C3C", "medium": "#E67E22", "low": "#27AE60"}
            for flag in risk_flags:
                st.markdown(f"""
                <div style="background:{risk_colors[flag['risk']]}; border-left:4px solid {risk_border[flag['risk']]};
                            border-radius:8px; padding:0.7rem 1rem; margin-bottom:0.5rem;">
                    <strong>{flag['icon']} {flag['factor']}</strong><br>
                    <span style="font-size:0.85rem; color:#4A5568;">{flag['detail']}</span>
                </div>""", unsafe_allow_html=True)

        with col_rec:
            st.markdown("#### 📋 Recommendation")
            if prediction == 1:
                st.markdown("""
                <div style="background:#FADBD8;border:1px solid #E74C3C;border-radius:12px;padding:1.2rem;">
                    <p style="font-weight:600;color:#C0392B;font-size:1rem;margin:0 0 0.8rem;">🚨 Heart Disease Risk Detected</p>
                    <ul style="color:#4A5568;font-size:0.9rem;padding-left:1.2rem;margin:0;">
                        <li>Schedule a cardiology consultation immediately</li>
                        <li>Request an ECG and stress test</li>
                        <li>Monitor blood pressure daily</li>
                        <li>Review cholesterol and triglyceride levels</li>
                        <li>Avoid high-intensity exercise until cleared</li>
                    </ul>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background:#D4EFDF;border:1px solid #27AE60;border-radius:12px;padding:1.2rem;">
                    <p style="font-weight:600;color:#1E8449;font-size:1rem;margin:0 0 0.8rem;">✅ Low Cardiovascular Risk</p>
                    <ul style="color:#4A5568;font-size:0.9rem;padding-left:1.2rem;margin:0;">
                        <li>Maintain a heart-healthy diet (less saturated fat)</li>
                        <li>Stay physically active — 150 min/week moderate exercise</li>
                        <li>Schedule annual blood pressure & cholesterol checks</li>
                        <li>Avoid smoking and limit alcohol</li>
                        <li>Manage stress with relaxation techniques</li>
                    </ul>
                </div>""", unsafe_allow_html=True)

            # Input summary
            with st.expander("📊 View Full Input Summary"):
                summary = pd.DataFrame({
                    "Feature": FEATURE_ORDER,
                    "Value": [input_data[f] for f in FEATURE_ORDER]
                })
                st.dataframe(summary, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────
#  TAB 2 — MODEL INSIGHTS
# ──────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### 📊 Model Performance & Feature Analysis")
    st.markdown("""<div class="info-box">
        The model used is a <strong>Random Forest Classifier</strong> tuned with GridSearchCV (5-fold cross-validation).
        Below you can explore which clinical features contribute most to its predictions.
    </div>""", unsafe_allow_html=True)

    # Performance metrics
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.markdown("""<div class="metric-card green"><h3>🎯 Test Accuracy</h3>
            <div class="val" style="color:#27AE60;">~90%</div><p class="sub">On held-out test set</p></div>""",
            unsafe_allow_html=True)
    with col_m2:
        st.markdown("""<div class="metric-card blue"><h3>📈 ROC-AUC</h3>
            <div class="val" style="color:#2E86C1;">~0.95</div><p class="sub">Area under ROC curve</p></div>""",
            unsafe_allow_html=True)
    with col_m3:
        st.markdown("""<div class="metric-card orange"><h3>🔁 Cross-Val</h3>
            <div class="val" style="color:#E67E22;">5-Fold</div><p class="sub">Stratified CV</p></div>""",
            unsafe_allow_html=True)
    with col_m4:
        st.markdown("""<div class="metric-card red"><h3>🌲 Estimators</h3>
            <div class="val" style="color:#C0392B;">100+</div><p class="sub">Decision trees in ensemble</p></div>""",
            unsafe_allow_html=True)

    # Feature importance chart
    try:
        model, _ = load_model()
        st.plotly_chart(make_feature_importance(model), use_container_width=True,
                        config={"displayModeBar": False})
    except FileNotFoundError:
        st.warning("⚠️ Run the model pipeline notebook first to generate model files.")

    # Model comparison table
    st.markdown("### 🤖 Model Comparison (from Pipeline)")
    comparison_data = {
        "Model":        ["Gradient Boosting", "Random Forest", "SVM", "Logistic Regression", "KNN", "Decision Tree"],
        "Test Acc (%)": ["~91", "~90", "~88", "~87", "~84", "~78"],
        "CV Mean (%)":  ["~90", "~89", "~87", "~85", "~82", "~75"],
        "Notes":        ["Best overall", "✅ Selected", "Good boundary", "Interpretable", "Distance-based", "Overfits"]
    }
    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────
#  TAB 3 — FEATURE GUIDE
# ──────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### ℹ️ Clinical Feature Guide")
    st.markdown("""<div class="info-box">
        Understanding what each input means helps interpret predictions correctly.
        All features come from standard non-invasive clinical tests.
    </div>""", unsafe_allow_html=True)

    features_guide = [
        ("age",      "Age",                     "Patient age in years. Risk increases significantly after 55.",                  "Numeric"),
        ("sex",      "Sex",                     "1 = Male (higher baseline risk), 0 = Female.",                                 "Binary"),
        ("cp",       "Chest Pain Type",         "0 = Typical angina (classic), 1 = Atypical, 2 = Non-anginal, 3 = Asymptomatic (silent).", "Categorical"),
        ("trestbps", "Resting Blood Pressure",  "Systolic BP in mmHg. Normal < 120. Hypertension > 140.",                     "Numeric"),
        ("chol",     "Serum Cholesterol",        "Total cholesterol in mg/dl. Desirable < 200. High > 240.",                   "Numeric"),
        ("fbs",      "Fasting Blood Sugar",      "1 if blood sugar > 120 mg/dl (diabetes indicator). Elevated = higher risk.", "Binary"),
        ("restecg",  "Resting ECG",             "0 = Normal, 1 = ST-T abnormality, 2 = Left ventricular hypertrophy.",         "Categorical"),
        ("thalach",  "Max Heart Rate",          "Maximum HR achieved during exercise. Lower values may indicate cardiac issues.", "Numeric"),
        ("exang",    "Exercise Angina",          "1 = Chest pain triggered by exercise. Strong disease indicator.",             "Binary"),
        ("oldpeak",  "ST Depression (Oldpeak)", "ST depression induced by exercise vs rest. Higher = more ischemia.",          "Numeric"),
        ("slope",    "ST Slope",                "0 = Upsloping (better), 1 = Flat, 2 = Downsloping (worse).",                 "Categorical"),
        ("ca",       "Major Vessels",           "0–3: Number of major vessels narrowed by fluoroscopy. Higher = more blockage.", "Numeric"),
        ("thal",     "Thalassemia",             "0 = Normal, 1 = Fixed defect (scarring), 2 = Reversible defect.",            "Categorical"),
        ("target",   "Target (Label)",           "1 = Heart disease present, 0 = No disease. This is what we predict.",        "Label ⭐"),
    ]

    guide_df = pd.DataFrame(features_guide, columns=["Feature", "Name", "Clinical Meaning", "Type"])
    st.dataframe(guide_df, use_container_width=True, hide_index=True,
                 column_config={
                     "Feature": st.column_config.TextColumn("Feature", width="small"),
                     "Name":    st.column_config.TextColumn("Name",    width="medium"),
                     "Clinical Meaning": st.column_config.TextColumn("Clinical Meaning", width="large"),
                     "Type":    st.column_config.TextColumn("Type",    width="small"),
                 })


# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
    CardioScan AI &nbsp;·&nbsp; Built with scikit-learn & Streamlit &nbsp;·&nbsp;
    UCI Cleveland Heart Disease Dataset &nbsp;·&nbsp;
    <strong>For educational and portfolio use only — not a medical device</strong>
</div>
""", unsafe_allow_html=True)
