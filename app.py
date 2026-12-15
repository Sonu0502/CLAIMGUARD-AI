import shap
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import textwrap
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.ensemble import IsolationForest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ClaimGuard AI | Healthcare Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM DESIGN
# =====================================================


st.html("""
<style>

/* =========================================
   CLAIMGUARD AI - CYBER HEALTHCARE THEME
========================================= */

:root {
    --bg: #050B0B;
    --panel: #0B1515;
    --panel2: #101E1C;
    --border: rgba(42, 211, 153, 0.18);
    --green: #16D69A;
    --cyan: #35E5D0;
    --text: #F2FAF7;
    --muted: #91AAA2;
}

/* MAIN BACKGROUND */

.stApp {
    background:
        radial-gradient(ellipse at 85% 5%, rgba(0, 190, 135, 0.09), transparent 35%),
        radial-gradient(ellipse at 5% 80%, rgba(0, 150, 150, 0.06), transparent 35%),
        var(--bg);
    color: var(--text);
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-weight: 750 !important;
    letter-spacing: -0.7px;
}

p, label, .stMarkdown {
    color: #C0D1CA;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091311, #050B0B);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: #DCEBE5;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 9px;
    padding: 7px 10px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(22, 214, 154, 0.10);
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(145deg, #10221D, #0A1413);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 23px;
    min-height: 130px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
    transition: all 0.25s ease;
}

.metric-card:hover {
    border-color: rgba(22, 214, 154, 0.65);
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(22, 214, 154, 0.10);
}

.metric-label {
    color: #91AAA2;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.4px;
}

.metric-value {
    color: #F4FFF9;
    font-size: 32px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: var(--green);
    font-size: 12px;
    margin-top: 6px;
}

/* HERO SECTION */

.hero {
    background:
        radial-gradient(circle at 85% 40%, rgba(22, 214, 154, 0.15), transparent 35%),
        linear-gradient(120deg, #10221D, #081110 75%);
    border: 1px solid rgba(22, 214, 154, 0.25);
    border-radius: 22px;
    padding: 36px;
    margin-bottom: 28px;
    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.30);
}

.hero-small {
    color: var(--green);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2.5px;
}

.hero-title {
    color: white;
    font-size: 42px;
    font-weight: 850;
    margin-top: 12px;
    letter-spacing: -1.5px;
}

.hero-desc {
    color: #AFC5BB;
    font-size: 15px;
    margin-top: 12px;
    line-height: 1.7;
}

/* SECTION PANELS */

.section-card {
    background: linear-gradient(145deg, #101D19, #0A1211);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.20);
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(110deg, #12C98D, #16D69A);
    color: #03120D !important;
    border: 1px solid rgba(22, 214, 154, 0.4);
    border-radius: 10px;
    font-weight: 800;
    padding: 9px 20px;
    transition: all 0.25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #35E5B0;
    color: #03120D !important;
    border-color: #35E5B0;
    box-shadow: 0 0 20px rgba(22, 214, 154, 0.25);
    transform: translateY(-2px);
}

/* INPUTS AND SELECT BOXES */

div[data-baseweb="select"] > div {
    background-color: #101D19;
    border: 1px solid #25483B;
    border-radius: 9px;
}

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #101D19 !important;
    color: white !important;
    border: 1px solid #25483B !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploader"] {
    background: #0C1915;
    border: 1px dashed rgba(22, 214, 154, 0.45);
    border-radius: 14px;
    padding: 15px;
}

/* DATA TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid #25483B;
    border-radius: 13px;
    overflow: hidden;
}

/* EXPANDERS */

[data-testid="stExpander"] {
    background: #0D1915;
    border: 1px solid var(--border);
    border-radius: 12px;
}

/* ALERTS */

[data-testid="stAlert"] {
    background: #10221D;
    border: 1px solid var(--border);
    border-radius: 12px;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #203B31;
}

.stTabs [data-baseweb="tab"] {
    color: #9DB5AA;
}

.stTabs [aria-selected="true"] {
    color: var(--green) !important;
}

/* DIVIDERS AND SCROLLBAR */

hr {
    border-color: #203B31;
}

::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #050B0B;
}

::-webkit-scrollbar-thumb {
    background: #176B50;
    border-radius: 10px;
}

/* FOOTER */

footer {
    visibility: hidden;
}

/* ANIMATION */

@keyframes glow {
    0% { box-shadow: 0 0 5px rgba(22, 214, 154, 0.05); }
    50% { box-shadow: 0 0 18px rgba(22, 214, 154, 0.12); }
    100% { box-shadow: 0 0 5px rgba(22, 214, 154, 0.05); }
}

.metric-card {
    animation: glow 4s infinite ease-in-out;
}

</style>
""")



# =====================================================
# LOAD DATA

@st.cache_data
def load_data():

    original = pd.read_csv(
        "2008_BSA_Inpatient_Claims_PUF.csv"
    )

    import zipfile

    with zipfile.ZipFile("isolation_forest_results.zip", "r") as z:
        with z.open("isolation_forest_results.csv") as f:
            isolation = pd.read_csv(f)

    import zipfile

    with zipfile.ZipFile("peer_group_results.zip", "r") as z:
        with z.open("peer_group_results.csv") as f:
            peer = pd.read_csv(f)

    rf_metrics = pd.read_csv("random_forest_metrics.csv")

    # Match claim IDs by original row order.
    # The preprocessing and peer-group scripts preserve row order.
    if len(peer) != len(original):
        raise ValueError(
            "Peer results and original dataset have different row counts."
        )

    peer.insert(
        0,
        "IP_CLM_ID",
        original["IP_CLM_ID"].values
    )

    if len(isolation) != len(original):
        raise ValueError(
            "Isolation Forest results and original dataset have different row counts."
        )

    if "IP_CLM_ID" not in isolation.columns:
        isolation.insert(
            0,
            "IP_CLM_ID",
            original["IP_CLM_ID"].values
        )

    return original, isolation, peer, rf_metrics
try:
    original, isolation, peer, rf_metrics = load_data()

except Exception as e:
    st.error(f"Data loading error: {e}")
    st.stop()

# =====================================================
# GLOBAL METRICS
# =====================================================

total = len(original)

flagged = int(
    (isolation["anomaly_flag"] == 1).sum()
)

normal = total - flagged

flagged_percentage = (
    flagged / total * 100 if total else 0
)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🏥 CLAIMGUARD AI")

    st.caption("HEALTHCARE INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Upload & Analyse",
            "Claim Investigation",
            "Peer Group Analysis",
            "Model Performance"
        ]
    )

    st.divider()

    st.markdown("### PROJECT INFORMATION")

    st.caption("Dataset: CMS 2008 BSA")

    st.caption("Model: Isolation Forest")

    st.caption("Experiment: Random Forest")

    st.caption("Framework: Streamlit")

    st.divider()

    st.success("Dataset loaded successfully")


# =====================================================
# HELPER: KPI CARD
# =====================================================

def metric_card(label, value, note):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# HELPER: DARK CHART
# =====================================================

def style_chart(fig, ax):

    fig.patch.set_facecolor("#14243A")
    ax.set_facecolor("#14243A")

    ax.tick_params(colors="#C2D3E2")

    ax.xaxis.label.set_color("#C2D3E2")
    ax.yaxis.label.set_color("#C2D3E2")

    ax.title.set_color("#FFFFFF")

    for spine in ax.spines.values():
        spine.set_color("#35516B")

    ax.grid(
        axis="y",
        color="#35516B",
        alpha=0.4
    )


# =====================================================
# OVERVIEW PAGE
# =====================================================


if page == "Overview":

    # =========================================
    # HERO - CLAIMGUARD AI
    # =========================================

    st.html("""
    <div class="hero" style="
        display: grid;
        grid-template-columns: 1.1fr 0.9fr;
        gap: 25px;
        align-items: center;
        min-height: 310px;
        padding: 35px;
        overflow: hidden;
    ">

        <div>
            <div class="hero-small">
                ✦ AI-POWERED HEALTHCARE INTELLIGENCE
            </div>

            <div class="hero-title" style="
                font-size: clamp(30px, 4vw, 48px);
                line-height: 1.12;
                margin-top: 20px;
            ">
                Smarter Claims.<br>
                Faster <span style="color:#16D69A;">
                Detection.</span>
            </div>

            <div class="hero-desc">
                Intelligent healthcare claim monitoring.
                Identify unusual billing patterns, investigate
                anomalies and make data-driven decisions.
            </div>

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:12px;
                margin-top:25px;
            ">
                <span style="
                    background:#16D69A;
                    color:#03120D;
                    padding:11px 19px;
                    border-radius:9px;
                    font-weight:800;
                    font-size:13px;
                ">
                    AI DETECTION ENGINE
                </span>

                <span style="
                    border:1px solid #42695A;
                    color:#DCEBE5;
                    padding:11px 19px;
                    border-radius:9px;
                    font-size:13px;
                ">
                    CLAIM INTELLIGENCE →
                </span>
            </div>
        </div>

        <div style="
            min-height:245px;
            display:flex;
            justify-content:center;
            align-items:center;
            position:relative;
            background:radial-gradient(
                circle,
                rgba(22,214,154,0.17),
                rgba(22,214,154,0.03) 45%,
                transparent 70%
            );
        ">

            <div style="
                width:205px;
                height:205px;
                border-radius:50%;
                border:1px solid rgba(22,214,154,0.5);
                display:flex;
                align-items:center;
                justify-content:center;
                box-shadow:
                    0 0 30px rgba(22,214,154,0.15),
                    inset 0 0 30px rgba(22,214,154,0.10);
                background:rgba(9,25,19,0.65);
            ">

                <div style="text-align:center;">
                    <div style="
                        font-size:62px;
                        color:#16D69A;
                        text-shadow:0 0 25px #16D69A;
                    ">
                        ◈
                    </div>

                    <div style="
                        color:#FFFFFF;
                        font-size:17px;
                        font-weight:800;
                        letter-spacing:2px;
                    ">
                        CLAIM AI
                    </div>

                    <div style="
                        color:#16D69A;
                        font-size:10px;
                        margin-top:8px;
                        letter-spacing:2px;
                    ">
                        INTELLIGENCE ACTIVE
                    </div>
                </div>

            </div>
        </div>

    </div>
    """)

    # =========================================
    # FEATURE STRIP
    # =========================================

    f1, f2, f3, f4 = st.columns(4)

    features = [
        ("◈", "AI DIAGNOSTICS", "Machine learning insights"),
        ("⌁", "CLAIM MONITORING", "Automated pattern analysis"),
        ("◇", "RISK INTELLIGENCE", "Unusual claim detection"),
        ("▥", "DATA ANALYTICS", "Healthcare benchmarking")
    ]

    for col, feature in zip([f1, f2, f3, f4], features):

        with col:
            st.html(f"""
            <div style="
                background:#0B1713;
                border:1px solid rgba(42,211,153,0.17);
                border-radius:13px;
                padding:16px;
                min-height:105px;
            ">
                <div style="
                    color:#16D69A;
                    font-size:25px;
                    margin-bottom:8px;
                ">
                    {feature[0]}
                </div>

                <div style="
                    color:#EAF7F0;
                    font-size:11px;
                    font-weight:800;
                    letter-spacing:0.7px;
                ">
                    {feature[1]}
                </div>

                <div style="
                    color:#8FA79C;
                    font-size:10px;
                    margin-top:5px;
                ">
                    {feature[2]}
                </div>
            </div>
            """)

    

    # =========================================
    # SYSTEM OVERVIEW
    # =========================================

    st.markdown("## ◈ System Overview")

    st.caption(
        "Real-time summary of the CMS inpatient claim dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL CLAIMS",
            f"{total:,}",
            "CMS inpatient records"
        )

    with c2:
        metric_card(
            "NORMAL CLAIMS",
            f"{normal:,}",
            "Not flagged by Isolation Forest"
        )

    with c3:
        metric_card(
            "UNUSUAL CLAIMS",
            f"{flagged:,}",
            "Require further review"
        )

    with c4:
        metric_card(
            "FLAGGED RATE",
            f"{flagged_percentage:.2f}%",
            "Isolation Forest output"
        )

    st.write("")

    # =========================================
    # ANALYTICS SECTION
    # =========================================

    st.markdown("## ◈ Claim Analytics")

    left, right = st.columns(2)

    
    # ANOMALY DISTRIBUTION
    with left:

     st.markdown("### Anomaly Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))

    # Dark cyber theme
    fig.patch.set_facecolor("#050B0B")
    ax.set_facecolor("#0B1515")

    # Chart bars
    bars = ax.bar(
        ["Normal", "Unusual"],
        [normal, flagged],
        color=["#16D69A", "#F0A35E"],
        width=0.55,
        edgecolor="#35E5D0",
        linewidth=0.8
    )

    # Chart title and labels
    ax.set_title(
        "Isolation Forest Classification",
        color="white",
        fontsize=14,
        fontweight="bold",
        pad=18
    )

    ax.set_ylabel(
        "Number of Claims",
        color="#C0D1CA",
        fontsize=10
    )

    ax.tick_params(axis="x", colors="white", labelsize=10)
    ax.tick_params(axis="y", colors="#C0D1CA", labelsize=9)

    # Subtle grid
    ax.grid(
        axis="y",
        color="#29443A",
        linestyle="--",
        linewidth=0.6,
        alpha=0.6
    )

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["bottom"].set_color("#29443A")
    ax.spines["left"].set_color("#29443A")

    # Add values above bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color="white",
            fontsize=10,
            fontweight="bold"
        )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # PAYMENT DISTRIBUTION
    with right:

        st.markdown("### Payment Quintile Distribution")

        payment = (
            original["IP_DRG_QUINT_PMT_CD"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            payment.index.astype(str),
            payment.values,
            color="#35E5D0"
        )

        ax.set_xlabel("Payment Quintile")
        ax.set_ylabel("Number of Claims")
        ax.set_title("Claim Payment Distribution")

        style_chart(fig, ax)

        st.pyplot(fig)
        plt.close(fig)

    left, right = st.columns(2)

    # LENGTH OF STAY
    with left:

        st.markdown("### Length of Stay")

        los = (
            original["IP_CLM_DAYS_CD"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            los.index.astype(str),
            los.values,
            color="#16D69A"
        )

        ax.set_xlabel("Length of Stay Category")
        ax.set_ylabel("Number of Claims")
        ax.set_title("Inpatient Stay Distribution")

        style_chart(fig, ax)

        st.pyplot(fig)
        plt.close(fig)

    # TOP DRG CATEGORIES
    with right:

        st.markdown("### Top DRG Categories")

        drg = (
            original["IP_CLM_BASE_DRG_CD"]
            .value_counts()
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.barh(
            drg.index.astype(str)[::-1],
            drg.values[::-1],
            color="#35BFA5"
        )

        ax.set_xlabel("Number of Claims")
        ax.set_title("Top 10 Base DRG Categories")

        style_chart(fig, ax)

        st.pyplot(fig)
        plt.close(fig)

    # =========================================
    # INTERPRETATION
    # =========================================

    st.divider()

    st.info(
        "Interpretation: Isolation Forest identifies unusual "
        "patterns based on its input features. A flagged claim "
        "is not automatically a fraudulent claim and requires "
        "further investigation."
    )


# =====================================================
# CLAIM INVESTIGATION
# =====================================================
elif page == "Claim Investigation":

    st.markdown("## 🔎 Claim Investigation")
    st.caption("Explore and investigate unusual inpatient claims.")

    # Prepare claim data
    filtered = isolation.copy()
    # Generate reasons for claim review

    
      # Attach peer group information
    peer_info = peer[
        [
            "IP_CLM_ID",
            "peer_group_rare_flag",
            "peer_group_combo_percentage",
            "peer_group_combo_count",
            "peer_payment_rare_flag",
            "peer_payment_percentage",
            "peer_los_rare_flag",
            "peer_los_percentage"
        ]
    ]

    filtered = filtered.merge(
        peer_info,
        on="IP_CLM_ID",
        how="left"
    )

    # Replace missing peer-group values with 0
    filtered["peer_group_rare_flag"] = (
        filtered["peer_group_rare_flag"].fillna(0).astype(int)
    )

    filtered["peer_group_combo_percentage"] = (
        filtered["peer_group_combo_percentage"].fillna(0)
    )

    # Normalize category columns
    filtered["IP_CLM_BASE_DRG_CD"] = (
        filtered["IP_CLM_BASE_DRG_CD"].astype(str)
    )

    # ---------------- FILTERS ----------------

    st.markdown("### Advanced Claim Filters")

    col1, col2 = st.columns(2)

    with col1:
        selected_drg = st.selectbox(
            "DRG Category",
            ["All"] + sorted(
                filtered["IP_CLM_BASE_DRG_CD"].unique()
            )
        )

    with col2:
        status_filter = st.selectbox(
            "Claim Status",
            ["Unusual", "Normal", "All"]
        )

    col3, col4 = st.columns(2)

    with col3:
        gender_filter = st.selectbox(
            "Gender",
            ["All", "1", "2"]
        )

    with col4:
        age_filter = st.selectbox(
            "Age Category",
            ["All", "1", "2", "3", "4", "5", "6"]
        )

    col5, col6 = st.columns(2)

    with col5:
        payment_filter = st.selectbox(
            "Payment Quintile",
            ["All", "1", "2", "3", "4", "5"]
        )

    with col6:
        severity_filter = st.selectbox(
            "Review Priority",
            ["All", "High", "Medium", "Low"]
        )

    # ---------------- APPLY FILTERS ----------------

    if selected_drg != "All":
        filtered = filtered[
            filtered["IP_CLM_BASE_DRG_CD"] == selected_drg
        ]

    if status_filter == "Unusual":
        filtered = filtered[
            filtered["anomaly_flag"] == 1
        ]

    elif status_filter == "Normal":
        filtered = filtered[
            filtered["anomaly_flag"] == 0
        ]

    if gender_filter != "All":
        filtered = filtered[
            filtered["BENE_SEX_IDENT_CD"].astype(str)
            == gender_filter
        ]

    if age_filter != "All":
        filtered = filtered[
            filtered["BENE_AGE_CAT_CD"].astype(str)
            == age_filter
        ]

    if payment_filter != "All":
        filtered = filtered[
            filtered["IP_DRG_QUINT_PMT_CD"].astype(str)
            == payment_filter
        ]

    # ---------------- SEVERITY ----------------

    flagged_scores = pd.to_numeric(
        isolation.loc[
            isolation["anomaly_flag"] == 1,
            "anomaly_score"
        ],
        errors="coerce"
    ).dropna()

    if len(flagged_scores) > 0:
        q50 = flagged_scores.quantile(0.50)
        q90 = flagged_scores.quantile(0.90)
    else:
        q50 = 0
        q90 = 0

    def assign_severity(row):

        if row["anomaly_flag"] == 0:
            return "Normal"

        if row["anomaly_score"] >= q90:
            return "High"

        elif row["anomaly_score"] >= q50:
            return "Medium"

        return "Low"

    filtered["Severity"] = filtered.apply(
        assign_severity,
        axis=1
    )

    if severity_filter != "All":
        filtered = filtered[
            filtered["Severity"] == severity_filter
        ]

    
        # ---------------- REVIEW REASONS ----------------

    def explain_claim(row):

        if row["anomaly_flag"] == 0:
            return "Normal - Not flagged by the model."

        reasons = []

        if row["peer_payment_rare_flag"] == 1:
            reasons.append("payment pattern is uncommon")

        if row["peer_los_rare_flag"] == 1:
            reasons.append("hospital stay is uncommon")

        if row["peer_group_rare_flag"] == 1:
            reasons.append("payment and stay combination is uncommon")

        if reasons:
            return (
                f"Flagged because its {' and '.join(reasons)} "
                f"compared to other claims in DRG {row['IP_CLM_BASE_DRG_CD']}."
            )

        return (
            f"Flagged because its overall details look unusual to the model. "
            f"However, its payment and hospital stay patterns are common "
            f"for DRG {row['IP_CLM_BASE_DRG_CD']}."
        )

    filtered["Review Reason"] = filtered.apply(
        explain_claim,
        axis=1
    )
  
    # ---------------- DISPLAY RESULTS ----------------

    st.divider()

    st.markdown("### Investigation Results")

    st.metric("Matching Claims", f"{len(filtered):,}")

    display_cols = [
        "IP_CLM_ID",
        "BENE_SEX_IDENT_CD",
        "BENE_AGE_CAT_CD",
        "IP_CLM_BASE_DRG_CD",
        "IP_DRG_QUINT_PMT_CD",
        "IP_DRG_QUINT_PMT_AVG",
        "IP_CLM_DAYS_CD",
        "anomaly_score",
        "Severity",
        "Review Reason"
    ]

    st.dataframe(
        filtered[display_cols].head(1000),
        use_container_width=True,
        hide_index=True
    )
        # ---------------- CLAIM DETAILS PANEL ----------------

    st.divider()

    st.markdown("### 🔍 Individual Claim Details")

    if not filtered.empty:

        selected_claim = st.selectbox(
            "Select Claim ID",
            filtered["IP_CLM_ID"].tolist()
        )

        claim = filtered[
            filtered["IP_CLM_ID"] == selected_claim
        ].iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Claim ID", str(claim["IP_CLM_ID"]))

        with col2:
            st.metric("Anomaly Score", f"{claim['anomaly_score']:.4f}")

        with col3:
            st.metric("Review Priority", claim["Severity"])

        st.markdown("#### Claim Information")

        details = {
            "Gender": claim["BENE_SEX_IDENT_CD"],
            "Age Category": claim["BENE_AGE_CAT_CD"],
            "DRG Category": claim["IP_CLM_BASE_DRG_CD"],
            "Payment Quintile": claim["IP_DRG_QUINT_PMT_CD"],
            "Average DRG Payment": claim["IP_DRG_QUINT_PMT_AVG"],
            "Length of Stay": claim["IP_CLM_DAYS_CD"],

            "Payment Frequency within DRG (%)":
                round(claim["peer_payment_percentage"], 2),

            "Length of Stay Frequency within DRG (%)":
                round(claim["peer_los_percentage"], 2),

            "DRG-Payment-Stay Combination Frequency (%)":
                round(claim["peer_group_combo_percentage"], 2),

            "Peer Group Claim Count":
                int(claim["peer_group_combo_count"]),

            "Review Reason": claim["Review Reason"]
        }
        clean_details = {
            key: value.item() if hasattr(value, "item") else value
            for key, value in details.items()
        }

        st.json(clean_details)
               
        
        # ---------------- SHAP EXPLANATION ----------------

        st.markdown("#### Why was this claim flagged?")

        if claim["anomaly_flag"] == 1:

          
            try:
                model = joblib.load(
                    "isolation_model.pkl"
                )

                preprocessor = joblib.load(
                    "preprocessor.pkl"
                )

                background = pd.read_csv(
                    "shap_background.csv"
                )

                feature_columns = [
                    "BENE_SEX_IDENT_CD",
                    "BENE_AGE_CAT_CD",
                    "IP_CLM_BASE_DRG_CD",
                    "IP_CLM_ICD9_PRCDR_CD",
                    "IP_CLM_DAYS_CD",
                    "IP_DRG_QUINT_PMT_CD",
                    "IP_DRG_QUINT_PMT_AVG"
                ]

                categorical_features = feature_columns[:-1]

                claim_input = pd.DataFrame(
                    [{col: claim[col] for col in feature_columns}]
                )

                # Create numeric codes for categorical features.
                # Keep a mapping to restore their original values.
                category_maps = {}

                for col in categorical_features:

                    combined = pd.concat(
                        [background[col], claim_input[col]],
                        ignore_index=True
                    )

                    unique_values = [
                        value for value in pd.unique(combined)
                        if not pd.isna(value)
                    ]

                    category_maps[col] = unique_values

                background_encoded = background[feature_columns].copy()
                claim_encoded = claim_input.copy()

                for col in categorical_features:

                    mapping = {
                        value: index
                        for index, value in enumerate(category_maps[col])
                    }

                    background_encoded[col] = (
                        background[col].map(mapping).fillna(-1).astype(float)
                    )

                    claim_encoded[col] = (
                        claim_input[col].map(mapping).fillna(-1).astype(float)
                    )

                background_encoded["IP_DRG_QUINT_PMT_AVG"] = pd.to_numeric(
                    background_encoded["IP_DRG_QUINT_PMT_AVG"],
                    errors="coerce"
                ).fillna(0)

                claim_encoded["IP_DRG_QUINT_PMT_AVG"] = pd.to_numeric(
                    claim_encoded["IP_DRG_QUINT_PMT_AVG"],
                    errors="coerce"
                ).fillna(0)

                # Calculate anomaly score using the original model
                def calculate_anomaly_score(data):

                    input_df = pd.DataFrame(
                        data,
                        columns=feature_columns
                    )

                    # Restore original categorical values
                    for col in categorical_features:

                        codes = pd.to_numeric(
                            input_df[col],
                            errors="coerce"
                        ).fillna(-1).round().astype(int)

                        original_values = category_maps[col]

                        decoded_values = [
                            np.nan if code < 0 or code >= len(original_values)
                            else original_values[code]
                            for code in codes
                        ]

                        input_df[col] = pd.Series(decoded_values)

                    input_df["IP_DRG_QUINT_PMT_AVG"] = pd.to_numeric(
                        input_df["IP_DRG_QUINT_PMT_AVG"],
                        errors="coerce"
                    ).fillna(0)

                    input_df["LOG_PAYMENT"] = np.log1p(
                        input_df["IP_DRG_QUINT_PMT_AVG"]
                    )

                    transformed = preprocessor.transform(input_df)

                    return -model.decision_function(transformed)

                # SHAP receives numeric data only
                explainer = shap.Explainer(
                    calculate_anomaly_score,
                    background_encoded,
                    algorithm="permutation"
                )

                shap_values = explainer(
                    claim_encoded,
                    max_evals=141
                )

                contributions = np.asarray(
                    shap_values.values
                ).reshape(-1)

                explanation = pd.DataFrame({
                    "Feature": feature_columns,
                    "Claim Value": claim_input.iloc[0].values,
                    "Contribution": contributions
                })

                explanation = explanation[
                    explanation["Contribution"] > 0
                ].sort_values(
                    "Contribution",
                    ascending=False
                ).head(3)

               
                
                if not explanation.empty:

                    st.write(
                        "These features contributed most "
                        "towards the unusual score:"
                    )

                    st.dataframe(
                        explanation,
                        use_container_width=True,
                        hide_index=True
                    )

                    # Human-readable explanation
                    st.markdown("#### Human-readable explanation")

                    feature_names = {
                        "IP_CLM_ICD9_PRCDR_CD": "procedure code",
                        "BENE_AGE_CAT_CD": "age category",
                        "IP_DRG_QUINT_PMT_CD": "payment quintile",
                        "BENE_SEX_IDENT_CD": "gender category",
                        "IP_CLM_BASE_DRG_CD": "DRG category",
                        "IP_CLM_DAYS_CD": "length of hospital stay",
                        "IP_DRG_QUINT_PMT_AVG": "average DRG payment"
                    }

                    top_features = [
                        feature_names.get(feature, feature)
                        for feature in explanation["Feature"].tolist()
                    ]

                    reason = ", ".join(top_features)

                    st.markdown(
                        f"""
                        <div style="
                            background-color: #ffffff;
                            padding: 18px;
                            border-radius: 8px;
                            font-size: 16px;
                            line-height: 1.6;
                        ">
                            <p style="color: #000000 !important; margin: 0;">
                                This claim was flagged mainly because
                                {reason} contributed to the model's unusual
                                score. These contributions explain the
                                model's decision and do not independently
                                indicate fraud.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:

                    st.info(
                        "No individual feature showed a positive "
                        "contribution in this explanation."
                    )

            except Exception as e:

                st.error(f"SHAP explanation error: {e}")

        else:

            st.success(
                "This claim was not flagged by the anomaly detection model."
            )


                  


# =====================================================
# PEER GROUP ANALYSIS
# =====================================================

elif page == "Peer Group Analysis":

    st.markdown("## 📊 Peer Group Benchmarking")

    st.caption(
        "Compare payment quintile and length-of-stay combinations "
        "within the same DRG category."
    )

    rare = peer[
        peer["peer_group_rare_flag"] == 1
    ]

    common = len(peer) - len(rare)

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TOTAL CLAIMS",
            f"{len(peer):,}",
            "Peer-group records"
        )

    with c2:
        metric_card(
            "RARE COMBINATIONS",
            f"{len(rare):,}",
            "Below 1% within DRG"
        )

    with c3:
        metric_card(
            "COMMON COMBINATIONS",
            f"{common:,}",
            "At or above 1% within DRG"
        )

    st.write("")

    st.markdown("### Rare Combination Examples")

    st.dataframe(
        rare[
            [
                "IP_CLM_ID",
                "IP_CLM_BASE_DRG_CD",
                "IP_DRG_QUINT_PMT_CD",
                "IP_CLM_DAYS_CD",
                "peer_group_combo_count",
                "peer_group_combo_percentage"
            ]
        ].head(1000),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Rare Claims",
        rare.to_csv(index=False),
        "rare_peer_group_claims.csv",
        "text/csv"
    )

    st.warning(
        "Rare combinations are statistical screening signals. "
        "They are not evidence of incorrect billing or fraud."
    )


# =====================================================

# RANDOM FOREST PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.markdown("## 🧠 Model Performance Laboratory")

    st.caption(
        "Random Forest evaluation using controlled synthetic "
        "anomaly labels."
    )

    st.warning(
        "These metrics describe the synthetic experiment, "
        "not real-world fraud detection performance."
    )

    # Load actual test predictions
    rf_results = pd.read_csv(
        "random_forest_results.csv"
    )

    # Actual labels and model predictions
    y_true = rf_results["synthetic_label"]
    y_pred = rf_results["predicted_label"]

    # Calculate metrics directly from test predictions
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "ACCURACY",
            f"{accuracy * 100:.2f}%",
            "Synthetic test"
        )

    with c2:
        metric_card(
            "PRECISION",
            f"{precision * 100:.2f}%",
            "Synthetic test"
        )

    with c3:
        metric_card(
            "RECALL",
            f"{recall * 100:.2f}%",
            "Synthetic test"
        )

    with c4:
        metric_card(
            "F1 SCORE",
            f"{f1 * 100:.2f}%",
            "Synthetic test"
        )

    st.write("")

    st.markdown("### Confusion Matrix")

    # Calculate confusion matrix from actual predictions
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    fig.patch.set_facecolor("#14243A")
    ax.set_facecolor("#14243A")

    ax.imshow(
        matrix,
        cmap="PuBuGn"
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        ["Normal", "Synthetic Anomaly"],
        color="white"
    )

    ax.set_yticklabels(
        ["Normal", "Synthetic Anomaly"],
        color="white"
    )

    ax.set_xlabel("Predicted Label", color="white")
    ax.set_ylabel("Actual Label", color="white")

    ax.set_title(
        "Random Forest Confusion Matrix",
        color="white"
    )

    for i in range(2):
        for j in range(2):

            text_color = (
                "white"
                if matrix[i, j] > matrix.max() / 2
                else "#172033"
            )

            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=14,
                fontweight="bold"
            )

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Evaluation Metrics")

    metrics_display = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Value": [
            accuracy,
            precision,
            recall,
            f1
        ]
    })

    metrics_display["Value"] = (
        metrics_display["Value"] * 100
    ).map(lambda x: f"{x:.2f}%")

    st.dataframe(
        metrics_display,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Synthetic anomalies were created by modifying selected "
        "payment, payment-quintile and length-of-stay values. "
        "All displayed evaluation metrics and the confusion matrix "
        "are calculated directly from the saved test labels and "
        "Random Forest predictions."
    )
    
    st.markdown("---")
    st.markdown("## 🔍 Random Forest — Original CMS Dataset")

    st.caption(
        "Applying the trained Random Forest model to the original CMS claims."
    )

    st.warning(
        "These are model-generated predictions, not confirmed fraud labels."
    )

    try:
        rf_model = joblib.load(
            "outputs/model_artifacts/random_forest_model.pkl"
        )

        rf_preprocessor = joblib.load(
            "outputs/model_artifacts/random_forest_preprocessor.pkl"
        )

        # Prepare original CMS features exactly as during training
        categorical_features = [
            "BENE_SEX_IDENT_CD",
            "BENE_AGE_CAT_CD",
            "IP_CLM_BASE_DRG_CD",
            "IP_CLM_ICD9_PRCDR_CD",
            "IP_CLM_DAYS_CD",
            "IP_DRG_QUINT_PMT_CD"
        ]

        X_original = original[categorical_features].copy()

        for col in categorical_features:
            X_original[col] = X_original[col].astype(str)

        X_original["LOG_PAYMENT"] = np.log1p(
            original["IP_DRG_QUINT_PMT_AVG"]
        )

        # Transform and predict
        X_original_encoded = rf_preprocessor.transform(
            X_original
        )

        rf_predictions = rf_model.predict(
            X_original_encoded
        )

        # Display results
        rf_normal = int((rf_predictions == 0).sum())
        rf_unusual = int((rf_predictions == 1).sum())
        rf_total = len(rf_predictions)

        rf_percentage = (
            rf_unusual / rf_total * 100
            if rf_total else 0
        )
        rf_total = len(rf_predictions)

        rf_percentage = (
            rf_unusual / rf_total * 100 if rf_total else 0
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "TOTAL CLAIMS",
                f"{rf_total:,}",
                "Original CMS dataset"
            )

        with c2:
            metric_card(
                "NORMAL CLAIMS",
                f"{rf_normal:,}",
                "Predicted normal"
            )

        with c3:
            metric_card(
                "UNUSUAL CLAIMS",
                f"{rf_unusual:,}",
                f"{rf_percentage:.2f}% of claims"
            )

        rf_original_results = original.copy()

        rf_original_results["RF_Predicted_Label"] = rf_predictions

        rf_original_results["RF_Prediction"] = np.where(
            rf_predictions == 1,
            "Unusual",
            "Normal"
        )

        st.markdown("### Prediction Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            ["Normal", "Unusual"],
            [rf_normal, rf_unusual]
        )

        ax.set_ylabel("Number of Claims")
        ax.set_title("Random Forest — Original CMS Claims")

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Original CMS Claim Predictions")

        st.dataframe(
            rf_original_results[
                rf_original_results["RF_Predicted_Label"] == 1
            ].head(100),
            use_container_width=True,
            hide_index=True
        )

        csv_data = rf_original_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Random Forest Predictions",
            data=csv_data,
            file_name="random_forest_cms_predictions.csv",
            mime="text/csv"
        )
         st.markdown("---")
    st.markdown("## ⚖️ Isolation Forest vs Random Forest")

    st.caption(
        "Comparison of model predictions on the original CMS dataset."
    )

    # Isolation Forest results
    if_normal = int((isolation["anomaly_flag"] == 0).sum())
    if_unusual = int((isolation["anomaly_flag"] == 1).sum())
    if_percentage = if_unusual / total * 100 if total else 0

    # Random Forest results
    rf_normal_count = int((rf_predictions == 0).sum())
    rf_unusual_count = int((rf_predictions == 1).sum())
    rf_total = len(rf_predictions)

    rf_percentage_count = (
        rf_unusual_count / rf_total * 100
        if rf_total else 0
    )

    comparison = pd.DataFrame({
        "Metric": [
            "Total Claims",
            "Normal Claims",
            "Unusual Claims",
            "Unusual Percentage"
        ],
        "Isolation Forest": [
            total,
            if_normal,
            if_unusual,
            f"{if_percentage:.2f}%"
        ],
        "Random Forest": [
            rf_total,
            rf_normal_count,
            rf_unusual_count,
            f"{rf_percentage_count:.2f}%"
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Unusual Claims Comparison")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        ["Isolation Forest", "Random Forest"],
        [if_unusual, rf_unusual_count]
    )

    ax.set_ylabel("Unusual Claims")
    ax.set_title("Model Prediction Comparison")

    st.pyplot(fig)
    plt.close(fig)
    

    except Exception as e:
        st.error(
            f"Random Forest original dataset analysis failed: {e}"
        )
        
   

    st.markdown("---")
    st.markdown("## 🏆 Recommended Model for CLAIMGUARD AI")

    st.success(
        "Isolation Forest is selected as the primary anomaly detection model."
    )

    st.markdown("""
    ### Why Isolation Forest?

    - The CMS dataset contains 588,415 inpatient claims.
    - It does not contain confirmed fraud labels.
    - Isolation Forest does not require labelled training data.
    - It identifies unusual claim patterns using unsupervised learning.

    ### Role of Random Forest

    Random Forest is used as a supporting classification model.
    It learns from artificially generated anomaly labels.

    ### Final Project Architecture

    | Model | Role |
    |---|---|
    | Isolation Forest | Primary anomaly detector |
    | Random Forest | Supporting classifier |
    | Peer Group Analysis | Identifies rare claim patterns |

    ### Conclusion

    Isolation Forest is the more suitable primary model for
    the current CMS dataset because confirmed fraud labels
    are unavailable.

    Random Forest provides an additional classification approach
    using synthetic anomaly data.

    **Note:** Random Forest accuracy of 84.81% reflects
    performance on synthetic test labels, not confirmed
    real-world fraud detection.
    """)




# =====================================================
# FOOTER
# =====================================================

# =====================================================
# UPLOAD & ANALYSE PAGE
# =====================================================

elif page == "Upload & Analyse":

    st.markdown("## 📂 Upload & Analyse Claims")

    st.caption(
        "Upload a hospital claims CSV to identify unusual patterns."
    )

    uploaded_file = st.file_uploader(
        "Upload your healthcare claims dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            upload_df = pd.read_csv(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.markdown("### Dataset Preview")

            st.write(
                f"Rows: {len(upload_df):,} | "
                f"Columns: {len(upload_df.columns)}"
            )

            st.dataframe(
                upload_df.head(10),
                use_container_width=True
            )

            if len(upload_df) < 10:
                st.error("Please upload a dataset containing at least 10 rows.")
                st.stop()

            # Identify columns that should not be model features
            feature_df = upload_df.copy()

            excluded_columns = []

            for col in feature_df.columns:

                name = col.lower()

                if (
                    name == "id"
                    or name.endswith("_id")
                    or "claim_id" in name
                    or "patient_id" in name
                    or "record_id" in name
                ):
                    excluded_columns.append(col)
                    continue

                # Exclude columns that behave like unique identifiers
                unique_ratio = (
                    feature_df[col].nunique(dropna=True)
                    / len(feature_df)
                )

                if unique_ratio > 0.95:
                    excluded_columns.append(col)

            feature_df = feature_df.drop(
                columns=excluded_columns,
                errors="ignore"
            )

            # Remove columns containing only missing values
            feature_df = feature_df.dropna(
                axis=1,
                how="all"
            )

            # Separate numeric and categorical columns
            numeric_cols = feature_df.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_cols = feature_df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()

            if not numeric_cols and not categorical_cols:
                st.error(
                    "No usable numeric or categorical columns found."
                )
                st.stop()

            # Remove extremely high-cardinality categorical columns
            usable_categorical = []

            for col in categorical_cols:

                if feature_df[col].nunique(dropna=True) <= min(
                    100,
                    max(20, int(len(feature_df) * 0.5))
                ):
                    usable_categorical.append(col)

            categorical_cols = usable_categorical

            feature_cols = numeric_cols + categorical_cols

            if not feature_cols:
                st.error(
                    "No suitable columns remain for anomaly detection."
                )
                st.stop()

            X = feature_df[feature_cols].copy()

            st.markdown("### Detected Dataset Features")

            st.write("Numeric columns:", numeric_cols)
            st.write("Categorical columns:", categorical_cols)

            if excluded_columns:
                st.info(
                    "Identifier or high-cardinality columns excluded "
                    f"from model training: {excluded_columns}"
                )

            if st.button("🚀 Analyse Claims", use_container_width=True):

                with st.spinner("Training anomaly detection model..."):

                    transformers = []

                    if numeric_cols:

                        numeric_pipeline = Pipeline([
                            (
                                "imputer",
                                SimpleImputer(strategy="median")
                            ),
                            (
                                "scaler",
                                StandardScaler()
                            )
                        ])

                        transformers.append(
                            ("numeric", numeric_pipeline, numeric_cols)
                        )

                    if categorical_cols:

                        categorical_pipeline = Pipeline([
                            (
                                "imputer",
                                SimpleImputer(strategy="most_frequent")
                            ),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore"
                                )
                            )
                        ])

                        transformers.append(
                            (
                                "categorical",
                                categorical_pipeline,
                                categorical_cols
                            )
                        )

                    preprocessor = ColumnTransformer(
                        transformers=transformers
                    )

                    X_processed = preprocessor.fit_transform(X)

                    model = IsolationForest(
                        n_estimators=200,
                        contamination=0.02,
                        random_state=42
                    )

                    predictions = model.fit_predict(X_processed)

                    results = upload_df.copy()

                    results["anomaly_flag"] = (
                        predictions == -1
                    ).astype(int)

                    results["anomaly_score"] = (
                        -model.decision_function(X_processed)
                    )

                    results["Review Status"] = results[
                        "anomaly_flag"
                    ].map({
                        1: "Unusual",
                        0: "Normal"
                    })

                st.success("Analysis completed!")

                total_claims = len(results)

                unusual_claims = int(
                    results["anomaly_flag"].sum()
                )

                normal_claims = (
                    total_claims - unusual_claims
                )

                flagged_rate = (
                    unusual_claims / total_claims * 100
                )

                c1, c2, c3, c4 = st.columns(4)

                with c1:
                    metric_card(
                        "TOTAL CLAIMS",
                        f"{total_claims:,}",
                        "Uploaded records"
                    )

                with c2:
                    metric_card(
                        "NORMAL CLAIMS",
                        f"{normal_claims:,}",
                        "Not flagged"
                    )

                with c3:
                    metric_card(
                        "UNUSUAL CLAIMS",
                        f"{unusual_claims:,}",
                        "Require review"
                    )

                with c4:
                    metric_card(
                        "FLAGGED RATE",
                        f"{flagged_rate:.2f}%",
                        "Model output"
                    )

                st.markdown("### Unusual Claims")

                unusual_df = results[
                    results["anomaly_flag"] == 1
                ].sort_values(
                    "anomaly_score",
                    ascending=False
                )

                st.dataframe(
                    unusual_df,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = unusual_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Flagged Claims",
                    data=csv_data,
                    file_name="flagged_claims.csv",
                    mime="text/csv"
                )

                st.info(
                    "Isolation Forest identifies statistically unusual "
                    "patterns in the uploaded dataset. A flagged claim "
                    "is not proof of fraud. The 2% contamination setting "
                    "is an assumed review threshold, not a measured fraud rate."
                )

        except Exception as e:

            st.error(f"Dataset analysis error: {e}")

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8096AA; padding:12px;">
        CLAIMGUARD AI · Healthcare Claim Anomaly Detection<br>
        CMS 2008 BSA Inpatient Claims PUF
    </div>
    """,
    unsafe_allow_html=True
)
