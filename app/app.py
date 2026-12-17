
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# PROJECT CONFIGURATION
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

FEATURES = [
    "length",
    "uppercase_count",
    "lowercase_count",
    "digit_count",
    "special_char_count",
    "repetition_ratio",
    "common_pattern_flag"
]

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Password Strength Checker",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# CUSTOM DESIGN
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: #101827;
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    background: #101827;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #a78bfa;
    text-align: center;
    margin-bottom: 8px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 16px;
    margin-bottom: 30px;
}

h1, h2, h3, p, label, .stMarkdown {
    color: #f1f5f9;
}

.info-card {
    background: #1e293b;
    border: 1px solid #475569;
    padding: 22px;
    border-radius: 14px;
    margin-bottom: 18px;
    color: #f1f5f9;
}

.small-heading {
    color: #c4b5fd;
    font-weight: 700;
    font-size: 19px;
}

div[data-testid="stForm"] {
    background: #1e293b;
    border: 1px solid #475569;
    padding: 24px;
    border-radius: 14px;
}

div[data-testid="stMetric"] {
    background: #1e293b;
    border: 1px solid #475569;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetric"] label {
    color: #cbd5e1 !important;
}

div[data-testid="stMetricValue"] {
    color: #a78bfa !important;
}

div[data-testid="stDataFrame"] {
    background: #1e293b;
    border-radius: 12px;
}

input {
    background-color: #334155 !important;
    color: white !important;
}

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #7c3aed;
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 700;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #6d28d9;
    border: 1px solid #c4b5fd;
}

.result-card {
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin: 15px 0;
    font-size: 22px;
    font-weight: 800;
}

.weak {
    background: #451a1a;
    border: 1px solid #ef4444;
    color: #fecaca;
}

.medium {
    background: #422006;
    border: 1px solid #f59e0b;
    color: #fde68a;
}

.strong {
    background: #064e3b;
    border: 1px solid #22c55e;
    color: #bbf7d0;
}

[data-testid="stSidebar"] {
    background: #172033;
}

[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

.stAlert p {
    color: inherit !important;
}

hr {
    border-color: #475569;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    if not MODEL_PATH.exists():
        st.error("Model file not found: best_model.joblib")
        st.stop()

    model = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

# --------------------------------
# FEATURE EXTRACTION
# --------------------------------

def extract_features(password):

    length = len(password)

    uppercase_count = sum(c.isupper() for c in password)
    lowercase_count = sum(c.islower() for c in password)
    digit_count = sum(c.isdigit() for c in password)
    special_char_count = sum(not c.isalnum() for c in password)

    repetition_ratio = (
        (length - len(set(password))) / length
        if length > 0 else 0
    )

    common_patterns = [
        "password",
        "123456",
        "qwerty",
        "abcdef",
        "admin"
    ]

    common_pattern_flag = int(
        any(pattern in password.lower()
            for pattern in common_patterns)
    )

    return {
        "length": length,
        "uppercase_count": uppercase_count,
        "lowercase_count": lowercase_count,
        "digit_count": digit_count,
        "special_char_count": special_char_count,
        "repetition_ratio": repetition_ratio,
        "common_pattern_flag": common_pattern_flag
    }

# --------------------------------
# HEADER
# --------------------------------

st.markdown(
    '<div class="main-title">🔐 AI Password Strength Checker</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Smart Password Analysis Using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:
    st.title("🔐 Project Menu")
    st.markdown("---")

    st.markdown("### About Project")
    st.write(
        "This project demonstrates how machine learning "
        "can classify password-related features."
    )

    st.markdown("### Technologies")
    st.write("- Python")
    st.write("- Scikit-learn")
    st.write("- Pandas")
    st.write("- Streamlit")

    st.markdown("---")
    st.caption("Academic machine-learning demonstration")

# --------------------------------
# PRIVACY NOTICE
# --------------------------------

st.markdown("""
<div class="info-card">
    <div class="small-heading">🛡️ Privacy Notice</div>
    <p>Use dummy test entries only. This local application
    does not save or transmit the entered text.
    Do not enter a personal or currently used password.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Research limitation: This model uses synthetic, "
    "rule-labelled feature data. Its output is an educational "
    "estimate, not a validated security assessment."
)

# --------------------------------
# PASSWORD INPUT
# --------------------------------

st.markdown("## 🔍 Test Password")

with st.form("password_checker", clear_on_submit=True):

    password = st.text_input(
        "Enter a dummy test password",
        type="password",
        placeholder="Enter a test example...",
        help="Do not enter a password you actually use."
    )

    submitted = st.form_submit_button(
        "🔍 Analyze Password",
        use_container_width=True
    )

if submitted:

    if not password:
        st.warning("Please enter a test example.")

    else:
        features = extract_features(password)

        input_data = pd.DataFrame(
            [features],
            columns=FEATURES
        )

        prediction = str(model.predict(input_data)[0])

        st.session_state["result"] = {
            "prediction": prediction,
            "features": features
        }

# --------------------------------
# DISPLAY RESULT
# --------------------------------

if "result" in st.session_state:

    result = st.session_state["result"]

    prediction = result["prediction"]
    features = result["features"]

    st.markdown("---")
    st.markdown("## 📊 Analysis Result")

    if prediction == "Weak":
        st.markdown(
            '<div class="result-card weak">'
            '🔴 WEAK PASSWORD CLASSIFICATION'
            '</div>',
            unsafe_allow_html=True
        )

    elif prediction == "Medium":
        st.markdown(
            '<div class="result-card medium">'
            '🟠 MEDIUM PASSWORD CLASSIFICATION'
            '</div>',
            unsafe_allow_html=True
        )

    elif prediction == "Strong":
        st.markdown(
            '<div class="result-card strong">'
            '🟢 STRONG PASSWORD CLASSIFICATION'
            '</div>',
            unsafe_allow_html=True
        )

    else:
        st.info(f"Model prediction: {prediction}")

    # --------------------------------
    # FEATURE ANALYSIS
    # --------------------------------

    st.markdown("### 📈 Feature Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Length", features["length"])
    col2.metric("Uppercase", features["uppercase_count"])
    col3.metric("Lowercase", features["lowercase_count"])

    col4, col5, col6 = st.columns(3)

    col4.metric("Digits", features["digit_count"])
    col5.metric(
        "Special Characters",
        features["special_char_count"]
    )
    col6.metric(
        "Repetition Ratio",
        f'{features["repetition_ratio"]:.2f}'
    )

    st.markdown("### 📋 Extracted Feature Details")

    feature_df = pd.DataFrame(
        list(features.items()),
        columns=["Feature", "Value"]
    )

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Extracted features are displayed for this prediction. "
        "The original input is not retained in session state."
    )

    if st.button("🗑️ Clear Result"):
        st.session_state.pop("result", None)
        st.rerun()

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")

st.markdown(
    "<div style='text-align:center;color:#94a3b8;'>"
    "AI Password Strength Checker | Academic Project"
    "</div>",
    unsafe_allow_html=True
)
