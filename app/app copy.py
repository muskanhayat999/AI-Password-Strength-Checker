
import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

# Page configuration
st.set_page_config(
    page_title="AI Password Strength Checker",
    page_icon="🔐",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception:
    st.error("Unable to load the trained model. Check best_model.joblib.")
    st.stop()

# Feature extraction
def extract_features(password):

    length = len(password)

    uppercase_count = sum(c.isupper() for c in password)
    lowercase_count = sum(c.islower() for c in password)
    digit_count = sum(c.isdigit() for c in password)
    special_char_count = sum(not c.isalnum() for c in password)

    if length > 0:
        repetition_ratio = (
            length - len(set(password))
        ) / length
    else:
        repetition_ratio = 0

    common_patterns = [
        "password",
        "123456",
        "qwerty",
        "abcdef",
        "admin"
    ]

    common_pattern_flag = int(
        any(pattern in password.lower() for pattern in common_patterns)
    )

    return pd.DataFrame([{
        "length": length,
        "uppercase_count": uppercase_count,
        "lowercase_count": lowercase_count,
        "digit_count": digit_count,
        "special_char_count": special_char_count,
        "repetition_ratio": repetition_ratio,
        "common_pattern_flag": common_pattern_flag
    }])

# Application interface
st.title("🔐 AI-Based Password Strength Checker")

st.write(
    "An educational machine-learning application "
    "that estimates password strength."
)

st.info(
    "Privacy: Password input is processed locally for this prediction. "
    "It is not saved or transmitted by this application."
)

st.warning(
    "This is a demonstration model trained on synthetic, "
    "rule-labelled feature data. Its prediction is not a "
    "guarantee of real-world password security."
)

# Password input
with st.form("password_form", clear_on_submit=True):

    password = st.text_input(
        "Enter a test password",
        type="password",
        help="Use a dummy example, not a password you currently use."
    )

    submitted = st.form_submit_button("Check Strength")

if submitted:

    if not password:
        st.warning("Please enter a test password.")

    else:
        features = extract_features(password)

        prediction = model.predict(features)[0]

        st.subheader("Prediction Result")

        if prediction == "Weak":
            st.error("Estimated Strength: Weak")

        elif prediction == "Medium":
            st.warning("Estimated Strength: Medium")

        else:
            st.success("Estimated Strength: Strong")

        st.caption(
            "This result reflects the model's learned classification "
            "rules, not a security certification."
        )
