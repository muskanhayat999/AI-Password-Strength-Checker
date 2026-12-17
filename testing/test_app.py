import ast
import joblib
import pandas as pd
from pathlib import Path

# Load only the extract_features function
# without running the Streamlit application.
BASE_DIR = Path(__file__).resolve().parents[1]
APP_FILE = BASE_DIR / "app" / "app.py"

source = APP_FILE.read_text(encoding="utf-8")
tree = ast.parse(source)

function_node = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "extract_features"
)

module = ast.Module(
    body=[function_node],
    type_ignores=[]
)

namespace = {}
exec(compile(module, str(APP_FILE), "exec"), namespace)

extract_features = namespace["extract_features"]


def test_empty_password():
    result = extract_features("")

    assert result["length"] == 0
    assert result["repetition_ratio"] == 0
    assert result["common_pattern_flag"] == 0


def test_feature_counts():
    result = extract_features("Aa1!Bb2@")

    assert result["length"] == 8
    assert result["uppercase_count"] == 2
    assert result["lowercase_count"] == 2
    assert result["digit_count"] == 2
    assert result["special_char_count"] == 2


def test_repetition_ratio():
    result = extract_features("Aaa111!!")

    assert result["repetition_ratio"] == 0.5


def test_common_pattern_detection():
    result = extract_features("Password123!")

    assert result["common_pattern_flag"] == 1


def test_non_common_pattern():
    result = extract_features("Xy7!mQ9#")

    assert result["common_pattern_flag"] == 0
    import joblib
import pandas as pd

# Model configuration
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


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_loads_successfully():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    features = extract_features("Mango!River7Cloud")
    input_data = pd.DataFrame([features], columns=FEATURES)

    prediction = model.predict(input_data)

    assert len(prediction) == 1


def test_prediction_is_valid():
    model = joblib.load(MODEL_PATH)

    features = extract_features("Mango!River7Cloud")
    input_data = pd.DataFrame([features], columns=FEATURES)

    prediction = model.predict(input_data)[0]

    assert prediction in model.classes_


def test_feature_order():
    features = extract_features("Mango!River7Cloud")
    input_data = pd.DataFrame([features], columns=FEATURES)

    assert list(input_data.columns) == FEATURES