"""Shared data loading, feature engineering and preprocessing.

Used by both the training script and the Streamlit app, so the features
seen at prediction time are always built exactly as they were in training.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "European_Bank.csv"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

TARGET = "Exited"
DROP_COLS = ["Year", "CustomerId", "Surname"]  # identifiers, no predictive value

BASE_NUMERIC = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
ENGINEERED = [
    "BalanceSalaryRatio",   # wealth held at the bank vs income
    "ProductDensity",       # products per year of relationship
    "EngagementProduct",    # active member x number of products
    "AgeTenureInteraction", # age x tenure
    "TenureAgeRatio",       # share of life spent as a customer
    "ZeroBalance",          # 1 if account balance is 0
]
NUMERIC = BASE_NUMERIC + ENGINEERED
CATEGORICAL = ["Geography", "Gender"]
FEATURES = NUMERIC + CATEGORICAL          # columns after feature engineering
RAW_FEATURES = BASE_NUMERIC + CATEGORICAL  # columns a user / the app provides


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset="CustomerId")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features. Works on a full dataset or a single row."""
    out = df.copy()
    out["BalanceSalaryRatio"] = out["Balance"] / (out["EstimatedSalary"] + 1)
    out["ProductDensity"] = out["NumOfProducts"] / (out["Tenure"] + 1)
    out["EngagementProduct"] = out["IsActiveMember"] * out["NumOfProducts"]
    out["AgeTenureInteraction"] = out["Age"] * out["Tenure"]
    out["TenureAgeRatio"] = out["Tenure"] / out["Age"]
    out["ZeroBalance"] = (out["Balance"] == 0).astype(int)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values: median for numbers, mode for categories."""
    out = df.copy()
    for c in BASE_NUMERIC:
        if c in out and out[c].isna().any():
            out[c] = out[c].fillna(out[c].median())
    for c in CATEGORICAL:
        if c in out and out[c].isna().any():
            out[c] = out[c].fillna(out[c].mode()[0])
    return out


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(model) -> Pipeline:
    """Raw customer columns -> engineered features -> encode/scale -> model.

    Feature engineering lives inside the pipeline, so a what-if change to Age
    also updates Age x tenure, etc. (important for the simulator and PDPs).
    """
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", make_preprocessor()),
        ("model", model),
    ])


def prepare_xy(df: pd.DataFrame):
    df = clean(df.drop(columns=[c for c in DROP_COLS if c in df]))
    X = df[RAW_FEATURES].copy()
    num = BASE_NUMERIC
    X[num] = X[num].astype(float)
    return X, df[TARGET].astype(int)


def pretty_name(col: str) -> str:
    """Readable labels for charts."""
    names = {
        "Geography_Germany": "Geography: Germany", "Geography_France": "Geography: France",
        "Geography_Spain": "Geography: Spain", "Gender_Male": "Gender: Male",
        "NumOfProducts": "Number of products", "IsActiveMember": "Active member",
        "HasCrCard": "Has credit card", "EstimatedSalary": "Estimated salary",
        "CreditScore": "Credit score", "BalanceSalaryRatio": "Balance / salary",
        "ProductDensity": "Products per tenure year", "EngagementProduct": "Active x products",
        "AgeTenureInteraction": "Age x tenure", "TenureAgeRatio": "Tenure / age",
        "ZeroBalance": "Zero balance",
    }
    return names.get(col, col)


def to_float(x) -> float:
    return float(np.asarray(x).ravel()[0])
