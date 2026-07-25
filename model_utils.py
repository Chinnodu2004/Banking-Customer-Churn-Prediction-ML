"""Prediction utilities for model inference.

Provides functions to load trained models and make predictions
for Flask and Streamlit applications.
"""

import logging
import pickle
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
COLUMNS_PATH = ROOT / "columns.pkl"


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing artifact: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Missing artifact: {SCALER_PATH}")
    if not COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Missing artifact: {COLUMNS_PATH}")

    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)
    with open(SCALER_PATH, "rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    with open(COLUMNS_PATH, "rb") as columns_file:
        columns = pickle.load(columns_file)

    return model, scaler, columns


model, scaler, columns = load_artifacts()


def predict(data: dict) -> tuple:
    """Predict customer churn probability.
    
    Args:
        data (dict): Customer features dictionary.
    
    Returns:
        tuple: (prediction, probability) where probability is churn risk.
    """
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)

    for col in columns:
        if col not in df:
            df[col] = 0

    df = df[columns]
    scaled = scaler.transform(df)

    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]

    return pred, prob
