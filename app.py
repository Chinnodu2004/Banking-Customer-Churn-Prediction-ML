from pathlib import Path

from flask import Flask, request, render_template
import pandas as pd
import pickle

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
COLUMNS_PATH = ROOT / "columns.pkl"

app = Flask(__name__)

if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not COLUMNS_PATH.exists():
    raise FileNotFoundError(
        "Model artifacts are missing. Run `python train_model.py` before starting the Flask app."
    )

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)
with open(SCALER_PATH, "rb") as scaler_file:
    scaler = pickle.load(scaler_file)
with open(COLUMNS_PATH, "rb") as columns_file:
    columns = pickle.load(columns_file)


def preprocess_input(data):
    df = pd.DataFrame([data])
    numeric_cols = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[numeric_cols].isnull().any().any():
        raise ValueError("Please provide valid numeric values for all numeric inputs.")

    df = pd.get_dummies(df)
    for col in columns:
        if col not in df:
            df[col] = 0

    df = df[columns]
    return df


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = preprocess_input(request.form)
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        if prediction == 1:
            result = f"⚠️ High Risk: Customer may EXIT ({probability*100:.2f}%)"
        else:
            result = f"✅ Low Risk: Customer will STAY ({(1-probability)*100:.2f}%)"

        return render_template("index.html", prediction_text=result)
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
