import pandas as pd
from sklearn.model_selection import train_test_split

from train_model import (
    evaluate_model,
    prepare_features,
    save_artifacts,
    train_model,
)


def make_sample_df():
    return pd.DataFrame(
        [
            {
                "RowNumber": 1,
                "CustomerId": 156,
                "Surname": "Smith",
                "CreditScore": 600,
                "Geography": "France",
                "Gender": "Male",
                "Age": 40,
                "Tenure": 3,
                "Balance": 60000.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 50000.0,
                "Exited": 0,
            },
            {
                "RowNumber": 2,
                "CustomerId": 157,
                "Surname": "Jones",
                "CreditScore": 700,
                "Geography": "Spain",
                "Gender": "Female",
                "Age": 30,
                "Tenure": 5,
                "Balance": 70000.0,
                "NumOfProducts": 2,
                "HasCrCard": 0,
                "IsActiveMember": 0,
                "EstimatedSalary": 60000.0,
                "Exited": 1,
            },
            {
                "RowNumber": 3,
                "CustomerId": 158,
                "Surname": "Brown",
                "CreditScore": 800,
                "Geography": "Germany",
                "Gender": "Female",
                "Age": 50,
                "Tenure": 2,
                "Balance": 80000.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 70000.0,
                "Exited": 0,
            },
            {
                "RowNumber": 4,
                "CustomerId": 159,
                "Surname": "Lee",
                "CreditScore": 900,
                "Geography": "France",
                "Gender": "Male",
                "Age": 60,
                "Tenure": 8,
                "Balance": 90000.0,
                "NumOfProducts": 3,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 80000.0,
                "Exited": 1,
            },
        ]
    )


def test_prepare_features_creates_expected_columns():
    df = make_sample_df()
    X, y = prepare_features(df)

    assert "Geography_Spain" in X.columns
    assert "Geography_Germany" in X.columns
    assert "Gender_Male" in X.columns
    assert y.tolist() == [0, 1, 0, 1]


def test_train_and_evaluate_pipeline():
    df = make_sample_df()
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42, stratify=y
    )

    model, scaler = train_model(X_train, y_train)
    metrics = evaluate_model(model, scaler, X_test, y_test)

    assert set(metrics.keys()) >= {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
        "classification_report",
        "feature_importances",
        "classes",
    }
    assert len(metrics["confusion_matrix"]) == 2
    assert isinstance(metrics["feature_importances"], dict)


def test_save_artifacts_writes_files(tmp_path):
    dummy_model = {"dummy": True}
    dummy_scaler = {"value": 1}
    dummy_columns = ["CreditScore", "Age"]
    dummy_metrics = {"accuracy": 1.0}

    save_artifacts(dummy_model, dummy_scaler, dummy_columns, dummy_metrics, output_dir=tmp_path)

    assert (tmp_path / "model.pkl").exists()
    assert (tmp_path / "scaler.pkl").exists()
    assert (tmp_path / "columns.pkl").exists()
    assert (tmp_path / "metrics.pkl").exists()
