"""Customer Churn Prediction Model Training Pipeline.

Training pipeline for Gradient Boosting classifier with comprehensive
evaluation metrics, artifact management, and logging.
"""

import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Setup logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "credit-card-customer-churn.csv"
MODEL_PATH = ROOT / "model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
COLUMNS_PATH = ROOT / "columns.pkl"
METRICS_PATH = ROOT / "metrics.pkl"


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load customer churn dataset from CSV file.
    
    Args:
        csv_path (Path): Path to CSV file containing training data.
    
    Returns:
        pd.DataFrame: Loaded dataset with all columns.
    
    Raises:
        FileNotFoundError: If CSV file doesn't exist at specified path.
    """
    if not csv_path.exists():
        logger.error(f"Data file not found: {csv_path}")
        raise FileNotFoundError(f"Missing training data: {csv_path}")
    logger.info(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    """Prepare features and target for model training.
    
    Performs feature engineering:
    - Removes ID columns (RowNumber, CustomerId, Surname)
    - Extracts target variable (Exited)
    - One-hot encodes categorical variables (Geography, Gender)
    
    Args:
        df (pd.DataFrame): Raw dataset.
    
    Returns:
        tuple: (X, y) feature matrix and target series.
    """
    logger.info("Preparing features for training")
    y = df["Exited"].copy()
    X = df.drop(columns=["Exited", "RowNumber", "CustomerId", "Surname"])
    X = pd.get_dummies(X, columns=["Geography", "Gender"], drop_first=True)
    logger.info(f"Features prepared: {X.shape[1]} features, {len(y)} samples")
    return X, y


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> tuple:
    """Train Gradient Boosting classifier on scaled features.
    
    Uses random_state=42 for reproducible results.
    
    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Training target vector.
    
    Returns:
        tuple: (model, scaler) trained classifier and feature scaler.
    """
    logger.info("Training Gradient Boosting model")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)
    logger.info("Model training completed")
    return model, scaler


def evaluate_model(model, scaler, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate model performance on test set with comprehensive metrics.
    
    Computes:
    - Classification metrics: accuracy, precision, recall, F1-score
    - Confusion matrix for error analysis
    - Classification report with per-class metrics
    - Feature importances for interpretability
    
    Args:
        model: Trained classifier.
        scaler: Fitted StandardScaler.
        X_test (pd.DataFrame): Test feature matrix.
        y_test (pd.Series): Test target vector.
    
    Returns:
        dict: Comprehensive evaluation metrics.
    """
    logger.info("Evaluating model on test set")
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    logger.info(f"Predictions generated for {len(y_pred)} test samples")

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
        "feature_importances": {
            name: importance
            for name, importance in sorted(
                zip(X_test.columns, model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        },
        "classes": model.classes_.tolist(),
    }


def save_artifacts(model, scaler, columns, metrics, output_dir: Path = None):
    destination = output_dir or ROOT
    destination.mkdir(parents=True, exist_ok=True)
    with open(destination / MODEL_PATH.name, "wb") as model_file:
        pickle.dump(model, model_file)
    with open(destination / SCALER_PATH.name, "wb") as scaler_file:
        pickle.dump(scaler, scaler_file)
    with open(destination / COLUMNS_PATH.name, "wb") as columns_file:
        pickle.dump(columns, columns_file)
    with open(destination / METRICS_PATH.name, "wb") as metrics_file:
        pickle.dump(metrics, metrics_file)


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Starting model training pipeline")
    logger.info("=" * 60)
    
    df = load_data(DATA_PATH)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train/Test split: {len(X_train)}/{len(X_test)}")

    model, scaler = train_model(X_train, y_train)
    metrics = evaluate_model(model, scaler, X_test, y_test)

    print("\n📊 Model Performance Summary")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")

    save_artifacts(model, scaler, X.columns, metrics)

    print("\n✅ Saved model artifacts and evaluation metrics:")
    print(f"- {MODEL_PATH.name}")
    print(f"- {SCALER_PATH.name}")
    print(f"- {COLUMNS_PATH.name}")
    print(f"- {METRICS_PATH.name}")
    logger.info("=" * 60)
    logger.info("Model training pipeline completed successfully")
    logger.info("=" * 60)
