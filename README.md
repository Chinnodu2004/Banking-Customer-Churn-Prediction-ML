# Customer Churn Prediction System

A machine learning project to predict customer churn using Gradient Boosting classification.

## Project Overview

This project predicts whether a customer will leave (churn) a credit card service based on their profile and behavioral data. It includes:
- **Model Training**: Trains a GradientBoostingClassifier on historical churn data
- **Flask API**: Web application for single predictions via HTML form
- **Streamlit Dashboard**: Interactive dashboard for predictions and model metrics
- **Data Preprocessing**: Jupyter notebooks for data exploration and analysis

## Installation

1. **Clone/download the project**
   ```bash
   cd customer-churn-project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the Model
Run this first to train the model and generate pickle files:
```bash
python train_model.py
```

This creates:
- `model.pkl` - trained GradientBoosting model
- `scaler.pkl` - StandardScaler for feature normalization
- `columns.pkl` - feature columns in correct order
- `metrics.pkl` - evaluation metrics, confusion matrix, feature importance, and classification report

### 2. Flask Web App
Start the Flask server for single predictions:
```bash
python app.py
```
Then open http://localhost:5000 in your browser and enter customer details to get predictions.

### 3. Streamlit Dashboard
Launch the interactive dashboard:
```bash
python -m streamlit run streamlit_app.py  
```
The dashboard displays model performance metrics and provides separate pages for prediction and evaluation.

### 4. Run Unit Tests
Install dependencies and run tests with:
```bash
pytest
```

## Project Structure

```
├── train_model.py              # Model training script
├── app.py                      # Flask web application
├── streamlit_app.py            # Streamlit dashboard
├── model_utils.py              # Prediction utility functions
├── tests/                      # Pytest test modules
│   └── test_train_model.py
├── datapreprocessing.ipynb      # Data exploration & preprocessing
├── GradientBoostingPrediction.ipynb  # Model analysis & evaluation
├── credit-card-customer-churn.csv    # Training dataset
├── templates/
│   └── index.html              # Flask form template
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Dataset

**File**: `credit-card-customer-churn.csv`

**Features**:
- CreditScore, Age, Tenure, Balance
- Geography, Gender
- NumOfProducts, HasCrCard, IsActiveMember
- EstimatedSalary

**Target**: Exited (0 = No churn, 1 = Churn)

## Model Performance

The model evaluation metrics are saved to `metrics.pkl` and include:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report
- Feature importance ranking

The Streamlit model evaluation page includes a confusion matrix, detailed metric explanations, and feature importance analysis.

## Requirements

- Python 3.7+
- pandas, scikit-learn, flask, streamlit, matplotlib

See `requirements.txt` for exact versions.

## Notes

- Ensure `credit-card-customer-churn.csv` is in the project root
- Run `train_model.py` before using Flask or Streamlit apps
- The model files (model.pkl, scaler.pkl, columns.pkl) are generated during training
