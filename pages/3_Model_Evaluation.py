import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Model Evaluation",
    page_icon="",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METRICS_PATH = ROOT / "metrics.pkl"
DATASET_PATH = ROOT / "credit-card-customer-churn.csv"


# ============================================================
# PAGE TITLE
# ============================================================

st.title("Model Evaluation")

st.write(
    "Detailed analysis of trained classification models, "
    "performance metrics, model selection, and prediction behavior."
)

st.markdown("---")


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


# ============================================================
# PREPROCESS DATA
# ============================================================

def prepare_data(df):

    target_column = "Exited"

    if target_column not in df.columns:
        raise ValueError(
            "Target column 'Exited' was not found in the dataset."
        )

    columns_to_drop = [
        "Exited",
        "RowNumber",
        "CustomerId",
        "Surname"
    ]

    columns_to_drop = [
        column for column in columns_to_drop
        if column in df.columns
    ]

    X = df.drop(columns=columns_to_drop)
    y = df[target_column]

    categorical_columns = [
        column
        for column in ["Geography", "Gender"]
        if column in X.columns
    ]

    if categorical_columns:
        X = pd.get_dummies(
            X,
            columns=categorical_columns,
            drop_first=True
        )

    return X, y


# ============================================================
# TRAIN MODELS
# ============================================================

@st.cache_resource
def train_models():

    df = load_dataset()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {

        "Logistic Regression": Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            )
        ]),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=6
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42
        )
    }

    results = {}
    trained_models = {}
    predictions = {}
    probabilities = {}

    for model_name, model in models.items():

        model.fit(
            X_train,
            y_train
        )

        y_pred = model.predict(
            X_test
        )

        if hasattr(
            model,
            "predict_proba"
        ):

            y_prob = model.predict_proba(
                X_test
            )[:, 1]

        else:

            y_prob = model.decision_function(
                X_test
            )

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        precision = precision_score(
            y_test,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            zero_division=0
        )

        results[model_name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        }

        trained_models[model_name] = model
        predictions[model_name] = y_pred
        probabilities[model_name] = y_prob

    results_df = pd.DataFrame(
        results
    ).T

    # Select model using highest F1-score
    selected_model_name = (
        results_df["F1-Score"]
        .idxmax()
    )

    selected_model = trained_models[
        selected_model_name
    ]

    selected_prediction = predictions[
        selected_model_name
    ]

    selected_cm = confusion_matrix(
        y_test,
        selected_prediction
    )

    selected_report = classification_report(
        y_test,
        selected_prediction,
        output_dict=True,
        zero_division=0
    )

    return (
        results_df,
        trained_models,
        selected_model_name,
        selected_model,
        X,
        y,
        X_test,
        y_test,
        selected_prediction,
        selected_cm,
        selected_report,
        probabilities
    )


# ============================================================
# RUN TRAINING
# ============================================================

try:

    (
        results_df,
        trained_models,
        selected_model_name,
        selected_model,
        X,
        y,
        X_test,
        y_test,
        selected_prediction,
        selected_cm,
        selected_report,
        probabilities
    ) = train_models()


    # ========================================================
    # 1. MODELS TRAINED
    # ========================================================

    st.subheader("1. Models Trained")

    st.write(
        "The following classification algorithms were trained "
        "and evaluated using the same dataset and test set."
    )

    model_columns = st.columns(4)

    model_names = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ]

    for column, model_name in zip(
        model_columns,
        model_names
    ):

        with column:

            st.markdown(
                f"""
                <div style="
                    border:1px solid #ddd;
                    border-radius:10px;
                    padding:18px;
                    text-align:center;
                    min-height:110px;
                ">
                    <h4>{model_name}</h4>
                    <p>Trained and Evaluated</p>
                </div>
                """,
                unsafe_allow_html=True
            )


    # ========================================================
    # 2. MODEL PERFORMANCE COMPARISON
    # ========================================================

    st.markdown("---")

    st.subheader("2. Model Performance Comparison")

    comparison_display = (
        results_df * 100
    ).round(2)

    st.dataframe(
        comparison_display.style.format(
            "{:.2f}%"
        ),
        width="stretch"
    )


    # ========================================================
    # PERFORMANCE GRAPH
    # ========================================================

    st.markdown("### Performance Comparison")

    fig, ax = plt.subplots(
        figsize=(11, 5.5)
    )

    comparison_display.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Comparison of Trained Classification Models"
    )

    ax.set_xlabel(
        "Classification Model"
    )

    ax.set_ylabel(
        "Performance Score (%)"
    )

    ax.set_ylim(
        0,
        100
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.legend(
        title="Metrics"
    )

    plt.tight_layout()

    st.pyplot(
        fig,
       width="stretch"
    )

    plt.close(fig)


    # ========================================================
    # 3. SELECTED MODEL
    # ========================================================

    st.markdown("---")

    st.subheader("3. Selected Model")

    selected_metrics = results_df.loc[
        selected_model_name
    ]

    st.success(
        f"Selected Model: {selected_model_name}"
    )

    st.write(
        "The model was selected based on the highest "
        "F1-score among the evaluated classification models."
    )

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Accuracy",
        f"{selected_metrics['Accuracy'] * 100:.2f}%"
    )

    metric_columns[1].metric(
        "Precision",
        f"{selected_metrics['Precision'] * 100:.2f}%"
    )

    metric_columns[2].metric(
        "Recall",
        f"{selected_metrics['Recall'] * 100:.2f}%"
    )

    metric_columns[3].metric(
        "F1-Score",
        f"{selected_metrics['F1-Score'] * 100:.2f}%"
    )


    # ========================================================
    # WHY SELECTED?
    # ========================================================

    st.markdown("### Why was this model selected?")

    st.write(
        f"""
        **{selected_model_name}** achieved the highest F1-score
        among the evaluated models. The F1-score provides a balance
        between precision and recall and is useful for evaluating
        customer churn classification.

        Therefore, **{selected_model_name}** was selected as the
        final model for deployment in the Customer Churn Prediction
        System.
        """
    )


    # ========================================================
    # 4. PERFORMANCE SUMMARY
    # ========================================================

    st.markdown("---")

    st.subheader("4. Performance Summary")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            ### Selected Model Metrics

            - **Model:** {selected_model_name}
            - **Accuracy:** {selected_metrics['Accuracy'] * 100:.2f}%
            - **Precision:** {selected_metrics['Precision'] * 100:.2f}%
            - **Recall:** {selected_metrics['Recall'] * 100:.2f}%
            - **F1-Score:** {selected_metrics['F1-Score'] * 100:.2f}%
            """
        )

    with col2:

        st.markdown(
            """
            ### Metric Interpretation

            - **Accuracy:** Overall percentage of correct predictions
            - **Precision:** Correctness of predicted churn cases
            - **Recall:** Ability to identify actual churn cases
            - **F1-Score:** Balance between precision and recall
            """
        )


    # ========================================================
    # 5. CONFUSION MATRIX
    # ========================================================

    st.markdown("---")

    st.subheader("5. Confusion Matrix")

    cm_df = pd.DataFrame(
        selected_cm,
        index=[
            "Actual Stay",
            "Actual Churn"
        ],
        columns=[
            "Predicted Stay",
            "Predicted Churn"
        ]
    )

    cm_col1, cm_col2 = st.columns(
        [1.1, 1]
    )

    with cm_col1:

        fig, ax = plt.subplots(
            figsize=(6.5, 5)
        )

        image = ax.imshow(
            selected_cm,
            interpolation="nearest"
        )

        ax.set_title(
            f"Confusion Matrix - {selected_model_name}"
        )

        ax.set_xlabel(
            "Predicted Label"
        )

        ax.set_ylabel(
            "Actual Label"
        )

        ax.set_xticks(
            [0, 1]
        )

        ax.set_yticks(
            [0, 1]
        )

        ax.set_xticklabels(
            ["Stay", "Churn"]
        )

        ax.set_yticklabels(
            ["Stay", "Churn"]
        )

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(selected_cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13
                )

        fig.colorbar(
            image,
            ax=ax
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)

    with cm_col2:

        st.markdown("### Confusion Matrix Values")

        st.dataframe(
            cm_df,
            width="stretch"
        )

        st.write(
            """
            **Actual Stay / Predicted Stay:** Correctly identified
            customers who stayed.

            **Actual Churn / Predicted Churn:** Correctly identified
            customers who churned.

            **Actual Stay / Predicted Churn:** False positive.

            **Actual Churn / Predicted Stay:** False negative.
            """
        )


    # ========================================================
    # 6. FEATURE IMPORTANCE
    # ========================================================

    st.markdown("---")

    st.subheader("6. Feature Importance")

    if hasattr(
        selected_model,
        "feature_importances_"
    ):

        feature_importances = pd.Series(
            selected_model.feature_importances_,
            index=X.columns
        )

        top_features = (
            feature_importances
            .sort_values(
                ascending=False
            )
            .head(10)
        )

        fig, ax = plt.subplots(
            figsize=(10, 5.5)
        )

        top_features.sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_title(
            f"Top 10 Feature Importances - {selected_model_name}"
        )

        ax.set_xlabel(
            "Importance"
        )

        ax.set_ylabel(
            "Feature"
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)

        importance_table = pd.DataFrame(
            {
                "Feature": top_features.index,
                "Importance": top_features.values
            }
        )

        importance_table["Importance"] = (
            importance_table["Importance"]
            .round(4)
        )

        st.dataframe(
            importance_table,
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "Feature importance is not available for this model."
        )


    # ========================================================
    # 7. CLASSIFICATION REPORT
    # ========================================================

    st.markdown("---")

    st.subheader("7. Classification Report")

    report_df = (
        pd.DataFrame(
            selected_report
        )
        .transpose()
    )

    if "support" in report_df.columns:

        report_df["support"] = (
            report_df["support"]
            .fillna(0)
            .astype(int)
        )

    for column in [
        "precision",
        "recall",
        "f1-score"
    ]:

        if column in report_df.columns:

            report_df[column] = (
                report_df[column]
                .round(3)
            )

    st.dataframe(
        report_df,
        width="stretch"
    )


    # ========================================================
    # 8. ROC CURVE & AUC
    # ========================================================

    st.markdown("---")

    st.subheader("8. ROC Curve & AUC")

    st.write(
        "The Receiver Operating Characteristic (ROC) curve "
        "illustrates the ability of each classification model "
        "to distinguish between customers who stay and customers "
        "who churn at different classification thresholds."
    )

    roc_col1, roc_col2 = st.columns(
        [1.7, 1]
    )

    auc_values = {}

    with roc_col1:

        fig, ax = plt.subplots(
            figsize=(8, 5.5)
        )

        for model_name in model_names:

            y_prob = probabilities[
                model_name
            ]

            fpr, tpr, _ = roc_curve(
                y_test,
                y_prob
            )

            auc_value = roc_auc_score(
                y_test,
                y_prob
            )

            auc_values[
                model_name
            ] = auc_value

            ax.plot(
                fpr,
                tpr,
                linewidth=2,
                label=(
                    f"{model_name} "
                    f"(AUC = {auc_value:.3f})"
                )
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1.5,
            label="Random Classifier"
        )

        ax.set_title(
            "ROC Curves of Trained Classification Models"
        )

        ax.set_xlabel(
            "False Positive Rate"
        )

        ax.set_ylabel(
            "True Positive Rate"
        )

        ax.set_xlim(
            0,
            1
        )

        ax.set_ylim(
            0,
            1.05
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend(
            loc="lower right"
        )

        plt.tight_layout()

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)

    with roc_col2:

        auc_df = pd.DataFrame(
            {
                "Model": list(
                    auc_values.keys()
                ),
                "ROC-AUC": list(
                    auc_values.values()
                )
            }
        )

        auc_df["ROC-AUC"] = (
            auc_df["ROC-AUC"]
            .round(4)
        )

        st.markdown(
            "### ROC-AUC Scores"
        )

        st.dataframe(
            auc_df,
            width="stretch",
            hide_index=True
        )

        selected_auc = auc_values[
            selected_model_name
        ]

        st.metric(
            "Selected Model AUC",
            f"{selected_auc:.4f}"
        )

        st.write(
            "AUC closer to 1.0 indicates better ability "
            "to distinguish between churn and stay cases."
        )


    # ========================================================
    # 9. MODEL CONFIGURATION
    # ========================================================

    st.markdown("---")

    st.subheader(
        "9. Model Configuration & Training Details"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            ### Selected Algorithm

            - **Model:** {selected_model_name}
            - **Framework:** scikit-learn
            - **Task:** Binary Classification
            """
        )

    with col2:

        st.markdown(
            """
            ### Data Split

            - **Training Set:** 80%
            - **Test Set:** 20%
            - **Random State:** 42
            """
        )

    with col3:

        st.markdown(
            """
            ### Feature Engineering

            - **Scaling:** StandardScaler
            - **Encoding:** One-hot encoding
            - **Target:** Exited
            """
        )


    # ========================================================
    # 10. KEY INSIGHTS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "10. Key Insights & Recommendations"
    )

    st.markdown(
        f"""
        - **{selected_model_name}** was selected based on the highest
          F1-score among the evaluated models.
        - The confusion matrix provides information about correct
          and incorrect churn predictions.
        - Feature importance identifies the customer attributes
          contributing most to the selected model's predictions.
        - ROC-AUC evaluates how effectively the models distinguish
          churn cases from stay cases across different thresholds.
        - Customers predicted as high churn risk can be prioritized
          for retention strategies.
        - The same feature encoding and preprocessing steps should
          be maintained during prediction.
        - The model should be periodically evaluated and retrained
          when new customer data becomes available.
        """)


except Exception as e:

    st.error(
        "Error loading model evaluation page."
    )

    st.exception(e)