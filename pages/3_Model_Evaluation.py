import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "metrics.pkl"

st.title(" MODEL EVOLUTION")

try:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing metrics file: {METRICS_PATH}")

    with open(METRICS_PATH, "rb") as metrics_file:
        metrics = pickle.load(metrics_file)

    st.write("Detailed analysis of model performance, metrics, and behavior")
    st.markdown("---")

    st.subheader(" Performance Summary")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            ### Overall Metrics
            - **Accuracy:** {metrics['accuracy']*100:.2f}%
            - **Precision:** {metrics['precision']*100:.2f}%
            - **Recall:** {metrics['recall']*100:.2f}%
            - **F1-Score:** {metrics['f1']*100:.2f}%
            """
        )

    with col2:
        st.markdown(
            """
            ### Interpretation
            - **Accuracy:** Correct predictions across all cases
            - **Precision:** Accuracy of positive predictions
            - **Recall:** Coverage of actual positive cases
            - **F1-Score:** Balance between precision and recall
            """
        )

    st.markdown("---")
    st.subheader(" Confusion Matrix")

    conf_matrix = pd.DataFrame(
        metrics.get("confusion_matrix", [[0, 0], [0, 0]]),
        index=["Actual Stay", "Actual Churn"],
        columns=["Predicted Stay", "Predicted Churn"],
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(conf_matrix, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(len(conf_matrix.columns)))
    ax.set_yticks(range(len(conf_matrix.index)))
    ax.set_xticklabels(conf_matrix.columns)
    ax.set_yticklabels(conf_matrix.index)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("Confusion Matrix")

    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(j, i, conf_matrix.iat[i, j], ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader(" Feature Importance")

    feature_importances = metrics.get("feature_importances", {})
    if feature_importances:
        top_features = list(feature_importances.items())[:10]
        feature_names, importance_values = zip(*top_features)

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.barh(feature_names[::-1], importance_values[::-1], color="#4ECDC4")
        ax2.set_xlabel("Importance")
        ax2.set_title("Top 10 Feature Importances")
        ax2.grid(axis="x", alpha=0.3)
        st.pyplot(fig2)

        importance_table = pd.DataFrame(
            top_features,
            columns=["Feature", "Importance"],
        )
        st.table(importance_table)
    else:
        st.warning("Feature importance data is not available.")

    st.markdown("---")
    st.subheader(" Classification Report")

    report = metrics.get("classification_report", {})
    if report:
        report_df = pd.DataFrame(report).transpose()
        if "support" in report_df.columns:
            report_df["support"] = report_df["support"].astype(int)
        report_df = report_df.round({
            "precision": 2,
            "recall": 2,
            "f1-score": 2,
        })
        st.dataframe(report_df)
    else:
        st.warning("Classification report is not available.")

    st.markdown("---")
    st.subheader(" Model Configuration & Training Details")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            ### Algorithm
            - **Type:** Gradient Boosting
            - **Framework:** scikit-learn
            - **Loss Function:** Log Loss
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
            - **Encoding:** One-hot
            """
        )

    st.markdown("---")
    st.subheader(" Key Insights & Recommendations")
    st.markdown(
        """
        - Monitor the model on new customers and retrain as needed.
        - Use the confusion matrix to understand false positives and false negatives.
        - Prioritize retention programs for customers predicted as high churn risk.
        - Keep feature encoding and scaling consistent during inference.
        """
    )

except Exception as e:
    st.error(f"Error loading model evaluation page: {str(e)}")
    st.write(f"Project root: {ROOT}")
    import traceback

    st.write(traceback.format_exc())
