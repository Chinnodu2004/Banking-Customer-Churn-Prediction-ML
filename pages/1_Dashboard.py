import streamlit as st
import pickle
import matplotlib.pyplot as plt
import os
import pandas as pd

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon=None,
    layout="wide"
)

# ============================================================
# PROJECT ROOT
# ============================================================

project_root = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

metrics_path = os.path.join(
    project_root,
    "metrics.pkl"
)

dataset_path = os.path.join(
    project_root,
    "credit-card-customer-churn.csv"
)


# ============================================================
# LOAD METRICS
# ============================================================

try:

    with open(metrics_path, "rb") as file:
        metrics = pickle.load(file)

except Exception as e:

    st.error("Unable to load model metrics.")
    st.exception(e)
    st.stop()


# ============================================================
# LOAD DATASET
# ============================================================

try:

    if os.path.exists(dataset_path):

        df = pd.read_csv(
            dataset_path
        )

    else:

        df = None

except Exception:

    df = None


# ============================================================
# HEADER
# ============================================================

st.title("Customer Churn Prediction Dashboard")

st.write(
    "Overview of the customer churn prediction system, "
    "dataset statistics, and deployed model performance."
)

st.markdown("---")


# ============================================================
# SELECTED MODEL
# ============================================================

st.subheader("Selected Model")

model_col1, model_col2 = st.columns(
    [2, 1]
)

with model_col1:

    st.success(
        "Gradient Boosting Classifier"
    )

    st.write(
        "The Gradient Boosting Classifier is the selected "
        "machine learning model used for customer churn prediction."
    )

with model_col2:

    st.metric(
        "Model Type",
        "Classification"
    )


# ============================================================
# PERFORMANCE METRICS
# ============================================================

st.markdown("---")

st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

accuracy = metrics.get(
    "accuracy",
    0
)

precision = metrics.get(
    "precision",
    0
)

recall = metrics.get(
    "recall",
    0
)

f1 = metrics.get(
    "f1",
    0
)

col1.metric(
    "Accuracy",
    f"{accuracy * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{precision * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{recall * 100:.2f}%"
)

col4.metric(
    "F1-Score",
    f"{f1 * 100:.2f}%"
)


# ============================================================
# METRIC INTERPRETATION
# ============================================================

with st.expander(
    "Understanding the Performance Metrics"
):

    st.markdown(
        """
        **Accuracy:** Percentage of all predictions that are correct.

        **Precision:** Percentage of customers predicted as churners
        who actually churned.

        **Recall:** Percentage of actual churners correctly identified
        by the model.

        **F1-Score:** Balanced measure combining precision and recall.
        """
    )


# ============================================================
# PERFORMANCE VISUALIZATION
# ============================================================

st.markdown("---")

st.subheader(
    "Model Performance Visualization"
)

metrics_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

metrics_values = [
    accuracy * 100,
    precision * 100,
    recall * 100,
    f1 * 100
]

fig, ax = plt.subplots(
    figsize=(10, 5)
)

bars = ax.bar(
    metrics_names,
    metrics_values,
    width=0.55
)

ax.set_ylim(
    0,
    100
)

ax.set_ylabel(
    "Score (%)"
)

ax.set_title(
    "Gradient Boosting Model Performance"
)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for bar, value in zip(
    bars,
    metrics_values
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1.5,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontweight="bold"
    )

plt.tight_layout()

st.pyplot(
    fig,
    width="stretch"
)

plt.close(fig)


# ============================================================
# DATASET OVERVIEW
# ============================================================

st.markdown("---")

st.subheader(
    "Dataset Overview"
)

if df is not None:

    total_customers = len(df)

    if "Exited" in df.columns:

        churned_customers = int(
            df["Exited"].sum()
        )

        stayed_customers = (
            total_customers -
            churned_customers
        )

        churn_rate = (
            churned_customers /
            total_customers *
            100
        )

        data_col1, data_col2, data_col3, data_col4 = st.columns(4)

        data_col1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        data_col2.metric(
            "Stayed",
            f"{stayed_customers:,}"
        )

        data_col3.metric(
            "Churned",
            f"{churned_customers:,}"
        )

        data_col4.metric(
            "Overall Churn Rate",
            f"{churn_rate:.2f}%"
        )

    else:

        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

else:

    st.info(
        "Dataset overview is unavailable because "
        "the CSV dataset could not be found."
    )


# ============================================================
# CHURN DISTRIBUTION
# ============================================================

if df is not None and "Exited" in df.columns:

    st.markdown("---")

    st.subheader(
        "Customer Churn Distribution"
    )

    distribution_col1, distribution_col2 = st.columns(
        [1.5, 1]
    )

    counts = (
        df["Exited"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    with distribution_col1:

        fig, ax = plt.subplots(
            figsize=(8, 4.5)
        )

        bars = ax.bar(
            ["Stayed", "Churned"],
            counts.values,
            width=0.55
        )

        ax.set_ylabel(
            "Number of Customers"
        )

        ax.set_title(
            "Customer Churn Distribution"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, value in zip(
            bars,
            counts.values
        ):

            percentage = (
                value /
                len(df) *
                100
            )

            ax.text(
                bar.get_x() +
                bar.get_width() / 2,
                value + len(df) * 0.01,
                f"{value:,}\n({percentage:.1f}%)",
                ha="center",
                va="bottom",
                fontweight="bold"
            )

        plt.tight_layout()

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)

    with distribution_col2:

        st.markdown(
            """
            ### Dataset Interpretation

            The dashboard summarizes the distribution of customers
            who stayed with the service and customers who exited.

            This distribution provides an initial understanding of
            the class balance used for churn prediction.
            """
        )


# ============================================================
# SYSTEM INFORMATION
# ============================================================

st.markdown("---")

st.subheader(
    "Prediction System"
)

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:

    st.markdown(
        """
        **Machine Learning Model**

        Gradient Boosting Classifier
        """
    )

with info_col2:

    st.markdown(
        """
        **Prediction Target**

        Customer Churn (`Exited`)
        """
    )

with info_col3:

    st.markdown(
        """
        **Application**

        Streamlit Web Application
        """
    )


# ============================================================
# NAVIGATION / WORKFLOW
# ============================================================

st.markdown("---")

st.subheader(
    "Application Workflow"
)

workflow_col1, workflow_col2, workflow_col3 = st.columns(3)

with workflow_col1:

    st.markdown(
        """
        ### 1. Dashboard

        Review dataset information and
        model performance.
        """
    )

with workflow_col2:

    st.markdown(
        """
        ### 2. Prediction

        Enter customer information and
        obtain a churn prediction.
        """
    )

with workflow_col3:

    st.markdown(
        """
        ### 3. Model Evaluation

        Compare trained models and
        analyze the selected model.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Customer Churn Prediction System using Gradient Boosting Classification"
)