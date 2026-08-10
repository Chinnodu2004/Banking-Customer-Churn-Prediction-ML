import streamlit as st
import os
import pandas as pd

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PROJECT ROOT / DATASET
# ============================================================

project_root = os.path.dirname(
    os.path.abspath(__file__)
)

dataset_path = os.path.join(
    project_root,
    "credit-card-customer-churn.csv"
)

# ============================================================
# OPTIONAL DATASET INFORMATION
# ============================================================

df = None

try:
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
except Exception:
    df = None


# ============================================================
# HEADER
# ============================================================

st.title("Customer Churn Prediction System")

st.write(
    "A machine learning application for predicting whether "
    "a credit card customer is likely to churn based on "
    "demographic, account, and activity-related attributes."
)

st.markdown("---")


# ============================================================
# HERO / PROJECT SUMMARY
# ============================================================

hero_col1, hero_col2 = st.columns(
    [2, 1]
)

with hero_col1:

    st.subheader(
        "Customer Churn Prediction using Gradient Boosting"
    )

    st.write(
        """
        The system uses a **Gradient Boosting Classifier** to
        estimate customer churn. Users can enter customer details
        through the Prediction page and obtain a churn prediction,
        probability estimate, and risk assessment.
        """
    )

    st.info(
        "Use the sidebar to explore Dashboard, Prediction, "
        "and Model Evaluation."
    )

with hero_col2:

    st.metric(
        "Machine Learning Model",
        "Gradient Boosting"
    )

    st.metric(
        "Prediction Task",
        "Binary Classification"
    )


# ============================================================
# DATASET SUMMARY
# ============================================================

st.markdown("---")

st.subheader("Project Overview")

if df is not None:

    total_records = len(df)

    total_features = (
        len(df.columns) - 1
        if "Exited" in df.columns
        else len(df.columns)
    )

    if "Exited" in df.columns:

        churned = int(
            df["Exited"].sum()
        )

        stayed = (
            total_records -
            churned
        )

        churn_rate = (
            churned /
            total_records *
            100
        )

    else:

        churned = None
        stayed = None
        churn_rate = None

else:

    total_records = 10000
    total_features = 10
    churned = None
    stayed = None
    churn_rate = None


data_col1, data_col2, data_col3, data_col4 = st.columns(4)

data_col1.metric(
    "Total Customers",
    f"{total_records:,}"
)

data_col2.metric(
    "Input Features",
    f"{total_features}"
)

data_col3.metric(
    "Target Variable",
    "Exited"
)

if churn_rate is not None:

    data_col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

else:

    data_col4.metric(
        "Task",
        "Churn / Stay"
    )


# ============================================================
# DATASET TARGET INFORMATION
# ============================================================

st.markdown("---")

st.subheader("Prediction Target")

target_col1, target_col2 = st.columns(2)

with target_col1:

    st.markdown(
        """
        ### Stay — `Exited = 0`

        The customer is classified as a customer who remains
        with the service.
        """
    )

with target_col2:

    st.markdown(
        """
        ### Churn — `Exited = 1`

        The customer is classified as a customer who leaves
        or exits the service.
        """
    )


# ============================================================
# FEATURES USED
# ============================================================

st.markdown("---")

st.subheader("Customer Attributes Used for Prediction")

feature_groups = [
    [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance"
    ],
    [
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary"
    ],
    [
        "Geography",
        "Gender"
    ]
]

feature_columns = st.columns(3)

for column, features in zip(
    feature_columns,
    feature_groups
):

    with column:

        for feature in features:

            st.write(
                f"• `{feature}`"
            )


# ============================================================
# SYSTEM WORKFLOW
# ============================================================

st.markdown("---")

st.subheader("Application Workflow")

workflow1, workflow2, workflow3 = st.columns(3)

with workflow1:

    st.markdown(
        """
        ### 1. Dashboard

        Review model performance and
        overall dataset information.

        **Output**
        - Performance metrics
        - Dataset statistics
        - Churn distribution
        """
    )

with workflow2:

    st.markdown(
        """
        ### 2. Prediction

        Enter customer information and
        generate an individual churn prediction.

        **Output**
        - Stay / Churn
        - Churn probability
        - Risk assessment
        """
    )

with workflow3:

    st.markdown(
        """
        ### 3. Model Evaluation

        Analyze trained classification models
        and evaluate the selected model.

        **Output**
        - Model comparison
        - Confusion matrix
        - Feature importance
        """
    )


# ============================================================
# MODEL DETAILS
# ============================================================

st.markdown("---")

st.subheader("Machine Learning Configuration")

config_col1, config_col2, config_col3, config_col4 = st.columns(4)

with config_col1:

    st.markdown(
        """
        **Algorithm**

        Gradient Boosting Classifier
        """
    )

with config_col2:

    st.markdown(
        """
        **Data Split**

        80% Training / 20% Testing
        """
    )

with config_col3:

    st.markdown(
        """
        **Scaling**

        StandardScaler
        """
    )

with config_col4:

    st.markdown(
        """
        **Encoding**

        One-Hot Encoding
        """
    )


# ============================================================
# GETTING STARTED
# ============================================================

st.markdown("---")

st.subheader("Getting Started")

st.write(
    """
    Use the navigation menu in the sidebar to explore the
    application. Start with the **Dashboard** to view the
    system overview, use **Prediction** to assess an individual
    customer, and open **Model Evaluation** to examine model
    performance and comparison.
    """
)


# ============================================================
# SYSTEM STATUS
# ============================================================

st.markdown("---")

st.success(
    "System Ready — The customer churn prediction application "
    "is ready for analysis and prediction."
)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Customer Churn Prediction System using Gradient Boosting Classification"
)