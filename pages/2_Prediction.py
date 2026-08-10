import streamlit as st
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon=None,
    layout="wide"
)

# ============================================================
# PROJECT ROOT / MODEL IMPORT
# ============================================================

try:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from model_utils import predict

except Exception as e:
    st.error("Unable to load the prediction model.")
    st.exception(e)
    st.stop()


# ============================================================
# PAGE HEADER
# ============================================================

st.title("Customer Churn Prediction")

st.write(
    "Enter customer information to estimate churn probability "
    "and assess the customer's retention risk."
)

st.markdown("---")


# ============================================================
# CUSTOMER INPUT SECTION
# ============================================================

st.subheader("Customer Information")

st.caption(
    "Provide the customer's demographic, account, and activity details."
)

col1, col2, col3 = st.columns(3)

with col1:
    credit_score = st.slider(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=600
    )

    age = st.slider(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    tenure = st.slider(
        "Tenure (Years)",
        min_value=0,
        max_value=10,
        value=3
    )

with col2:
    geography = st.selectbox(
        "Geography",
        ["France", "Germany", "Spain"]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    products = st.slider(
        "Number of Products",
        min_value=0,
        max_value=4,
        value=1
    )

with col3:
    balance = st.number_input(
        "Balance ($)",
        min_value=0.0,
        value=0.0,
        step=1000.0
    )

    salary = st.number_input(
        "Estimated Salary ($)",
        min_value=0.0,
        value=50000.0,
        step=1000.0
    )

    has_card = st.radio(
        "Has Credit Card",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
        horizontal=True
    )

    active = st.radio(
        "Active Member",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
        horizontal=True
    )


# ============================================================
# INPUT SUMMARY
# ============================================================

with st.expander("View Customer Input Summary"):

    input_summary = pd.DataFrame({
        "Attribute": [
            "Credit Score",
            "Age",
            "Tenure",
            "Number of Products",
            "Geography",
            "Gender",
            "Balance",
            "Estimated Salary",
            "Has Credit Card",
            "Active Member"
        ],
        "Value": [
            credit_score,
            age,
            f"{tenure} years",
            products,
            geography,
            gender,
            f"${balance:,.2f}",
            f"${salary:,.2f}",
            "Yes" if has_card == 1 else "No",
            "Yes" if active == 1 else "No"
        ]
    })

    st.dataframe(
        input_summary,
        width="stretch",
        hide_index=True
    )


st.markdown("")

predict_button = st.button(
    "Get Churn Prediction",
    width="stretch",
    type="primary"
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    data = {
        "CreditScore": credit_score,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": has_card,
        "IsActiveMember": active,
        "EstimatedSalary": salary,
        "Geography": geography,
        "Gender": gender
    }

    try:

        pred, prob = predict(data)

        prob = float(prob)
        stay_prob = 1.0 - prob

        # ====================================================
        # RESULT HEADER
        # ====================================================

        st.markdown("---")
        st.subheader("Prediction Result")

        result_col, probability_col = st.columns([1, 2])

        with result_col:

            if pred == 1:
                st.error("HIGH RISK")
                st.markdown("### Likely to Churn")
                risk_text = "High churn risk"
            else:
                st.success("LOW RISK")
                st.markdown("### Likely to Stay")
                risk_text = "Low churn risk"

        with probability_col:

            st.metric(
                "Churn Probability",
                f"{prob * 100:.2f}%"
            )

            st.progress(
                min(max(prob, 0.0), 1.0)
            )

            st.caption(
                f"Estimated risk level: {risk_text}"
            )


        # ====================================================
        # KEY RESULT CARDS
        # ====================================================

        st.markdown("### Prediction Summary")

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Prediction",
            "CHURN" if pred == 1 else "STAY"
        )

        metric2.metric(
            "Churn Probability",
            f"{prob * 100:.2f}%"
        )

        metric3.metric(
            "Stay Probability",
            f"{stay_prob * 100:.2f}%"
        )

        metric4.metric(
            "Risk Level",
            "HIGH" if pred == 1 else "LOW"
        )


        # ====================================================
        # PROBABILITY VISUALIZATION
        # ====================================================

        st.markdown("---")
        st.subheader("Churn Probability Analysis")

        probability_df = pd.DataFrame(
            {
                "Outcome": ["Stay", "Churn"],
                "Probability (%)": [
                    stay_prob * 100,
                    prob * 100
                ]
            }
        )

        chart_col, interpretation_col = st.columns([2, 1])

        with chart_col:

            fig, ax = plt.subplots(
                figsize=(8, 4.5)
            )

            bars = ax.bar(
                probability_df["Outcome"],
                probability_df["Probability (%)"]
            )

            ax.set_title(
                "Stay vs Churn Probability"
            )

            ax.set_ylabel(
                "Probability (%)"
            )

            ax.set_ylim(
                0,
                100
            )

            ax.grid(
                axis="y",
                alpha=0.25
            )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            for bar, value in zip(
                bars,
                probability_df["Probability (%)"]
            ):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 2,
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

        with interpretation_col:

            st.markdown("#### Interpretation")

            if pred == 1:

                st.warning(
                    "The model estimates that this customer "
                    "has a higher probability of leaving the service. "
                    "The customer may be considered for retention action."
                )

            else:

                st.info(
                    "The model estimates that this customer "
                    "is more likely to remain with the service. "
                    "The current customer profile indicates lower churn risk."
                )


        # ====================================================
        # RISK SCALE
        # ====================================================

        st.markdown("---")
        st.subheader("Risk Assessment")

        risk_col1, risk_col2, risk_col3 = st.columns(3)

        risk_col1.metric(
            "Low Risk",
            "< 30%"
        )

        risk_col2.metric(
            "Medium Risk",
            "30% – 60%"
        )

        risk_col3.metric(
            "High Risk",
            "> 60%"
        )

        st.progress(
            min(max(prob, 0.0), 1.0)
        )

        st.caption(
            f"Customer's estimated churn probability: {prob * 100:.2f}%"
        )


        # ====================================================
        # CUSTOMER PROFILE VISUALIZATION
        # ====================================================

        st.markdown("---")
        st.subheader("Customer Profile")

        profile_col1, profile_col2 = st.columns(2)

        with profile_col1:

            profile_df = pd.DataFrame({
                "Attribute": [
                    "Credit Score",
                    "Age",
                    "Tenure",
                    "Products"
                ],
                "Value": [
                    credit_score,
                    age,
                    tenure,
                    products
                ]
            })

            st.dataframe(
                profile_df,
                width="stretch",
                hide_index=True
            )

        with profile_col2:

            account_df = pd.DataFrame({
                "Attribute": [
                    "Balance",
                    "Estimated Salary",
                    "Credit Card",
                    "Active Member"
                ],
                "Value": [
                    f"${balance:,.2f}",
                    f"${salary:,.2f}",
                    "Yes" if has_card == 1 else "No",
                    "Yes" if active == 1 else "No"
                ]
            })

            st.dataframe(
                account_df,
                width="stretch",
                hide_index=True
            )


        # ====================================================
        # RETENTION RECOMMENDATION
        # ====================================================

        st.markdown("---")
        st.subheader("Recommended Action")

        if pred == 1:

            st.warning(
                "Retention attention recommended. "
                "The customer has been classified as a potential "
                "churn customer based on the current profile."
            )

        else:

            st.success(
                "No immediate high-risk signal detected. "
                "Continue regular customer engagement and monitoring."
            )


        # ====================================================
        # MODEL INFORMATION
        # ====================================================

        with st.expander("Model Information"):

            st.write(
                "The prediction is generated using the deployed "
                "Gradient Boosting Classification model."
            )

            st.write(
                "The model uses customer demographic and account-related "
                "attributes to estimate the probability of customer churn."
            )


    except Exception as e:

        st.error(
            f"Prediction failed: {str(e)}"
        )

        st.exception(e)