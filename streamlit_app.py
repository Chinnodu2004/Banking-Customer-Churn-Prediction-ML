import streamlit as st
import os

st.set_page_config(page_title="Churn Prediction System", layout="wide")

st.title(" CUSTOMER CHURN PREDICTION SYSTEM")

st.markdown(
    """
    Welcome to the Customer Churn Prediction System!
    
    This machine learning application predicts whether a credit card customer will churn (leave the service) 
    based on their profile and behavioral data.
    """
)

st.markdown("---")

# Project Overview
with st.expander(" Project Overview", expanded=True):
    st.markdown(
        """
        ### About This Project
        
        This system uses a **Gradient Boosting Classifier** to predict customer churn with high accuracy.
        
        **Dataset:** `credit-card-customer-churn.csv`
        - **Total Records:** 10,000 customers
        - **Target Variable:** `Exited` (0 = Stay, 1 = Churn)
        
        **Features Analyzed:**
        - `CreditScore` - Customer's credit score
        - `Age` - Customer's age
        - `Tenure` - Years as a customer
        - `Balance` - Account balance
        - `NumOfProducts` - Number of products owned
        - `HasCrCard` - Credit card ownership
        - `IsActiveMember` - Active member status
        - `EstimatedSalary` - Annual salary estimate
        - `Geography` - Country (France, Germany, Spain)
        - `Gender` - Male or Female
        
        **Model Details:**
        - Algorithm: `GradientBoostingClassifier`
        - Training/Test Split: 80/20
        - Feature Scaling: StandardScaler
        - Encoding: One-hot for categorical features
        - Random State: 42 (deterministic results)
        """
    )

st.markdown("---")

# How to Use Guide
st.subheader(" How to Use This System")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        """
        ###  Dashboard
        
        View model performance metrics and detailed evaluation.
        
        **Contains:**
        - Accuracy, Precision, Recall, F1-Score
        - Performance visualization
        - Model configuration
        """
    )

with col2:
    st.markdown(
        """
        ###  Prediction
        
        Enter customer details to predict churn probability.
        
        **Includes:**
        - Interactive input form
        - Real-time prediction
        - Probability charts
        """
    )

with col3:
    st.markdown(
        """
        ###  Model Evaluation
        
        Analyze detailed model performance.
        
        **Features:**
        - Metrics interpretation
        - Performance visualization
        - Model strengths
        """
    )

with col4:
    st.markdown(
        """
        ###  Home
        
        Project overview and guidelines.
        
        **Includes:**
        - Project description
        - Navigation guide
        - System information
        """
    )

st.markdown("---")

# Quick Stats
st.subheader(" Quick Stats")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("""
    **Model Algorithm**
    
    Gradient Boosting Classifier
    """)

with col2:
    st.info("""
    **Data Size**
    
    10,000 customer records
    """)

with col3:
    st.info("""
    **Features**
    
    10 customer attributes
    """)

st.markdown("---")

# Getting Started
st.subheader(" Getting Started")

st.markdown(
    """
    1. **Go to Dashboard** → View model performance metrics
    2. **Go to Prediction** → Enter customer details and get churn prediction
    3. **Go to Model Evaluation** → Understand how the model works
    
    Use the sidebar menu to navigate between pages.
    """
)

st.markdown("---")

st.success("""
 **System Ready to Use**

The model is trained and ready for predictions. Navigate using the sidebar menu to explore different sections.
""")