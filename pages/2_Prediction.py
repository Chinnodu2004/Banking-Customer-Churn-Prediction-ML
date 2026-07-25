import streamlit as st
import sys
import os
import matplotlib.pyplot as plt

st.title(" PREDICTION")

try:
    # Add parent directory to path so we can import model_utils
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)

    from model_utils import predict
    
    st.write("Enter customer details to predict churn probability")

    st.markdown("---")

    # Input form
    st.subheader(" Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.slider("Credit Score", 300, 900, 600)
        age = st.slider("Age", 18, 100, 30)
        tenure = st.slider("Tenure (Years)", 0, 10, 3)
        products = st.slider("Number of Products", 0, 4, 1)

    with col2:
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        has_card = st.radio("Has Credit Card", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        active = st.radio("Is Active Member", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

    balance = st.number_input("Balance ($)", min_value=0.0, value=0.0, step=1000.0)
    salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=50000.0, step=1000.0)

    st.markdown("---")

    # Prediction button
    if st.button(" Get Prediction", use_container_width=True, type="primary"):
        
        # Prepare data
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
        
        # Get prediction
        pred, prob = predict(data)
        
        st.markdown("---")
        
        # Display Result
        st.subheader(" Prediction Result")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            if pred == 1:
                st.error(" HIGH RISK")
                st.markdown("### Likely to Churn")
            else:
                st.success(" LOW RISK")
                st.markdown("### Unlikely to Churn")
        
        with col2:
            st.markdown(f"### Churn Probability: {prob*100:.2f}%")
            st.progress(min(prob, 1.0))
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart
            st.subheader(" Probability Distribution")
            fig1, ax1 = plt.subplots(figsize=(8, 5))
            categories = ["Stay", "Churn"]
            probabilities = [(1-prob)*100, prob*100]
            colors = ['#4ECDC4', '#FF6B6B']
            
            bars = ax1.bar(categories, probabilities, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
            ax1.set_ylim(0, 100)
            ax1.set_ylabel('Probability (%)', fontweight='bold')
            ax1.set_title('Predicted Outcome Probabilities', fontweight='bold', fontsize=12)
            ax1.grid(axis='y', alpha=0.3)
            
            for bar, val in zip(bars, probabilities):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
            
            plt.tight_layout()
            st.pyplot(fig1)
        
        with col2:
            # Pie chart
            st.subheader(" Outcome Distribution")
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            labels = ["Stay", "Churn"]
            sizes = [(1-prob)*100, prob*100]
            colors_pie = ['#4ECDC4', '#FF6B6B']
            
            wedges, texts, autotexts = ax2.pie(sizes, labels=labels, autopct='%1.1f%%',
                                                colors=colors_pie, startangle=90,
                                                textprops={'fontsize': 11, 'fontweight': 'bold'})
            ax2.set_title('Predicted Outcome Distribution', fontweight='bold', fontsize=12)
            
            plt.tight_layout()
            st.pyplot(fig2)

        st.markdown("---")
except Exception as e:
    st.error(f"Error loading prediction page: {str(e)}")
    st.write(f"Project root: {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}")
    import traceback
    st.write(traceback.format_exc())

