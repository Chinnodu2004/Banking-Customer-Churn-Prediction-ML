import streamlit as st
import pickle
import matplotlib.pyplot as plt
import os

st.title(" DASHBOARD")

try:
    # Get the project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Load metrics from the correct path
    metrics_path = os.path.join(project_root, 'metrics.pkl')
    metrics = pickle.load(open(metrics_path, 'rb'))
    
    st.write("Model performance metrics and statistics")

    st.markdown("---")

    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    col2.metric("Precision", f"{metrics['precision']*100:.2f}%")
    col3.metric("Recall", f"{metrics['recall']*100:.2f}%")
    col4.metric("F1-score", f"{metrics['f1']*100:.2f}%")

    st.markdown("---")

    # Metrics Explanation
    with st.expander(" Metrics Explanation"):
        st.markdown(
            """
            **Accuracy:** Percentage of correct predictions out of all predictions.
            
            **Precision:** Of all predicted churners, how many actually churned?
            
            **Recall:** Of all actual churners, how many did we catch?
            
            **F1-Score:** Balanced measure between precision and recall.
            """
        )

    st.markdown("---")

    # Visualization
    st.subheader(" Model Performance Visualization")

    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-score']
    metrics_values = [
        metrics['accuracy']*100,
        metrics['precision']*100,
        metrics['recall']*100,
        metrics['f1']*100
    ]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']

    bars = ax.bar(metrics_names, metrics_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    for bar, value in zip(bars, metrics_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig)

except Exception as e:
    st.error(f"Error loading dashboard: {str(e)}")
    st.write(f"Project root: {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}")

