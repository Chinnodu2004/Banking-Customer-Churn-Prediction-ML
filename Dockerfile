# Multi-stage build for Customer Churn Prediction System
FROM python:3.11-slim as builder

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Final stage
FROM python:3.11-slim

WORKDIR /app

# Copy Python dependencies from builder
COPY --from=builder /root/.local /root/.local

# Add local pip bin to PATH
ENV PATH=/root/.local/bin:$PATH

# Copy application files
COPY train_model.py .
COPY model_utils.py .
COPY app.py .
COPY streamlit_app.py .
COPY pages/ pages/
COPY templates/ templates/
COPY credit-card-customer-churn.csv .
COPY README.md .

# Expose ports
# Flask app on 5000, Streamlit on 8501
EXPOSE 5000 8501

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Default command (can be overridden)
CMD ["/bin/bash"]
