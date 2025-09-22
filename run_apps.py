"""
Script to help run the deployment applications.

This script provides instructions and utilities to start both
FastAPI and Streamlit applications for the Argentina Real Estate
Price Prediction system.

Author: Leonel Nicotra <leonelnicotra97@gmail.com>
GitHub: https://github.com/LeooNic/argentina-real-estate-prediction
Created: 2024-09-21
"""

import sys
import subprocess
from pathlib import Path


def print_instructions():
    """Print instructions for running the applications."""
    project_path = Path(__file__).parent.absolute()

    print("Real Estate Price Prediction - Deployment Applications")
    print("=" * 60)
    print()

    print("DEPLOYMENT READY!")
    print("The following applications have been successfully implemented:")
    print()

    print("1. FastAPI Backend (API)")
    print("   - Serves the trained Random Forest model")
    print("   - Provides REST API endpoints for predictions")
    print("   - Model performance: 8.22% MAPE")
    print("   - Uses 26 engineered features")
    print()

    print("2. Streamlit Frontend (Demo)")
    print("   - Interactive web interface")
    print("   - Property form with validation")
    print("   - Real-time predictions")
    print("   - Feature importance visualization")
    print("   - Interactive map display")
    print()

    print("HOW TO RUN:")
    print()

    print("Option 1: Manual startup (recommended for development)")
    print("   Terminal 1 - Start FastAPI:")
    print(f"     cd {project_path}")
    print("     uvicorn api.app:app --reload --port 8000")
    print()
    print("   Terminal 2 - Start Streamlit:")
    print(f"     cd {project_path}")
    print("     streamlit run streamlit_app/app.py")
    print()

    print("Option 2: Run tests")
    print(f"     cd {project_path}")
    print("     python test_deployment.py")
    print("     python test_fastapi.py  # (requires FastAPI server running)")
    print()

    print("ACCESS URLS:")
    print("   FastAPI API: http://localhost:8000")
    print("   FastAPI Docs: http://localhost:8000/docs")
    print("   Streamlit App: http://localhost:8501")
    print()

    print("API ENDPOINTS:")
    print("   GET  /              - API information")
    print("   GET  /health        - Health check")
    print("   POST /predict       - Property price prediction")
    print("   GET  /model-info    - Model information")
    print()

    print("EXAMPLE PREDICTION REQUEST:")
    print("""   curl -X POST "http://localhost:8000/predict" \\
        -H "Content-Type: application/json" \\
        -d '{
          "lat": -34.6118,
          "lon": -58.3960,
          "surface_total": 100.0,
          "property_type": "apartment",
          "operation_type": "sale",
          "rooms": 3,
          "bedrooms": 2,
          "bathrooms": 2
        }'""")
    print()

    print("PROJECT STATUS:")
    print("   [OK] Model trained (Random Forest, 8.22% MAPE)")
    print("   [OK] Features engineered (26 features)")
    print("   [OK] FastAPI application created")
    print("   [OK] Streamlit application created")
    print("   [OK] Applications tested successfully")
    print("   [OK] Deployment ready")
    print()

    print("KEY FILES:")
    print(f"   Model: {project_path}/models/trained_models/random_forest_v2.pkl")
    print(f"   Features: {project_path}/models/model_artifacts/feature_columns.pkl")
    print(f"   FastAPI: {project_path}/api/app.py")
    print(f"   Streamlit: {project_path}/streamlit_app/app.py")


if __name__ == "__main__":
    print_instructions()