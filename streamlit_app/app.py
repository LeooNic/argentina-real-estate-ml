"""
Streamlit application for interactive real estate price prediction demo.

This application provides a user-friendly interface to predict property prices
in Argentina using the trained machine learning model.

Author: Leonel Nicotra <leonelnicotra97@gmail.com>
GitHub: https://github.com/LeooNic/argentina-real-estate-prediction
Created: 2025-09-21
Version: 1.0.0
"""

import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Add src to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Configure page
st.set_page_config(
    page_title="Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_data
def load_model_artifacts():
    """Load model artifacts with caching."""
    try:
        # Define paths
        base_dir = Path(__file__).parent.parent
        model_path = base_dir / "models" / "trained_models" / "random_forest_v2.pkl"
        features_path = base_dir / "models" / "model_artifacts" / "feature_columns.pkl"

        # Load model
        model = joblib.load(model_path)
        feature_columns = joblib.load(features_path)

        return model, feature_columns

    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None


def prepare_features_for_prediction(input_data, feature_columns):
    """
    Prepare features for prediction from input data.

    Args:
        input_data: Dictionary with input values
        feature_columns: List of expected feature column names

    Returns:
        pd.DataFrame: Prepared features dataframe
    """
    # Calculate derived features
    surface_covered = input_data.get('surface_covered', input_data['surface_total'])
    surface_ratio = surface_covered / input_data['surface_total'] if input_data['surface_total'] > 0 else 1.0
    rooms_per_bath = input_data['rooms'] / input_data['bathrooms'] if input_data['bathrooms'] > 0 else input_data['rooms']
    bathroom_density = input_data['bathrooms'] / input_data['surface_total'] if input_data['surface_total'] > 0 else 0.0

    # Calculate temporal features
    month_sin = np.sin(2 * np.pi * input_data['publish_month'] / 12)
    month_cos = np.cos(2 * np.pi * input_data['publish_month'] / 12)

    # Create base feature dictionary
    features_dict = {
        'lat': input_data['lat'],
        'lon': input_data['lon'],
        'rooms': input_data['rooms'],
        'bedrooms': input_data['bedrooms'],
        'bathrooms': input_data['bathrooms'],
        'surface_total': input_data['surface_total'],
        'surface_covered': surface_covered,
        'surface_ratio': surface_ratio,
        'rooms_per_bath': rooms_per_bath,
        'publish_year': input_data['publish_year'],
        'publish_month': input_data['publish_month'],
        'month_sin': month_sin,
        'month_cos': month_cos,
        'price_per_room': (input_data['surface_total'] * 1000) / max(input_data['rooms'], 1),  # Estimate based on surface and rooms
        'bathroom_density': bathroom_density,
        'neighborhood_encoded': input_data['neighborhood_encoded'],
        'poi_parks_density': input_data['poi_parks_density'],
        'poi_schools_density': input_data['poi_schools_density']
    }

    # Create one-hot encoded features for property_type
    property_types = ['PH', 'apartment', 'commercial', 'house', 'land', 'office']
    for prop_type in property_types:
        features_dict[f'property_type_{prop_type}'] = 1 if input_data['property_type'] == prop_type else 0

    # Create one-hot encoded features for operation_type
    operation_types = ['rent', 'sale']
    for op_type in operation_types:
        features_dict[f'operation_type_{op_type}'] = 1 if input_data['operation_type'] == op_type else 0

    # Create DataFrame
    df = pd.DataFrame([features_dict])

    # Ensure all required features are present
    for feature in feature_columns:
        if feature not in df.columns:
            df[feature] = 0.0

    # Select only the features used in training
    df = df[feature_columns]

    return df


def create_map(lat, lon):
    """Create a map centered on the property location."""
    fig = px.scatter_map(
        lat=[lat],
        lon=[lon],
        map_style="open-street-map",
        zoom=12,
        title="Property Location",
        height=400
    )
    fig.update_layout(
        map=dict(
            center=dict(lat=lat, lon=lon)
        ),
        margin={"r":0,"t":30,"l":0,"b":0}
    )
    return fig


def plot_feature_importance(model, feature_columns):
    """Plot feature importance from the model."""
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=True).tail(15)

        fig = px.bar(
            importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title='Top 15 Feature Importances',
            labels={'importance': 'Importance', 'feature': 'Feature'}
        )
        fig.update_layout(height=500)
        return fig
    return None


def main():
    """Main Streamlit application."""
    # Title and description
    st.title("🏠 Real Estate Price Predictor")
    st.markdown("""
    **Predict property prices in Argentina using machine learning**

    This tool uses a Random Forest model trained on real estate data to predict property prices.
    The model achieves **8.22% MAPE** on test data with 26 engineered features.
    """)

    # Load model artifacts
    model, feature_columns = load_model_artifacts()

    if model is None or feature_columns is None:
        st.error("⚠️ Could not load model artifacts. Please check the model files.")
        return

    st.success(f"✅ Model loaded successfully! Using {len(feature_columns)} features.")

    # Create two columns for input and results
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("🏗️ Property Details")

        # Basic property information
        st.subheader("Basic Information")
        property_type = st.selectbox(
            "Property Type",
            options=['apartment', 'house', 'PH', 'office', 'commercial', 'land'],
            index=0
        )

        operation_type = st.selectbox(
            "Operation Type",
            options=['sale', 'rent'],
            index=0
        )

        # Property specifications
        st.subheader("Property Specifications")
        surface_total = st.number_input(
            "Total Surface (m²)",
            min_value=10.0,
            max_value=10000.0,
            value=100.0,
            step=10.0
        )

        surface_covered = st.number_input(
            "Covered Surface (m²)",
            min_value=10.0,
            max_value=float(surface_total),
            value=min(80.0, surface_total),
            step=10.0
        )

        col1_1, col1_2 = st.columns(2)
        with col1_1:
            rooms = st.number_input("Rooms", min_value=1, max_value=20, value=3, step=1)
            bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=2, step=1)

        with col1_2:
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)

        # Location information
        st.subheader("Location")
        col1_3, col1_4 = st.columns(2)
        with col1_3:
            lat = st.number_input(
                "Latitude",
                min_value=-55.0,
                max_value=-20.0,
                value=-34.6118,  # Buenos Aires default
                step=0.0001,
                format="%.4f"
            )

        with col1_4:
            lon = st.number_input(
                "Longitude",
                min_value=-75.0,
                max_value=-50.0,
                value=-58.3960,  # Buenos Aires default
                step=0.0001,
                format="%.4f"
            )

        # Advanced features
        with st.expander("🔧 Advanced Features"):
            publish_year = st.number_input(
                "Publication Year",
                min_value=2010,
                max_value=2025,
                value=2024,
                step=1
            )

            publish_month = st.number_input(
                "Publication Month",
                min_value=1,
                max_value=12,
                value=1,
                step=1
            )

            neighborhood_encoded = st.slider(
                "Neighborhood Quality (0=poor, 1=excellent)",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1
            )

            poi_parks_density = st.slider(
                "Parks Density",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.05
            )

            poi_schools_density = st.slider(
                "Schools Density",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.05
            )

    with col2:
        st.header("🎯 Prediction Results")

        # Predict button
        if st.button("🔮 Predict Price", type="primary", use_container_width=True):
            # Prepare input data
            input_data = {
                'lat': lat,
                'lon': lon,
                'rooms': rooms,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'surface_total': surface_total,
                'surface_covered': surface_covered,
                'property_type': property_type,
                'operation_type': operation_type,
                'publish_year': publish_year,
                'publish_month': publish_month,
                'neighborhood_encoded': neighborhood_encoded,
                'poi_parks_density': poi_parks_density,
                'poi_schools_density': poi_schools_density
            }

            try:
                # Prepare features
                features_df = prepare_features_for_prediction(input_data, feature_columns)

                # Make prediction
                prediction = model.predict(features_df)[0]
                prediction = max(prediction, 0)  # Ensure positive prediction

                # Display prediction
                st.success(f"💰 **Predicted Price: ${prediction:,.2f} USD**")

                # Additional metrics
                price_per_m2 = prediction / surface_total
                st.metric("Price per m²", f"${price_per_m2:,.2f} USD/m²")

                # Confidence note
                st.info("📊 **Model Performance:** 8.22% MAPE on test data")

                # Property summary
                with st.expander("📋 Property Summary"):
                    st.write(f"**Property Type:** {property_type.title()}")
                    st.write(f"**Operation:** {operation_type.title()}")
                    st.write(f"**Total Surface:** {surface_total:,.0f} m²")
                    st.write(f"**Covered Surface:** {surface_covered:,.0f} m²")
                    st.write(f"**Rooms:** {rooms} | **Bedrooms:** {bedrooms} | **Bathrooms:** {bathrooms}")
                    st.write(f"**Location:** {lat:.4f}, {lon:.4f}")

            except Exception as e:
                st.error(f"❌ Error making prediction: {e}")
                logger.error(f"Prediction error: {e}")

        # Map
        st.subheader("📍 Property Location")
        try:
            map_fig = create_map(lat, lon)
            st.plotly_chart(map_fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not load map: {e}")

    # Model information section
    st.header("🤖 Model Information")

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("📊 Model Performance")
        st.metric("Model Type", "Random Forest")
        st.metric("Test MAPE", "8.22%")
        st.metric("Features Used", len(feature_columns))
        st.metric("Model Version", "v2")

    with col4:
        st.subheader("🎯 Feature Importance")
        try:
            importance_fig = plot_feature_importance(model, feature_columns)
            if importance_fig:
                st.plotly_chart(importance_fig, use_container_width=True)
            else:
                st.info("Feature importance not available for this model type.")
        except Exception as e:
            st.warning(f"Could not display feature importance: {e}")

    # Footer
    st.markdown("---")
    st.markdown("""
    **About this model:**
    - Trained on Argentine real estate data
    - Uses 26 engineered features including geospatial and temporal features
    - Includes POI density calculations for parks and schools
    - Achieves 8.22% MAPE on test data
    """)


if __name__ == "__main__":
    main()