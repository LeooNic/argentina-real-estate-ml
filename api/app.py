"""
FastAPI application for serving the real estate price prediction model.

This API provides an endpoint to predict property prices in Argentina
using the trained Random Forest model.

Author: Leonel Nicotra <leonelnicotra97@gmail.com>
GitHub: https://github.com/LeooNic/argentina-real-estate-prediction
Created: 2024-09-21
Version: 1.0.0
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Real Estate Price Prediction API",
    description="API for predicting property prices in Argentina",
    version="1.0.0"
)

# Global variables for model and artifacts
model = None
feature_columns = None
MODEL_PATH = None
FEATURES_PATH = None


def load_model_artifacts():
    """Load the trained model and feature columns."""
    global model, feature_columns, MODEL_PATH, FEATURES_PATH

    # Define paths
    base_dir = Path(__file__).parent.parent
    MODEL_PATH = base_dir / "models" / "trained_models" / "random_forest_v2.pkl"
    FEATURES_PATH = base_dir / "models" / "model_artifacts" / "feature_columns.pkl"

    try:
        # Load model
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
            logger.info(f"Model loaded successfully from {MODEL_PATH}")
        else:
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

        # Load feature columns
        if FEATURES_PATH.exists():
            feature_columns = joblib.load(FEATURES_PATH)
            logger.info(f"Feature columns loaded successfully from {FEATURES_PATH}")
            logger.info(f"Expected features: {feature_columns}")
        else:
            raise FileNotFoundError(f"Feature columns file not found: {FEATURES_PATH}")

    except Exception as e:
        logger.error(f"Error loading model artifacts: {e}")
        raise


# Load model artifacts on startup
@app.on_event("startup")
async def startup_event():
    """Load model artifacts when the API starts."""
    load_model_artifacts()


class PropertyRequest(BaseModel):
    """Request model for property price prediction."""

    # Required fields
    lat: float = Field(..., description="Latitude of the property", ge=-90, le=90)
    lon: float = Field(..., description="Longitude of the property", ge=-180, le=180)
    surface_total: float = Field(..., description="Total surface area in m²", gt=0)
    property_type: str = Field(..., description="Type of property")
    operation_type: str = Field(..., description="Operation type (sale/rent)")

    # Optional fields with defaults
    rooms: Optional[int] = Field(2, description="Number of rooms", ge=1)
    bedrooms: Optional[int] = Field(1, description="Number of bedrooms", ge=0)
    bathrooms: Optional[int] = Field(1, description="Number of bathrooms", ge=1)
    surface_covered: Optional[float] = Field(None, description="Covered surface area in m²")
    publish_year: Optional[int] = Field(2024, description="Year of publication", ge=2010, le=2025)
    publish_month: Optional[int] = Field(1, description="Month of publication", ge=1, le=12)
    neighborhood_encoded: Optional[float] = Field(0.5, description="Encoded neighborhood value", ge=0, le=1)
    poi_parks_density: Optional[float] = Field(0.0, description="Parks density around property", ge=0)
    poi_schools_density: Optional[float] = Field(0.0, description="Schools density around property", ge=0)

    @validator('property_type')
    def validate_property_type(cls, v):
        """Validate property type."""
        valid_types = ['apartment', 'house', 'PH', 'office', 'commercial', 'land']
        if v not in valid_types:
            raise ValueError(f'Property type must be one of: {valid_types}')
        return v

    @validator('operation_type')
    def validate_operation_type(cls, v):
        """Validate operation type."""
        valid_operations = ['sale', 'rent']
        if v not in valid_operations:
            raise ValueError(f'Operation type must be one of: {valid_operations}')
        return v


class PredictionResponse(BaseModel):
    """Response model for property price prediction."""

    model_config = {"protected_namespaces": ()}

    price_pred_usd: float = Field(..., description="Predicted price in USD")
    model_version: str = Field(..., description="Version of the model used")
    features_used: int = Field(..., description="Number of features used in prediction")


def prepare_features(request: PropertyRequest) -> pd.DataFrame:
    """
    Prepare features for prediction from the request.

    Args:
        request: PropertyRequest object with input data

    Returns:
        pd.DataFrame: DataFrame with prepared features
    """
    # Set surface_covered to surface_total if not provided
    surface_covered = request.surface_covered or request.surface_total

    # Calculate derived features
    surface_ratio = surface_covered / request.surface_total if request.surface_total > 0 else 1.0
    rooms_per_bath = request.rooms / request.bathrooms if request.bathrooms > 0 else request.rooms
    price_per_room = 0.0  # Will be calculated differently in production
    bathroom_density = request.bathrooms / request.surface_total if request.surface_total > 0 else 0.0

    # Calculate temporal features
    month_sin = np.sin(2 * np.pi * request.publish_month / 12)
    month_cos = np.cos(2 * np.pi * request.publish_month / 12)

    # Create base feature dictionary
    features_dict = {
        'lat': request.lat,
        'lon': request.lon,
        'rooms': request.rooms,
        'bedrooms': request.bedrooms,
        'bathrooms': request.bathrooms,
        'surface_total': request.surface_total,
        'surface_covered': surface_covered,
        'surface_ratio': surface_ratio,
        'rooms_per_bath': rooms_per_bath,
        'publish_year': request.publish_year,
        'publish_month': request.publish_month,
        'month_sin': month_sin,
        'month_cos': month_cos,
        'price_per_room': price_per_room,
        'bathroom_density': bathroom_density,
        'neighborhood_encoded': request.neighborhood_encoded,
        'poi_parks_density': request.poi_parks_density,
        'poi_schools_density': request.poi_schools_density
    }

    # Create one-hot encoded features for property_type
    property_types = ['PH', 'apartment', 'commercial', 'house', 'land', 'office']
    for prop_type in property_types:
        features_dict[f'property_type_{prop_type}'] = 1 if request.property_type == prop_type else 0

    # Create one-hot encoded features for operation_type
    operation_types = ['rent', 'sale']
    for op_type in operation_types:
        features_dict[f'operation_type_{op_type}'] = 1 if request.operation_type == op_type else 0

    # Create DataFrame and ensure all required features are present
    df = pd.DataFrame([features_dict])

    # Ensure all required features are present, filling missing ones with 0
    for feature in feature_columns:
        if feature not in df.columns:
            df[feature] = 0.0

    # Select only the features used in training
    df = df[feature_columns]

    return df


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Real Estate Price Prediction API",
        "version": "1.0.0",
        "status": "active",
        "model_loaded": model is not None,
        "features_count": len(feature_columns) if feature_columns else 0
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "features_loaded": feature_columns is not None
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_price(request: PropertyRequest):
    """
    Predict property price based on input features.

    Args:
        request: PropertyRequest with property details

    Returns:
        PredictionResponse: Predicted price and metadata
    """
    try:
        # Check if model is loaded
        if model is None or feature_columns is None:
            raise HTTPException(
                status_code=500,
                detail="Model not loaded. Please check server configuration."
            )

        # Prepare features
        features_df = prepare_features(request)

        # Make prediction
        prediction = model.predict(features_df)[0]

        # Ensure prediction is positive
        prediction = max(prediction, 0)

        logger.info(f"Prediction made: ${prediction:,.2f} USD")

        return PredictionResponse(
            price_pred_usd=float(prediction),
            model_version="random_forest_v2",
            features_used=len(feature_columns)
        )

    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error during prediction: {str(e)}"
        )


@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    return {
        "model_type": type(model).__name__,
        "features_count": len(feature_columns) if feature_columns else 0,
        "features": feature_columns if feature_columns else [],
        "model_file": str(MODEL_PATH) if MODEL_PATH else None
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)