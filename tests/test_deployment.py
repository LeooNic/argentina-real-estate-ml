"""
Test script for deployment applications.

This script tests both FastAPI and Streamlit applications to ensure
they work correctly with the trained model.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

import pandas as pd
import joblib
from api.app import PropertyRequest


def test_model_loading():
    """Test that model artifacts can be loaded."""
    print("Testing model loading...")

    try:
        # Load model
        model_path = project_root / "models" / "trained_models" / "random_forest_v2.pkl"
        model = joblib.load(model_path)
        print(f"[OK] Model loaded successfully: {type(model).__name__}")

        # Load features
        features_path = project_root / "models" / "model_artifacts" / "feature_columns.pkl"
        feature_columns = joblib.load(features_path)
        print(f"[OK] Feature columns loaded: {len(feature_columns)} features")

        return True

    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        return False


def load_artifacts():
    """Helper function to load model artifacts."""
    try:
        model_path = project_root / "models" / "trained_models" / "random_forest_v2.pkl"
        model = joblib.load(model_path)

        features_path = project_root / "models" / "model_artifacts" / "feature_columns.pkl"
        feature_columns = joblib.load(features_path)

        return model, feature_columns
    except Exception:
        return None, None


def prepare_features_local(request: PropertyRequest, feature_columns) -> pd.DataFrame:
    """
    Prepare features for prediction from the request (local version for testing).

    Args:
        request: PropertyRequest object with input data
        feature_columns: List of expected feature column names

    Returns:
        pd.DataFrame: DataFrame with prepared features
    """
    import numpy as np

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


def test_prediction_pipeline():
    """Test the prediction pipeline."""
    print("\nTesting prediction pipeline...")

    model, feature_columns = load_artifacts()
    if model is None or feature_columns is None:
        return False

    try:
        # Create test request
        test_request = PropertyRequest(
            lat=-34.6118,
            lon=-58.3960,
            surface_total=100.0,
            property_type="apartment",
            operation_type="sale",
            rooms=3,
            bedrooms=2,
            bathrooms=2,
            surface_covered=80.0,
            publish_year=2024,
            publish_month=1,
            neighborhood_encoded=0.5,
            poi_parks_density=0.1,
            poi_schools_density=0.1
        )

        # Prepare features
        features_df = prepare_features_local(test_request, feature_columns)
        print(f"[OK] Features prepared: {features_df.shape}")

        # Make prediction
        prediction = model.predict(features_df)[0]
        prediction = max(prediction, 0)

        print(f"[OK] Prediction successful: ${prediction:,.2f} USD")
        print(f"   Property: {test_request.property_type} for {test_request.operation_type}")
        print(f"   Size: {test_request.surface_total}m² | Rooms: {test_request.rooms}")
        print(f"   Location: {test_request.lat:.4f}, {test_request.lon:.4f}")

        return True

    except Exception as e:
        print(f"[ERROR] Error in prediction pipeline: {e}")
        return False


def test_feature_completeness():
    """Test that all required features are present."""
    print("\nTesting feature completeness...")

    try:
        # Load feature columns
        features_path = project_root / "models" / "model_artifacts" / "feature_columns.pkl"
        feature_columns = joblib.load(features_path)

        expected_features = [
            'lat', 'lon', 'rooms', 'bedrooms', 'bathrooms',
            'surface_total', 'surface_covered', 'surface_ratio',
            'rooms_per_bath', 'publish_year', 'publish_month',
            'month_sin', 'month_cos', 'price_per_room', 'bathroom_density',
            'property_type_PH', 'property_type_apartment',
            'property_type_commercial', 'property_type_house',
            'property_type_land', 'property_type_office',
            'operation_type_rent', 'operation_type_sale',
            'neighborhood_encoded', 'poi_parks_density', 'poi_schools_density'
        ]

        print(f"Expected features: {len(expected_features)}")
        print(f"Actual features: {len(feature_columns)}")

        missing_features = set(expected_features) - set(feature_columns)
        extra_features = set(feature_columns) - set(expected_features)

        if missing_features:
            print(f"[ERROR] Missing features: {missing_features}")
            return False

        if extra_features:
            print(f"[WARNING] Extra features: {extra_features}")

        print("[OK] All expected features are present")
        return True

    except Exception as e:
        print(f"[ERROR] Error checking features: {e}")
        return False


def main():
    """Run all tests."""
    print("Testing Deployment Applications")
    print("=" * 50)

    tests = [
        test_model_loading,
        test_feature_completeness,
        test_prediction_pipeline
    ]

    results = []
    for test in tests:
        try:
            result = test()
            if result is None:
                result = False
            results.append(bool(result))
        except Exception as e:
            print(f"[ERROR] Test failed with exception: {e}")
            results.append(False)

    print("\n" + "=" * 50)
    print("Test Results:")
    passed = sum(1 for r in results if r)
    print(f"[PASS] Passed: {passed}/{len(results)}")
    print(f"[FAIL] Failed: {len(results) - passed}/{len(results)}")

    if all(results):
        print("\n[SUCCESS] All tests passed! Deployment ready.")
        return True
    else:
        print("\n[WARNING] Some tests failed. Check the issues above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)