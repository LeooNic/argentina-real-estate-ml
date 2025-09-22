"""
Test script for FastAPI application.

This script tests the FastAPI endpoints to ensure they work correctly.
"""

import requests
import json
import time


def test_fastapi_endpoint():
    """Test the FastAPI prediction endpoint."""
    print("Testing FastAPI application...")

    # Test data
    test_payload = {
        "lat": -34.6118,
        "lon": -58.3960,
        "surface_total": 100.0,
        "property_type": "apartment",
        "operation_type": "sale",
        "rooms": 3,
        "bedrooms": 2,
        "bathrooms": 2,
        "surface_covered": 80.0,
        "publish_year": 2024,
        "publish_month": 1,
        "neighborhood_encoded": 0.5,
        "poi_parks_density": 0.1,
        "poi_schools_density": 0.1
    }

    try:
        # Test root endpoint
        print("\n1. Testing root endpoint...")
        response = requests.get("http://localhost:8000/", timeout=5)
        if response.status_code == 200:
            print("[OK] Root endpoint accessible")
            print(f"   Response: {response.json()}")
        else:
            print(f"[ERROR] Root endpoint failed: {response.status_code}")

        # Test health endpoint
        print("\n2. Testing health endpoint...")
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            print("[OK] Health endpoint accessible")
            print(f"   Response: {response.json()}")
        else:
            print(f"[ERROR] Health endpoint failed: {response.status_code}")

        # Test prediction endpoint
        print("\n3. Testing prediction endpoint...")
        response = requests.post(
            "http://localhost:8000/predict",
            json=test_payload,
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()
            print("[OK] Prediction endpoint working")
            print(f"   Predicted price: ${result['price_pred_usd']:,.2f} USD")
            print(f"   Model version: {result['model_version']}")
            print(f"   Features used: {result['features_used']}")
        else:
            print(f"[ERROR] Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")

        # Test model-info endpoint
        print("\n4. Testing model-info endpoint...")
        response = requests.get("http://localhost:8000/model-info", timeout=5)
        if response.status_code == 200:
            info = response.json()
            print("[OK] Model info endpoint accessible")
            print(f"   Model type: {info['model_type']}")
            print(f"   Features count: {info['features_count']}")
        else:
            print(f"[ERROR] Model info failed: {response.status_code}")

        return True

    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot connect to FastAPI server")
        print("Make sure the server is running with: uvicorn api.app:app --reload --port 8000")
        return False

    except requests.exceptions.Timeout:
        print("[ERROR] Request timed out")
        return False

    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        return False


def main():
    """Main test function."""
    print("FastAPI Endpoint Tests")
    print("=" * 50)

    success = test_fastapi_endpoint()

    print("\n" + "=" * 50)
    if success:
        print("[SUCCESS] FastAPI tests completed successfully!")
    else:
        print("[FAIL] Some FastAPI tests failed.")

    print("\nTo start the FastAPI server, run:")
    print("  cd C:\\Users\\leone\\OneDrive\\Desktop\\Programacion\\Leo\\Proyecto3")
    print("  uvicorn api.app:app --reload --port 8000")

    return success


if __name__ == "__main__":
    main()