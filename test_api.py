#!/usr/bin/env python3
"""
Test script for MediPredict AI API
This demonstrates the correct usage of the prediction API
"""

import requests
import json

# API base URL (change this to your deployed URL for production)
BASE_URL = "http://localhost:5000"

def test_api_connection():
    """Test basic API connection"""
    try:
        response = requests.get(f"{BASE_URL}/health")
        print("✅ Health check:", response.json())
        return True
    except Exception as e:
        print("❌ Health check failed:", str(e))
        return False

def test_get_models():
    """Test models endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/models")
        print("✅ Models check:", response.json())
        return True
    except Exception as e:
        print("❌ Models check failed:", str(e))
        return False

def test_prediction_diabetes():
    """Test diabetes prediction"""
    data = {
        "disease": "diabetes",
        "features": {
            "age": 45,
            "gender": "Male",
            "polyuria": "Yes",
            "polydipsia": "Yes",
            "sudden_weight_loss": "No",
            "fatigue": "Yes",
            "polyphagia": "No",
            "visual_blurring": "Yes",
            "delayed_healing": "No",
            "fruity_breath": "No",
            "tingling": "No",
            "acanthosis": "No",
            "family_history": "Yes",
            "hypertension": "No",
            "obesity": "Yes",
            "reproductive_issue": "No"
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(data)
        )
        print("✅ Diabetes prediction:", response.json())
        return True
    except Exception as e:
        print("❌ Diabetes prediction failed:", str(e))
        return False

def test_prediction_hypertension():
    """Test hypertension prediction"""
    data = {
        "disease": "hypertension",
        "features": {
            "age": 55,
            "bp_systolic": 140,
            "bp_diastolic": 90,
            "headache": "Yes",
            "dizziness": "Yes",
            "fatigue": "No",
            "family_history": "Yes",
            "smoking_alcohol": "Yes",
            "diet_exercise": "No",
            "other_conditions": "No"
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(data)
        )
        print("✅ Hypertension prediction:", response.json())
        return True
    except Exception as e:
        print("❌ Hypertension prediction failed:", str(e))
        return False

def test_prediction_obesity():
    """Test obesity prediction"""
    data = {
        "disease": "obesity",
        "features": {
            "age": 40,
            "excess_body_fat": "Yes",
            "shortness_of_breath": "Yes",
            "fatigue": "Yes",
            "joint_or_back_pain": "Yes",
            "excessive_sweating": "Yes",
            "sleep_problems": "Yes"
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(data)
        )
        print("✅ Obesity prediction:", response.json())
        return True
    except Exception as e:
        print("❌ Obesity prediction failed:", str(e))
        return False

def test_debug_endpoint():
    """Test the debug endpoint"""
    test_data = {"test": "data"}
    
    try:
        response = requests.post(
            f"{BASE_URL}/test",
            headers={"Content-Type": "application/json"},
            data=json.dumps(test_data)
        )
        print("✅ Debug endpoint:", response.json())
        return True
    except Exception as e:
        print("❌ Debug endpoint failed:", str(e))
        return False

if __name__ == "__main__":
    print("🏥 MediPredict AI - API Test Suite")
    print("=" * 50)
    
    # Run all tests
    tests = [
        ("API Connection", test_api_connection),
        ("Models Endpoint", test_get_models),
        ("Debug Endpoint", test_debug_endpoint),
        ("Diabetes Prediction", test_prediction_diabetes),
        ("Hypertension Prediction", test_prediction_hypertension),
        ("Obesity Prediction", test_prediction_obesity),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🧪 Testing {test_name}...")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"✅ Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! API is working correctly.")
    else:
        print("⚠️ Some tests failed. Check the error messages above.")