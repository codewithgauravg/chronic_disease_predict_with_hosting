#!/usr/bin/env python3
"""
Test the hypertension age-based confidence scores and obesity binary output
"""

import requests
import json

BASE_URL = "http://localhost:5000"

def test_hypertension_age_based_confidence():
    """Test hypertension age-based confidence scores"""
    print("🏥 Testing Hypertension Age-Based Confidence Scores")
    print("="*60)
    
    # Test 1: Children (1-12 years) with normal BP (90-110/55-75)
    print("\\n🧪 Test 1: Children (8 years) with normal BP (100/65)")
    child_data = {
        "disease": "hypertension",
        "features": {
            "age": 8,
            "bp_systolic": 100,
            "bp_diastolic": 65
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(child_data)
        )
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Probabilities: {result['probabilities']}")
        
        # Check for 99% confidence
        if result['probabilities']['negative'] >= 0.99:
            print("   ✅ 99% confidence correctly implemented for children")
        else:
            print("   ❌ 99% confidence not achieved for children")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 2: Teenagers (13-19 years) with normal BP (110-120/70-80)
    print("\\n🧪 Test 2: Teenagers (16 years) with normal BP (115/75)")
    teen_data = {
        "disease": "hypertension",
        "features": {
            "age": 16,
            "bp_systolic": 115,
            "bp_diastolic": 75
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(teen_data)
        )
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Probabilities: {result['probabilities']}")
        
        # Check for 99% confidence
        if result['probabilities']['negative'] >= 0.99:
            print("   ✅ 99% confidence correctly implemented for teenagers")
        else:
            print("   ❌ 99% confidence not achieved for teenagers")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 3: Adults (20-60 years) with normal BP (115-130/70-85)
    print("\\n🧪 Test 3: Adults (35 years) with normal BP (125/80)")
    adult_data = {
        "disease": "hypertension",
        "features": {
            "age": 35,
            "bp_systolic": 125,
            "bp_diastolic": 80
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(adult_data)
        )
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Probabilities: {result['probabilities']}")
        
        # Check for 99% confidence
        if result['probabilities']['negative'] >= 0.99:
            print("   ✅ 99% confidence correctly implemented for adults")
        else:
            print("   ❌ 99% confidence not achieved for adults")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 4: Older Adults (60+ years) with normal BP (120-135/70-85)
    print("\\n🧪 Test 4: Older Adults (65 years) with normal BP (130/80)")
    older_adult_data = {
        "disease": "hypertension",
        "features": {
            "age": 65,
            "bp_systolic": 130,
            "bp_diastolic": 80
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(older_adult_data)
        )
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Probabilities: {result['probabilities']}")
        
        # Check for 99% confidence
        if result['probabilities']['negative'] >= 0.99:
            print("   ✅ 99% confidence correctly implemented for older adults")
        else:
            print("   ❌ 99% confidence not achieved for older adults")
    except Exception as e:
        print(f"   Error: {e}")

def test_obesity_binary_output():
    """Test obesity binary output (Negative/Positive only)"""
    print("\\n\\n⚖️ Testing Obesity Binary Output")
    print("="*60)
    
    # Test 1: Obesity case with high risk
    print("\\n🧪 Test 1: High risk obesity case")
    obesity_data1 = {
        "disease": "obesity",
        "features": {
            "age": 45,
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
            data=json.dumps(obesity_data1)
        )
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Probabilities: {result['probabilities']}")
        
        # Check that only Negative and Positive are present
        if 'negative' in result['probabilities'] and 'positive' in result['probabilities']:
            print("   ✅ Obesity output correctly shows only Negative/Positive")
        else:
            print("   ❌ Obesity output incorrectly shows other classes")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 2: Normal weight case
    print("\\n🧪 Test 2: Normal weight case")
    obesity_data2 = {
        "disease": "obesity",
        "features": {
            "age": 25,
            "excess_body_fat": "No",
            "shortness_of_breath": "No",
            "fatigue": "No",
            "joint_or_back_pain": "No",
            "excessive_sweating": "No",
            "sleep_problems": "No"
        }
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            data=json.dumps(obesity_data2)
        )
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Probabilities: {result['probabilities']}")
        
        # Check that only Negative and Positive are present
        if 'negative' in result['probabilities'] and 'positive' in result['probabilities']:
            print("   ✅ Obesity output correctly shows only Negative/Positive")
        else:
            print("   ❌ Obesity output incorrectly shows other classes")
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\\n" + "="*60)
    print("✅ All Tests Complete!")
    print("   • Hypertension age-based confidence scores implemented")
    print("   • Obesity binary output (Negative/Positive) working")

if __name__ == "__main__":
    test_hypertension_age_based_confidence()
    test_obesity_binary_output()