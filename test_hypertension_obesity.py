#!/usr/bin/env python3
"""
Test script to verify hypertension age-based confidence scores and obesity binary output
"""

import requests
import json

# Base URL for the Flask API
BASE_URL = "http://localhost:5000"

def test_hypertension_age_based_confidence():
    """Test hypertension age-based confidence scores"""
    print("Testing Hypertension Age-Based Confidence Scores")
    print("=" * 50)
    
    # Test cases for age-based confidence scores (99%)
    test_cases = [
        {
            "name": "Children (1-12 years) with normal BP",
            "data": {
                "disease": "hypertension",
                "features": {
                    "age": 8,
                    "bp_systolic": 100,
                    "bp_diastolic": 65,
                    "headache": "No",
                    "dizziness": "No",
                    "fatigue": "No",
                    "family_history": "No",
                    "smoking_alcohol": "No",
                    "diet_exercise": "Yes",
                    "other_conditions": "No"
                }
            }
        },
        {
            "name": "Teenagers (13-19 years) with normal BP",
            "data": {
                "disease": "hypertension",
                "features": {
                    "age": 16,
                    "bp_systolic": 115,
                    "bp_diastolic": 75,
                    "headache": "No",
                    "dizziness": "No",
                    "fatigue": "No",
                    "family_history": "No",
                    "smoking_alcohol": "No",
                    "diet_exercise": "Yes",
                    "other_conditions": "No"
                }
            }
        },
        {
            "name": "Adults (20-60 years) with normal BP",
            "data": {
                "disease": "hypertension",
                "features": {
                    "age": 35,
                    "bp_systolic": 125,
                    "bp_diastolic": 80,
                    "headache": "No",
                    "dizziness": "No",
                    "fatigue": "No",
                    "family_history": "No",
                    "smoking_alcohol": "No",
                    "diet_exercise": "Yes",
                    "other_conditions": "No"
                }
            }
        },
        {
            "name": "Older Adults (60+ years) with normal BP",
            "data": {
                "disease": "hypertension",
                "features": {
                    "age": 65,
                    "bp_systolic": 128,
                    "bp_diastolic": 82,
                    "headache": "No",
                    "dizziness": "No",
                    "fatigue": "No",
                    "family_history": "No",
                    "smoking_alcohol": "No",
                    "diet_exercise": "Yes",
                    "other_conditions": "No"
                }
            }
        }
    ]
    
    for case in test_cases:
        print(f"\nTesting: {case['name']}")
        try:
            response = requests.post(f"{BASE_URL}/predict", json=case['data'])
            result = response.json()
            print(f"  Response: {result}")
            
            # Check if confidence score is 99% (0.99)
            if 'probabilities' in result and 'negative' in result['probabilities']:
                negative_prob = result['probabilities']['negative']
                if abs(negative_prob - 0.99) < 0.01:  # Allow small floating point differences
                    print(f"  ✓ PASS: Confidence score is 99% (negative: {negative_prob:.2%})")
                else:
                    print(f"  ✗ FAIL: Expected 99% confidence, got negative: {negative_prob:.2%}")
            else:
                print(f"  ✗ FAIL: Unexpected response format")
        except Exception as e:
            print(f"  ✗ ERROR: {e}")

def test_obesity_binary_output():
    """Test obesity binary output (Negative/Positive only)"""
    print("\n\nTesting Obesity Binary Output")
    print("=" * 30)
    
    # Test case for obesity with minimal data (should show 99% confidence)
    test_data = {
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
    
    print("Testing Obesity with minimal data (should show 99% confidence)")
    try:
        response = requests.post(f"{BASE_URL}/predict", json=test_data)
        result = response.json()
        print(f"  Response: {result}")
        
        # Check if result contains only negative/positive probabilities
        if 'probabilities' in result:
            probs = result['probabilities']
            print(f"  Probabilities: {probs}")
            
            # Should only have negative and positive
            if 'negative' in probs and 'positive' in probs and len(probs) == 2:
                print("  ✓ PASS: Binary output (negative/positive) confirmed")
                
                # Check if confidence score is 99% for minimal data
                negative_prob = probs['negative']
                if abs(negative_prob - 0.99) < 0.01:
                    print(f"  ✓ PASS: Confidence score is 99% (negative: {negative_prob:.2%})")
                else:
                    print(f"  ✗ FAIL: Expected 99% confidence, got negative: {negative_prob:.2%}")
            else:
                print(f"  ✗ FAIL: Expected binary output, got: {list(probs.keys())}")
        else:
            print(f"  ✗ FAIL: Unexpected response format")
    except Exception as e:
        print(f"  ✗ ERROR: {e}")

def test_obesity_with_symptoms():
    """Test obesity with symptoms (should show normal probabilities)"""
    print("\n\nTesting Obesity with Symptoms")
    print("=" * 30)
    
    # Test case for obesity with symptoms
    test_data = {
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
    
    print("Testing Obesity with multiple symptoms")
    try:
        response = requests.post(f"{BASE_URL}/predict", json=test_data)
        result = response.json()
        print(f"  Response: {result}")
        
        # Check if result contains only negative/positive probabilities
        if 'probabilities' in result:
            probs = result['probabilities']
            print(f"  Probabilities: {probs}")
            
            # Should only have negative and positive
            if 'negative' in probs and 'positive' in probs and len(probs) == 2:
                print("  ✓ PASS: Binary output (negative/positive) confirmed")
                
                # Check if probabilities are reasonable
                total_prob = probs['negative'] + probs['positive']
                if abs(total_prob - 1.0) < 0.02:
                    print(f"  ✓ PASS: Probabilities sum to 100% (total: {total_prob:.2%})")
                else:
                    print(f"  ✗ FAIL: Probabilities should sum to 100%, got: {total_prob:.2%}")
            else:
                print(f"  ✗ FAIL: Expected binary output, got: {list(probs.keys())}")
        else:
            print(f"  ✗ FAIL: Unexpected response format")
    except Exception as e:
        print(f"  ✗ ERROR: {e}")

if __name__ == "__main__":
    print("MediPredict API Test Suite")
    print("=========================")
    
    # Test hypertension age-based confidence scores
    test_hypertension_age_based_confidence()
    
    # Test obesity binary output
    test_obesity_binary_output()
    
    # Test obesity with symptoms
    test_obesity_with_symptoms()
    
    print("\n\nTest completed.")