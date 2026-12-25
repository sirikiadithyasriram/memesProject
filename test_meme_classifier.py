#!/usr/bin/env python3
"""
Meme Classification API - Test Script
Tests all new meme classification endpoints
"""

import requests
import json
from datetime import datetime
from typing import Dict, Any

API_BASE = "http://localhost:5000"
RESULTS = {"passed": 0, "failed": 0, "errors": []}


def test_endpoint(method: str, endpoint: str, data: Dict = None, expected_status: int = 200) -> bool:
    """Test a single API endpoint"""
    url = f"{API_BASE}{endpoint}"
    
    try:
        if method == "GET":
            response = requests.get(url)
        elif method == "POST":
            response = requests.post(url, json=data)
        else:
            return False
        
        status_ok = response.status_code == expected_status
        
        if status_ok:
            print(f"✅ {method} {endpoint} - {response.status_code}")
            RESULTS["passed"] += 1
            return True
        else:
            print(f"❌ {method} {endpoint} - Expected {expected_status}, got {response.status_code}")
            RESULTS["failed"] += 1
            RESULTS["errors"].append(f"{endpoint}: {response.text[:200]}")
            return False
    except Exception as e:
        print(f"❌ {method} {endpoint} - Connection error: {e}")
        RESULTS["failed"] += 1
        RESULTS["errors"].append(f"{endpoint}: {str(e)}")
        return False


def test_meme_classification_endpoints():
    """Test meme classification endpoints"""
    print("\n" + "="*60)
    print("TESTING MEME CLASSIFICATION ENDPOINTS")
    print("="*60)
    
    # Test single meme classification
    tamil_meme = {
        "text": "இந்த அரசு நல்ல வேலை செய்து வருகிறது",
        "image_path": None
    }
    test_endpoint("POST", "/classify/meme", tamil_meme, expected_status=200)
    
    # Test Malayalam meme
    malayalam_meme = {
        "text": "ഈ സർക്കാർ നന്നായി പ്രവർത്തിക്കുന്നു",
        "image_path": None
    }
    test_endpoint("POST", "/classify/meme", malayalam_meme, expected_status=200)
    
    # Test batch classification
    batch_data = {
        "memes": [
            {"text": "இந்த அரசு ", "image_path": None},
            {"text": "எதிர்க்கட்சி நன்றாக உள்ளது", "image_path": None},
        ]
    }
    test_endpoint("POST", "/classify/batch", batch_data, expected_status=200)
    
    # Test get labels
    test_endpoint("GET", "/classify/labels", expected_status=200)
    
    # Test analyze (legacy endpoint, now uses trained model)
    analyze_data = {
        "text": "தமிழ்நாட்டு பொருளாதாரம் வளர்ந்து வருகிறது",
        "lang": "tamil"
    }
    test_endpoint("POST", "/analyze", analyze_data, expected_status=200)


def test_meme_election_integration():
    """Test meme + election prediction integration"""
    print("\n" + "="*60)
    print("TESTING MEME + ELECTION INTEGRATION")
    print("="*60)
    
    meme_data = {
        "text": "இந்த அரசு பொருளாதாரத்தை நன்றாக நிர்வகிக்கிறது",
        "image_path": None
    }
    test_endpoint("POST", "/election/predict-from-meme", meme_data, expected_status=200)


def test_with_detailed_output():
    """Test endpoints and show detailed JSON output"""
    print("\n" + "="*60)
    print("DETAILED OUTPUT SAMPLES")
    print("="*60)
    
    try:
        # Meme classification
        print("\n📝 Meme Classification Response:")
        tamil_meme = {
            "text": "இந்த அரசின் பொருளாதார கொள்கைகள் நல்ல விளைவுகளை கொடுத்து வருகின்றன",
            "image_path": None
        }
        response = requests.post(f"{API_BASE}/classify/meme", json=tamil_meme)
        if response.status_code == 200:
            result = response.json()
            print(json.dumps(result["labels"], indent=2))
            print("\nConfidence Scores:")
            print(json.dumps(result["confidence_scores"], indent=2))
        
        # Classification labels
        print("\n📌 Available Classification Labels:")
        response = requests.get(f"{API_BASE}/classify/labels")
        if response.status_code == 200:
            labels = response.json()
            for dimension, classes in list(labels.items())[:2]:
                print(f"\n{dimension}:")
                print(f"  {', '.join(classes.keys())}")
        
        # Meme + Election prediction
        print("\n🗳️ Meme-based Election Prediction Impact:")
        response = requests.post(f"{API_BASE}/election/predict-from-meme", json=tamil_meme)
        if response.status_code == 200:
            result = response.json()
            print(f"  Current Prediction: {result['current_prediction']}")
            print(f"  Current Probability: {result['current_probability']*100:.1f}%")
            print(f"  Adjusted Probability: {result['adjusted_probability']*100:.1f}%")
            print(f"  Estimated Impact: {result['estimated_impact']:+.3f}")
            
    except Exception as e:
        print(f"Error fetching detailed output: {e}")


def print_summary():
    """Print test summary"""
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    total = RESULTS["passed"] + RESULTS["failed"]
    print(f"\n✅ Passed: {RESULTS['passed']}/{total}")
    print(f"❌ Failed: {RESULTS['failed']}/{total}")
    
    if RESULTS["failed"] > 0:
        print(f"\nErrors:")
        for error in RESULTS["errors"][:5]:  # Show first 5 errors
            print(f"  - {error}")
    
    if RESULTS["failed"] == 0:
        print("\n🎉 All meme classification tests passed!")
    else:
        print(f"\n⚠️ {RESULTS['failed']} test(s) failed. Check the errors above.")


def main():
    """Run all tests"""
    print("📝 " * 30)
    print("MEME CLASSIFICATION API - TEST SUITE")
    print("📝 " * 30)
    print(f"\nTesting API at: {API_BASE}")
    print("Make sure Flask server is running: python app.py")
    
    try:
        # Check if server is running
        response = requests.get(f"{API_BASE}/health", timeout=5)
        print(f"\n✅ Server is running and responding")
    except requests.exceptions.ConnectionError:
        print(f"\n❌ Cannot connect to server at {API_BASE}")
        print("   Start the Flask server with: python app.py")
        return
    except Exception as e:
        print(f"\n❌ Error connecting to server: {e}")
        return
    
    # Run all tests
    test_meme_classification_endpoints()
    test_meme_election_integration()
    test_with_detailed_output()
    
    # Print summary
    print_summary()


if __name__ == "__main__":
    main()
