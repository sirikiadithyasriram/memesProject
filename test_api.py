#!/usr/bin/env python3
"""
Election Prediction API - Test Script
Tests all API endpoints to ensure the system is working correctly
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
            RESULTS["errors"].append(f"{endpoint}: {response.text}")
            return False
    except Exception as e:
        print(f"❌ {method} {endpoint} - Connection error: {e}")
        RESULTS["failed"] += 1
        RESULTS["errors"].append(f"{endpoint}: {str(e)}")
        return False


def test_election_endpoints():
    """Test election prediction endpoints"""
    print("\n" + "="*60)
    print("TESTING ELECTION PREDICTION ENDPOINTS")
    print("="*60)
    
    test_endpoint("GET", "/election/predict", expected_status=200)
    test_endpoint("GET", "/election/report", expected_status=200)
    test_endpoint("GET", "/election/sentiment-by-party", expected_status=200)
    test_endpoint("GET", "/election/demographic-analysis", expected_status=200)
    test_endpoint("GET", "/election/language-analysis", expected_status=200)
    test_endpoint("GET", "/election/topics", expected_status=200)


def test_news_endpoints():
    """Test news sentiment endpoints"""
    print("\n" + "="*60)
    print("TESTING NEWS SENTIMENT ENDPOINTS")
    print("="*60)
    
    # Test adding a single article
    sample_article = {
        "title": "Test Article",
        "content": "This is a test article",
        "sentiment": 0.5,
        "topic": "Economy",
        "source": "Test Source",
        "date": datetime.now().isoformat(),
        "party_stance": "Pro-Government"
    }
    
    test_endpoint("POST", "/news/add", sample_article, expected_status=200)
    
    # Test bulk add
    articles = [sample_article, sample_article]
    test_endpoint("POST", "/news/bulk", articles, expected_status=200)
    
    # Test retrieval endpoints
    test_endpoint("GET", "/news/sentiment-by-party", expected_status=200)
    test_endpoint("GET", "/news/topic-sentiment", expected_status=200)
    test_endpoint("GET", "/news/trend", expected_status=200)
    test_endpoint("GET", "/news/source-bias", expected_status=200)


def test_combined_endpoints():
    """Test combined analysis endpoints"""
    print("\n" + "="*60)
    print("TESTING COMBINED ENDPOINTS")
    print("="*60)
    
    test_endpoint("GET", "/election/combined-report", expected_status=200)


def test_health():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("TESTING HEALTH CHECK")
    print("="*60)
    
    test_endpoint("GET", "/health", expected_status=200)


def test_with_detailed_output():
    """Test endpoints and show detailed JSON output"""
    print("\n" + "="*60)
    print("DETAILED OUTPUT SAMPLES")
    print("="*60)
    
    try:
        # Election prediction
        print("\n📊 Election Prediction Response:")
        response = requests.get(f"{API_BASE}/election/predict")
        if response.status_code == 200:
            print(json.dumps(response.json(), indent=2, ensure_ascii=False)[:500] + "...")
        
        # Demographic analysis
        print("\n👥 Demographic Analysis Response (sample):")
        response = requests.get(f"{API_BASE}/election/demographic-analysis")
        if response.status_code == 200:
            data = response.json()
            # Show first demographic group
            first_key = next(iter(data.keys()))
            print(f"  {first_key}: {json.dumps(data[first_key], indent=2)}")
        
        # Topics distribution
        print("\n📌 Topics Distribution Response:")
        response = requests.get(f"{API_BASE}/election/topics")
        if response.status_code == 200:
            print(json.dumps(response.json(), indent=2, ensure_ascii=False)[:400] + "...")
            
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
        for error in RESULTS["errors"]:
            print(f"  - {error}")
    
    if RESULTS["failed"] == 0:
        print("\n🎉 All tests passed! System is ready to use.")
    else:
        print(f"\n⚠️ {RESULTS['failed']} test(s) failed. Check the errors above.")


def main():
    """Run all tests"""
    print("🗳️ " * 30)
    print("ELECTION PREDICTION API - TEST SUITE")
    print("🗳️ " * 30)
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
    test_health()
    test_election_endpoints()
    test_news_endpoints()
    test_combined_endpoints()
    test_with_detailed_output()
    
    # Print summary
    print_summary()


if __name__ == "__main__":
    main()
