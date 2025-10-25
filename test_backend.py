#!/usr/bin/env python3
"""
Test script to verify backend connectivity and model loading.
"""

import requests
import json
import os
import sys

def test_backend_connection():
    """Test if the backend server is running and responding."""
    try:
        # Test health endpoint
        response = requests.get('http://localhost:5000/api/health', timeout=5)
        if response.status_code == 200:
            print("Backend server is running!")
            print(f"Response: {response.json()}")
            return True
        else:
            print(f"Backend responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("Cannot connect to backend server at http://localhost:5000")
        print("   Make sure the Flask server is running with: python app.py")
        return False
    except Exception as e:
        print(f"Error testing backend: {e}")
        return False

def test_model_files():
    """Test if required model files exist."""
    model_path = 'models/best_efficientnet_model.h5'
    if os.path.exists(model_path):
        print(f"Model file found: {model_path}")
        return True
    else:
        print(f"Model file not found: {model_path}")
        print("   You may need to train the model first.")
        return False

def main():
    print("Testing Skin Disease Classification Backend...")
    print("=" * 50)
    
    # Test model files
    model_ok = test_model_files()
    print()
    
    # Test backend connection
    backend_ok = test_backend_connection()
    print()
    
    if backend_ok and model_ok:
        print("All tests passed! Your backend should be working.")
    else:
        print("Some issues detected. See messages above for details.")
        print("\nTroubleshooting steps:")
        print("1. Make sure you're in the project directory")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Start the backend: python app.py")
        print("4. Check if the model file exists in models/ directory")

if __name__ == "__main__":
    main()
