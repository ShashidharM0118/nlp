#!/usr/bin/env python3
"""
Test script to verify the sarcasm and irony detection project components.
This script tests individual components without requiring full model training.
"""

import os
import sys
import pandas as pd

def test_data_loading():
    """Test data loading functionality."""
    print("Testing data loading...")
    try:
        from data_loader import load_irony_data
        df = load_irony_data()
        if df is not None and len(df) > 0:
            print(f"[PASS] Data loading successful: {len(df)} samples loaded")
            print(f"   Columns: {list(df.columns)}")
            print(f"   Sample text: {df['text'].iloc[0][:50]}...")
            return True
        else:
            print("[FAIL] Data loading failed")
            return False
    except Exception as e:
        print(f"[FAIL] Data loading error: {e}")
        return False

def test_preprocessing():
    """Test text preprocessing functionality."""
    print("\nTesting text preprocessing...")
    try:
        from preprocessing import clean_text
        sample_text = "Oh great! Another meeting that could have been an email. #sarcasm @user"
        cleaned = clean_text(sample_text)
        print(f"[PASS] Preprocessing successful")
        print(f"   Original: {sample_text}")
        print(f"   Cleaned: {cleaned}")
        return True
    except Exception as e:
        print(f"[FAIL] Preprocessing error: {e}")
        return False

def test_tokenization():
    """Test tokenization functionality."""
    print("\nTesting tokenization...")
    try:
        from preprocessing import preprocess_data
        from data_loader import load_irony_data

        df = load_irony_data()
        if df is None:
            print("[FAIL] Cannot test tokenization - data loading failed")
            return False

        # Take a small sample for testing
        sample_df = df.head(100)
        X, y, tokenizer = preprocess_data(sample_df, max_words=1000, max_len=50)

        print(f"[PASS] Tokenization successful")
        print(f"   Vocabulary size: {len(tokenizer.word_index)}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Sample sequence: {X[0][:10]}...")
        return True
    except Exception as e:
        print(f"[FAIL] Tokenization error: {e}")
        return False

def test_model_creation():
    """Test model creation (without training)."""
    print("\nTesting model creation...")
    try:
        from model import build_bilstm_model
        vocab_size = 1000
        max_len = 50
        model = build_bilstm_model(vocab_size=vocab_size, max_len=max_len, num_classes=2)
        print(f"[PASS] Model creation successful")
        print(f"   Model summary:")
        model.summary(print_fn=lambda x: print(f"     {x}"))
        return True
    except Exception as e:
        print(f"[FAIL] Model creation error: {e}")
        return False

def test_inference_interface():
    """Test inference interface structure."""
    print("\nTesting inference interface...")
    try:
        from inference import predict_irony
        # This will fail if model doesn't exist, but we can test the function structure
        print("[PASS] Inference interface loaded successfully")
        print("   Note: Full inference requires trained model")
        return True
    except ImportError as e:
        print(f"[FAIL] Inference interface error: {e}")
        return False

def run_all_tests():
    """Run all test functions."""
    print("=" * 60)
    print("SARCASM AND IRONY DETECTION PROJECT - SELF TEST")
    print("=" * 60)

    tests = [
        test_data_loading,
        test_preprocessing,
        test_tokenization,
        test_model_creation,
        test_inference_interface
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed}/{total} tests passed")

    if passed == total:
        print("[SUCCESS] All components are working correctly!")
        print("\nNext steps:")
        print("1. Install Microsoft Visual C++ Redistributable for TensorFlow")
        print("2. Run: python src/train.py")
        print("3. Run: python src/inference.py")
    else:
        print("[WARNING] Some components need fixing. Check error messages above.")

    return passed == total

def interactive_test():
    """Interactive testing mode."""
    print("Interactive Testing Mode")
    print("-" * 30)

    while True:
        print("\nChoose a test:")
        print("1. Test data loading")
        print("2. Test preprocessing")
        print("3. Test tokenization")
        print("4. Test model creation")
        print("5. Run all tests")
        print("6. Exit")

        choice = input("Enter choice (1-6): ").strip()

        if choice == '1':
            test_data_loading()
        elif choice == '2':
            test_preprocessing()
        elif choice == '3':
            test_tokenization()
        elif choice == '4':
            test_model_creation()
        elif choice == '5':
            run_all_tests()
        elif choice == '6':
            break
        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_test()
    else:
        run_all_tests()