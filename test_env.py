#!/usr/bin/env python3
"""
Test script to verify environment variable loading
"""

import os
from dotenv import load_dotenv

def test_env_loading():
    """Test if .env file is loaded correctly"""
    print("🔍 Testing Environment Variable Loading")
    print("=" * 50)

    # Load .env file
    load_dotenv()

    # Check if GROQ_API_KEY is loaded
    api_key = os.getenv('GROQ_API_KEY')
    print(f"GROQ_API_KEY loaded: {'✅ Yes' if api_key else '❌ No'}")

    if api_key:
        print(f"API Key starts with: {api_key[:10]}...")
        print(f"API Key length: {len(api_key)}")
        print(f"API Key format valid: {'✅ Yes' if api_key.startswith('gsk_') else '❌ No'}")
    else:
        print("❌ API key not found in environment")

    # Test Groq import and connection
    try:
        from groq import Groq
        print("✅ Groq library imported successfully")

        if api_key:
            try:
                client = Groq(api_key=api_key)
                # Test connection with a simple request
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[{"role": "user", "content": "Hello"}],
                    max_tokens=5
                )
                print("✅ Groq API connection successful")
                print(f"Response: {response.choices[0].message.content}")
            except Exception as e:
                print(f"❌ Groq API connection failed: {e}")
        else:
            print("⚠️  Skipping API test - no key available")

    except ImportError:
        print("❌ Groq library not installed")

    print("\n" + "=" * 50)
    print("ENVIRONMENT TEST COMPLETE")

if __name__ == "__main__":
    test_env_loading()