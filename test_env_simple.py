#!/usr/bin/env python3
"""
Simple test to check environment variables without external dependencies
"""

import os

def test_env_simple():
    """Test environment variables directly"""
    print("🔍 Simple Environment Variable Test")
    print("=" * 50)

    # Check GROQ_API_KEY
    api_key = os.getenv('GROQ_API_KEY')
    print(f"GROQ_API_KEY in environment: {'✅ Yes' if api_key else '❌ No'}")

    if api_key:
        print(f"API Key starts with: {api_key[:10]}...")
        print(f"API Key length: {len(api_key)}")
        print(f"Valid format (starts with gsk_): {'✅ Yes' if api_key.startswith('gsk_') else '❌ No'}")

        # Try to import groq and test connection
        try:
            from groq import Groq
            print("✅ Groq library available")

            try:
                client = Groq(api_key=api_key)
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[{"role": "user", "content": "Hello, test connection"}],
                    max_tokens=10
                )
                print("✅ Groq API connection successful")
                print(f"Test response: {response.choices[0].message.content.strip()}")

            except Exception as e:
                print(f"❌ Groq API connection failed: {e}")

        except ImportError:
            print("❌ Groq library not installed")

    else:
        print("❌ No GROQ_API_KEY found")
        print("Make sure your .env file contains:")
        print("GROQ_API_KEY=gsk_your_key_here")

    print("\n" + "=" * 50)

if __name__ == "__main__":
    test_env_simple()