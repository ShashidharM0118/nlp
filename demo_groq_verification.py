#!/usr/bin/env python3
"""
Demo script showing how Groq API cross-verification works.
This demonstrates the expected output format.
"""

import os
import sys

def demo_verification():
    """Demo of the cross-verification system."""

    print("🎭 GROQ API CROSS-VERIFICATION DEMO")
    print("=" * 80)
    print("This demo shows how the system compares ML model predictions with")
    print("expert linguistic analysis from Groq's Mixtral model.")
    print("=" * 80)

    # Check if API key is set
    groq_api_key = os.getenv('GROQ_API_KEY')
    if not groq_api_key:
        print("\n❌ GROQ_API_KEY environment variable not set!")
        print("\nTo set it up:")
        print("1. Get your API key from: https://console.groq.com/keys")
        print("2. Run: export GROQ_API_KEY='your-api-key-here'")
        print("3. Or use the setup script: ./setup_groq.sh")
        print("\nOnce set up, run: python3 src/groq_verification.py")
        return

    print(f"✅ Groq API key found (length: {len(groq_api_key)})")
    print("\n🚀 Running full cross-verification...")

    # Import and run the actual verification
    try:
        from src.groq_verification import main
        main()
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Runtime error: {e}")

def show_expected_output():
    """Show what the output should look like."""
    print("\n📋 EXPECTED OUTPUT FORMAT:")
    print("=" * 80)

    sample_output = """
🔍 ANALYZING: "i am the monster"
============================================================

🤖 GROQ ANALYSIS: HYPERBOLIC (0.89)
   Explanation: This is a hyperbolic self-description claiming extreme status
   Indicators: self-aggrandizement, impossible claim, extreme language

🧠 MODEL ANALYSIS: HYPERBOLIC (0.76)
   Explanation: Bi-LSTM model prediction

✅ AGREEMENT: Both systems agree on HYPERBOLIC

------------------------------------------------------------

🔍 ANALYZING: "oh sure i am the most important person here"
============================================================

🤖 GROQ ANALYSIS: SARCASM (0.92)
   Explanation: Sarcastic response using obvious exaggeration
   Indicators: obvious lie, mocking tone, situational irony

🧠 MODEL ANALYSIS: SARCASM (0.68)
   Explanation: Bi-LSTM model prediction

✅ AGREEMENT: Both systems agree on SARCASM

------------------------------------------------------------

📊 SUMMARY:
Total sentences tested: 8
Agreements: 7 (87.5%)
Conflicts: 1

✅ HIGH AGREEMENT: Model predictions align well with expert analysis
"""

    print(sample_output)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--expected":
        show_expected_output()
    else:
        demo_verification()