#!/usr/bin/env python3
"""
Groq API Interface for Sarcasm and Irony Detection.
Uses Groq API as the primary decision maker with model as backup.
"""

import os
import sys
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class GroqSarcasmDetector:
    """Sarcasm and irony detector using Groq API as primary analyzer."""

    def __init__(self, groq_api_key=None):
        """Initialize with Groq API key."""
        self.api_key = groq_api_key or os.getenv('GROQ_API_KEY')
        self.client = None
        self.is_connected = False

        if self.api_key:
            try:
                self.client = Groq(api_key=self.api_key)
                # Test connection
                self.test_connection()
            except Exception as e:
                print(f"❌ Groq API initialization failed: {e}")
                self.is_connected = False
        else:
            print("⚠️  No Groq API key provided. Set GROQ_API_KEY environment variable.")

    def test_connection(self):
        """Test Groq API connection."""
        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=5
            )
            self.is_connected = True
            print("✅ Groq API connected successfully")
            return True
        except Exception as e:
            print(f"❌ Groq API connection failed: {e}")
            self.is_connected = False
            return False

    def analyze_with_groq(self, text: str) -> dict:
        """Analyze text using Groq API."""
        if not self.is_connected:
            return {
                "classification": "ERROR",
                "confidence": 0.0,
                "explanation": "Groq API not connected",
                "key_indicators": []
            }

        system_prompt = """
You are an expert linguist specializing in figurative language analysis. Analyze the given text and classify it as one of:

1. SARCASM: Mocking, contemptuous, or insincere statements that mean the opposite
2. IRONY: When intended meaning is opposite to literal meaning (situational or verbal)
3. HYPERBOLE: Extreme exaggeration or physically impossible claims
4. NEUTRAL: Literal statements without figurative language

IMPORTANT: Be extremely precise. Only classify as HYPERBOLE if the statement is literally impossible for humans.

RESPONSE FORMAT: Return ONLY a JSON object:
{
    "classification": "SARCASM|IRONY|HYPERBOLE|NEUTRAL",
    "confidence": 0.0-1.0,
    "explanation": "Brief explanation (max 50 words)",
    "key_indicators": ["list", "of", "linguistic", "indicators"]
}
"""

        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Analyze this text for figurative language: \"{text}\""}
                ],
                temperature=0.1,  # Low temperature for consistency
                max_tokens=200
            )

            content = response.choices[0].message.content.strip()
            # Remove markdown if present
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            import json
            result = json.loads(content)
            return result

        except Exception as e:
            print(f"❌ Groq API analysis failed: {e}")
            return {
                "classification": "ERROR",
                "confidence": 0.0,
                "explanation": f"API Error: {str(e)}",
                "key_indicators": []
            }

    def analyze_text(self, text: str) -> dict:
        """Analyze text using Groq API as primary, model as backup."""
        print(f"\n🔍 ANALYZING: \"{text}\"")
        print("=" * 80)

        # Primary: Groq API analysis
        groq_result = self.analyze_with_groq(text)

        if groq_result['classification'] != "ERROR":
            print("🤖 GROQ API ANALYSIS (PRIMARY):")
            print("-" * 40)
            print(f"Classification: {groq_result['classification']}")
            print(".1%")
            print(f"Explanation: {groq_result['explanation']}")
            if groq_result['key_indicators']:
                print(f"Key Indicators: {', '.join(groq_result['key_indicators'])}")

            return {
                "text": text,
                "primary_method": "Groq API",
                "classification": groq_result['classification'],
                "confidence": groq_result['confidence'],
                "explanation": groq_result['explanation'],
                "indicators": groq_result['key_indicators']
            }
        else:
            print("⚠️  Groq API failed, falling back to trained model...")
            # Fallback: Use trained model
            try:
                sys.path.append('src')
                from inference import predict_figurative_language

                result, confidence = predict_figurative_language(text)

                # Map to standard categories
                model_to_standard = {
                    'Neutral': 'NEUTRAL',
                    'Sarcastic': 'SARCASM',
                    'Ironic': 'IRONY',
                    'Impossible/Hyperbolic': 'HYPERBOLE'
                }

                classification = model_to_standard.get(result, result)

                print("🧠 MODEL ANALYSIS (FALLBACK):")
                print("-" * 40)
                print(f"Classification: {classification}")
                print(".1%")
                print("Explanation: Bi-Directional LSTM model prediction")

                return {
                    "text": text,
                    "primary_method": "Trained Model (Fallback)",
                    "classification": classification,
                    "confidence": confidence,
                    "explanation": "Bi-Directional LSTM model prediction",
                    "indicators": ["machine_learning", "pattern_recognition"]
                }

            except Exception as e:
                print(f"❌ Both Groq API and model failed: {e}")
                return {
                    "text": text,
                    "primary_method": "ERROR",
                    "classification": "UNKNOWN",
                    "confidence": 0.0,
                    "explanation": "Analysis failed",
                    "indicators": []
                }

def interactive_groq_analysis():
    """Interactive interface for Groq-powered analysis."""
    print("🎭 GROQ API SARCASM & IRONY DETECTOR")
    print("=" * 80)
    print("This interface uses Groq API as the primary analyzer.")
    print("Expert linguistic analysis with AI-powered decision making.")
    print("=" * 80)

    # Initialize detector
    detector = GroqSarcasmDetector()

    # Show connection status
    print(f"\n🔗 Groq API Status: {'✅ Connected' if detector.is_connected else '❌ Not Connected'}")

    if not detector.is_connected:
        print("\nTo enable Groq API:")
        print("1. Get API key from: https://console.groq.com/keys")
        print("2. Set environment: export GROQ_API_KEY='your-key'")
        print("3. Or run: ./setup_groq.sh")
        print("\nContinuing with model fallback...")

    # Interactive loop
    while True:
        print("\n" + "=" * 80)
        print("Enter text to analyze (or 'quit' to exit):")
        text = input("> ").strip()

        if text.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break

        if not text:
            print("⚠️  Please enter some text to analyze.")
            continue

        # Analyze text
        result = detector.analyze_text(text)

        # Display final result
        print("\n🎯 FINAL RESULT:")
        print("-" * 40)
        print(f"Text: \"{result['text']}\"")
        print(f"Method: {result['primary_method']}")
        print(f"Classification: {result['classification']}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Explanation: {result['explanation']}")

        if result['indicators']:
            print(f"Key Indicators: {', '.join(result['indicators'])}")

        # Add interpretation
        if result['classification'] == 'HYPERBOLIC':
            print("💫 This is a hyperbolic statement - literally impossible!")
        elif result['classification'] == 'SARCASM':
            print("😏 This is sarcastic - opposite of literal meaning!")
        elif result['classification'] == 'IRONY':
            print("🎯 This is ironic - situational or verbal irony!")
        elif result['classification'] == 'NEUTRAL':
            print("✅ This is a neutral/literal statement!")

if __name__ == "__main__":
    interactive_groq_analysis()