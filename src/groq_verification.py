#!/usr/bin/env python3
"""
Cross-verification script using Groq API to validate sarcasm and irony detection.
Compares the trained model's predictions with Groq's analysis.
"""

import os
import sys
import json
from typing import Dict, Tuple
from groq import Groq

# Add src to path for imports
sys.path.append('src')
from inference import predict_figurative_language

class SarcasmIronyVerifier:
    """Cross-verification system using Groq API and trained model."""

    def __init__(self, groq_api_key: str):
        """Initialize with Groq API key."""
        self.client = Groq(api_key=groq_api_key)

        # System prompt for consistent analysis
        self.system_prompt = """
You are an expert linguist specializing in figurative language analysis. Your task is to analyze text for sarcasm, irony, and hyperbolic statements.

CLASSIFICATION RULES:
1. SARCASM: Mocking, contemptuous, or insincere statements that mean the opposite of what they say
2. IRONY: When the intended meaning is opposite to the literal meaning (often situational)
3. HYPERBOLE/HYPERBOLIC: Extreme exaggeration or physically impossible claims
4. NEUTRAL: Literal statements without figurative language

RESPONSE FORMAT: Return ONLY a JSON object with this exact structure:
{
    "classification": "SARCASM|IRONY|HYPERBOLIC|NEUTRAL",
    "confidence": 0.0-1.0,
    "explanation": "Brief explanation of why this classification",
    "key_indicators": ["list", "of", "linguistic", "indicators"]
}

Be precise and consistent in your analysis.
"""

    def analyze_with_groq(self, text: str) -> Dict:
        """Analyze text using Groq API."""
        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",  # Using Llama3 for analysis
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Analyze this text for figurative language: \"{text}\""}
                ],
                temperature=0.1,  # Low temperature for consistency
                max_tokens=300
            )

            # Parse JSON response
            content = response.choices[0].message.content.strip()
            # Remove markdown code blocks if present
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            result = json.loads(content)
            return result

        except Exception as e:
            print(f"Groq API error: {e}")
            return {
                "classification": "ERROR",
                "confidence": 0.0,
                "explanation": f"API Error: {str(e)}",
                "key_indicators": []
            }

    def analyze_with_model(self, text: str) -> Dict:
        """Analyze text using trained model."""
        try:
            prediction, confidence = predict_figurative_language(text)

            # Map model predictions to standard categories
            model_to_standard = {
                'Neutral': 'NEUTRAL',
                'Sarcastic': 'SARCASM',
                'Ironic': 'IRONY',
                'Impossible/Hyperbolic': 'HYPERBOLIC'
            }

            return {
                "classification": model_to_standard.get(prediction, prediction),
                "confidence": confidence,
                "explanation": f"Bi-LSTM model prediction",
                "key_indicators": ["machine_learning", "pattern_recognition"]
            }

        except Exception as e:
            print(f"Model prediction error: {e}")
            return {
                "classification": "ERROR",
                "confidence": 0.0,
                "explanation": f"Model Error: {str(e)}",
                "key_indicators": []
            }

    def cross_verify(self, text: str) -> Dict:
        """Cross-verify text using both Groq and trained model."""
        print(f"\n🔍 ANALYZING: \"{text}\"")
        print("=" * 60)

        # Get analyses from both sources
        groq_result = self.analyze_with_groq(text)
        model_result = self.analyze_with_model(text)

        # Compare results
        agreement = groq_result['classification'] == model_result['classification']

        result = {
            "text": text,
            "groq_analysis": groq_result,
            "model_analysis": model_result,
            "agreement": agreement,
            "consensus_classification": groq_result['classification'] if agreement else "CONFLICTING"
        }

        # Display results
        print(f"🤖 GROQ ANALYSIS: {groq_result['classification']} ({groq_result['confidence']:.1%})")
        print(f"   Explanation: {groq_result['explanation']}")
        print(f"   Indicators: {', '.join(groq_result['key_indicators'])}")

        print(f"\n🧠 MODEL ANALYSIS: {model_result['classification']} ({model_result['confidence']:.1%})")
        print(f"   Explanation: {model_result['explanation']}")

        if agreement:
            print(f"✅ AGREEMENT: Both systems agree on {groq_result['classification']}")
        else:
            print(f"⚠️  CONFLICT: Systems disagree (Groq: {groq_result['classification']}, Model: {model_result['classification']})")

        return result

    def batch_verify(self, texts: list) -> list:
        """Verify multiple texts."""
        results = []
        for text in texts:
            result = self.cross_verify(text)
            results.append(result)
            print("\n" + "-" * 60)

        return results

def main():
    """Main verification function."""
    # Get Groq API key from environment
    groq_api_key = os.getenv('GROQ_API_KEY')
    if not groq_api_key:
        print("❌ Error: GROQ_API_KEY environment variable not set")
        print("Please set it with: export GROQ_API_KEY='your-api-key-here'")
        return

    # Initialize verifier
    verifier = SarcasmIronyVerifier(groq_api_key)

    # Test sentences including the problematic one
    test_sentences = [
        "i am the monster",
        "oh sure i am the most important person here",
        "i will fly like a bird tomorrow",
        "thanks for the amazing help",
        "i can run faster than a cheetah",
        "i am god among men",
        "this is just perfect",
        "i love waiting in line"
    ]

    print("🎭 CROSS-VERIFICATION: Model vs Groq API")
    print("=" * 80)
    print("Testing sarcasm and irony detection accuracy")
    print("=" * 80)

    # Run verification
    results = verifier.batch_verify(test_sentences)

    # Summary
    agreements = sum(1 for r in results if r['agreement'])
    total = len(results)

    print(f"\n📊 SUMMARY:")
    print(f"Total sentences tested: {total}")
    print(f"Agreements: {agreements} ({agreements/total*100:.1f}%)")
    print(f"Conflicts: {total - agreements}")

    if agreements/total >= 0.7:
        print("✅ HIGH AGREEMENT: Model predictions align well with expert analysis")
    elif agreements/total >= 0.5:
        print("⚠️  MODERATE AGREEMENT: Model needs some improvement")
    else:
        print("❌ LOW AGREEMENT: Model needs significant retraining")

if __name__ == "__main__":
    main()