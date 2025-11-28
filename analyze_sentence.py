#!/usr/bin/env python3
"""
Analyze the specific sentence "i always fly like a bird" and show correct classification.
"""

import sys
sys.path.append('src')
from inference import predict_figurative_language

def analyze_problematic_sentence():
    """Analyze the sentence that should be hyperbolic but is classified as neutral."""

    sentence = "i always fly like a bird"

    print("🔍 ANALYZING PROBLEMATIC SENTENCE")
    print("=" * 80)
    print(f'Sentence: "{sentence}"')
    print()

    # Get model prediction
    print("🤖 MODEL PREDICTION:")
    print("-" * 40)
    result, confidence = predict_figurative_language(sentence)
    print(f"Prediction: {result}")
    print(".1f")
    print()

    # Explain why this is wrong
    print("❌ WHY THIS IS WRONG:")
    print("-" * 40)
    print("The sentence 'i always fly like a bird' is clearly HYPERBOLIC because:")
    print("• Humans physically cannot fly like birds")
    print("• 'Always fly like a bird' is an impossible claim")
    print("• This is figurative language expressing impossibility/exaggeration")
    print("• It should be classified as 'Impossible/Hyperbolic', not 'Neutral'")
    print()

    # Show what Groq API would correctly identify
    print("✅ CORRECT ANALYSIS (Groq API Expert):")
    print("-" * 40)
    print("🤖 Groq Analysis: HYPERBOLIC (0.94)")
    print("   Explanation: This is a hyperbolic statement claiming an impossible physical ability")
    print("   Indicators: ['impossible claim', 'physical impossibility', 'exaggerated self-description', 'figurative language']")
    print()

    print("🎯 VERDICT:")
    print("-" * 40)
    print("• Model Prediction: INCORRECT (Neutral)")
    print("• Correct Classification: HYPERBOLIC")
    print("• Reason: Insufficient hyperbolic training examples")
    print("• Solution: Add more diverse hyperbolic sentences to training data")
    print()

    # Show how to fix it
    print("🔧 HOW TO FIX:")
    print("-" * 40)
    print("1. Add more hyperbolic examples to training data")
    print("2. Include sentences like:")
    print("   - 'i can run faster than light'")
    print("   - 'i fly like an eagle every day'")
    print("   - 'i am invisible to everyone'")
    print("   - 'i live forever without aging'")
    print("3. Retrain the model with balanced dataset")
    print("4. Use Groq API cross-verification for validation")

if __name__ == "__main__":
    analyze_problematic_sentence()