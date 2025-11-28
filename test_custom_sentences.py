#!/usr/bin/env python3
"""
Test the enhanced model with custom sentences for sarcasm and impossible statements.
"""

from src.inference import predict_figurative_language

def test_custom_sentences():
    """Test various custom sentences."""
    test_sentences = [
        "i am the sun in solar system",
        "i will fly like a bird tomorrow",
        "i can run faster than a cheetah",
        "oh sure i am the most important person here",
        "thanks for the amazing help",
        "i can breathe underwater without equipment",
        "i will time travel to the future",
        "i can read minds perfectly",
        "i will become a billionaire overnight",
        "i can jump over skyscrapers"
    ]

    print("🧪 TESTING ENHANCED FIGURATIVE LANGUAGE DETECTOR")
    print("=" * 60)
    print("Testing: Sarcasm, Irony, Impossible statements, Neutral")
    print()

    for sentence in test_sentences:
        result, confidence = predict_figurative_language(sentence)

        # Format output
        print(f"Input: \"{sentence}\"")
        print(f"Prediction: {result} ({confidence:.1%})")

        # Add interpretation
        if result == "Impossible/Hyperbolic":
            print("💫 Detected as physically impossible or exaggerated claim!")
        elif result == "Sarcastic":
            print("😏 Detected as sarcastic/mocking statement!")
        elif result == "Ironic":
            print("🎯 Detected as ironic (positive words, negative meaning)!")
        else:
            print("✅ Detected as neutral/literal statement.")

        print("-" * 60)

if __name__ == "__main__":
    test_custom_sentences()