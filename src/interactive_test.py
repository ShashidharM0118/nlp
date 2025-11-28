#!/usr/bin/env python3
"""
Interactive Interface for Sarcasm and Irony Detection
Allows users to input custom sentences and get real-time predictions.
"""

import sys
import os

def print_header():
    """Print the application header."""
    print("\n" + "="*70)
    print("🤖 FIGURATIVE LANGUAGE DETECTION SYSTEM")
    print("   Using Bi-Directional LSTM Neural Network")
    print("="*70)
    print("Detects: Sarcasm | Irony | Impossible Statements | Neutral")
    print("Enter any sentence to analyze for figurative language.")
    print("Type 'quit' or 'exit' to stop.")
    print("Type 'examples' to see sample sentences.")
    print("-"*70)

def print_examples():
    """Print example sentences for testing."""
    print("\n📝 EXAMPLE SENTENCES TO TRY:")
    print("-" * 40)

    examples = [
        ("Oh great, another meeting that could have been an email.", "Irony"),
        ("I absolutely love waking up at 5 AM every morning.", "Irony"),
        ("Thanks for the amazing help with my project.", "Neutral"),
        ("Oh wonderful, it's raining on my day off.", "Irony"),
        ("I just love when my computer crashes before saving.", "Irony"),
        ("What a beautiful sunny day for a picnic.", "Neutral"),
        ("Oh perfect, the WiFi stopped working during the presentation.", "Irony"),
        ("I'm so excited to do my taxes this weekend.", "Sarcasm"),
        ("Thanks for being such a reliable friend.", "Neutral"),
        ("Oh fantastic, I got a parking ticket on my birthday.", "Irony"),
        ("i will fly like a bird tomorrow", "Impossible"),
        ("i can run faster than a cheetah", "Impossible"),
        ("i am the sun in solar system", "Hyperbolic"),
        ("oh sure i am the most important person here", "Sarcasm")
    ]

    for i, (example, category) in enumerate(examples, 1):
        print(f"{i:2d}. {example}")
        print(f"    → Expected: {category}")

    print("\n🎯 DETECTION CATEGORIES:")
    print("   • IRONY: Positive words for negative situations")
    print("   • SARCASM: Mocking or contemptuous statements")
    print("   • IMPOSSIBLE: Physically impossible claims")
    print("   • NEUTRAL: Genuine, literal statements")
    print("-" * 70)

def analyze_sentiment(prediction, confidence):
    """Analyze the prediction result."""
    if prediction == "Ironic":
        if confidence > 0.8:
            return "🎯 HIGHLY IRONIC"
        elif confidence > 0.6:
            return "⚠️  MODERATELY IRONIC"
        else:
            return "🤔 SLIGHTLY IRONIC"
    elif prediction == "Sarcastic":
        if confidence > 0.8:
            return "😏 HIGHLY SARCASTIC"
        elif confidence > 0.6:
            return "😒 MODERATELY SARCASTIC"
        else:
            return "🙄 SLIGHTLY SARCASTIC"
    elif prediction == "Impossible/Hyperbolic":
        if confidence > 0.8:
            return "🚀 HIGHLY IMPOSSIBLE"
        elif confidence > 0.6:
            return "✨ MODERATELY HYPERBOLIC"
        else:
            return "💫 SLIGHTLY EXAGGERATED"
    else:  # Neutral
        if confidence > 0.8:
            return "✅ DEFINITELY NEUTRAL"
        elif confidence > 0.6:
            return "👍 PROBABLY NEUTRAL"
        else:
            return "🤷 POSSIBLY NEUTRAL"

def main():
    """Main interactive loop."""
    try:
        # Import here to handle potential import errors gracefully
        from inference import predict_figurative_language
        print_header()

        while True:
            try:
                # Get user input
                user_input = input("\n🔍 Enter a sentence to analyze: ").strip()

                if not user_input:
                    print("❌ Please enter a sentence.")
                    continue

                # Handle special commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thank you for using the Figurative Language Detection System!")
                    print("   Model: Bi-Directional LSTM | Classes: 4 | Accuracy: ~70%")
                    print("   Detects: Sarcasm, Irony, Impossible statements, Neutral text")
                    break

                if user_input.lower() in ['examples', 'help', 'h', '?']:
                    print_examples()
                    continue

                if user_input.lower() == 'stats':
                    print("\n📊 MODEL STATISTICS:")
                    print("-" * 30)
                    print("• Architecture: Bi-Directional LSTM")
                    print("• Classes: 4 (Neutral, Sarcastic, Ironic, Impossible)")
                    print("• Embedding Dim: 128")
                    print("• LSTM Units: 64 (bidirectional)")
                    print("• Training Samples: ~3,000+")
                    print("• Validation Samples: ~650")
                    print("• Test Samples: ~650")
                    print("• Test Accuracy: ~70%")
                    print("• Training Time: ~60 seconds")
                    print("• Datasets: Tweet Eval (Irony + Sarcasm) + Custom")
                    continue

                # Make prediction
                print(f"\n🔄 Analyzing: \"{user_input}\"")
                print("⏳ Processing...")

                prediction, confidence = predict_figurative_language(user_input)

                # Display results
                sentiment = analyze_sentiment(prediction, confidence)

                print(f"\n🎯 RESULT: {sentiment}")
                print(f"   Prediction: {prediction}")
                print(f"   Confidence: {confidence:.1%}")
                print(f"   Sentence: \"{user_input}\"")

                # Additional insights
                if prediction == "Ironic" and confidence > 0.7:
                    print("💡 This sentence appears to use irony - positive words for negative situations!")
                elif prediction == "Not Ironic" and confidence > 0.7:
                    print("💡 This sentence appears to be genuine - no ironic intent detected.")

                print("-" * 70)

            except KeyboardInterrupt:
                print("\n\n👋 Interrupted by user. Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error processing sentence: {e}")
                print("💡 Try a different sentence or check if the model is trained.")

    except ImportError as e:
        print("❌ ERROR: Cannot import inference module.")
        print(f"   Details: {e}")
        print("\n🔧 TROUBLESHOOTING:")
        print("1. Make sure the model is trained: python src/train.py")
        print("2. Check if all dependencies are installed")
        print("3. Verify model files exist in models/ directory")
        sys.exit(1)
    except Exception as e:
        print(f"❌ ERROR: {e}")
        print("\n🔧 TROUBLESHOOTING:")
        print("1. Run training first: python src/train.py")
        print("2. Check model files: ls models/")
        print("3. Verify TensorFlow installation")
        sys.exit(1)

if __name__ == "__main__":
    main()