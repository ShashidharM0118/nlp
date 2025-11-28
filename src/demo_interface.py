#!/usr/bin/env python3
"""
Demo of the Interactive Sarcasm & Irony Detection Interface
Shows how the interface works with sample inputs.
"""

def demo_predictions():
    """Demonstrate predictions on sample sentences."""
    try:
        from inference import predict_irony

        print("\n" + "="*70)
        print("🎭 SARCASM & IRONY DETECTION - INTERACTIVE DEMO")
        print("="*70)
        print("Testing the Bi-Directional LSTM model with custom sentences...")
        print()

        # Test sentences
        test_sentences = [
            "Oh great, another meeting that could have been an email.",
            "I absolutely love waking up at 5 AM every morning.",
            "Thanks for the amazing help with my project.",
            "Oh wonderful, it's raining on my day off.",
            "I just love when my computer crashes before saving.",
            "What a beautiful sunny day for a picnic.",
            "Oh perfect, the WiFi stopped working during the presentation.",
            "I'm so excited to do my taxes this weekend.",
            "Thanks for being such a reliable friend.",
            "Oh fantastic, I got a parking ticket on my birthday."
        ]

        print("🔍 ANALYZING SENTENCES:")
        print("-" * 50)

        for i, sentence in enumerate(test_sentences, 1):
            print(f"\n{i}. \"{sentence}\"")
            print("   Processing...")

            prediction, confidence = predict_irony(sentence)

            # Determine sentiment level
            if prediction == "Ironic":
                if confidence > 0.8:
                    sentiment = "🎯 HIGHLY IRONIC"
                elif confidence > 0.6:
                    sentiment = "⚠️  MODERATELY IRONIC"
                else:
                    sentiment = "🤔 SLIGHTLY IRONIC"
            else:
                if confidence > 0.8:
                    sentiment = "✅ NOT IRONIC"
                elif confidence > 0.6:
                    sentiment = "👍 PROBABLY NOT IRONIC"
                else:
                    sentiment = "🤷 POSSIBLY NOT IRONIC"

            print(f"   Result: {sentiment}")
            print(f"   Confidence: {confidence:.1%}")
        print("\n" + "="*70)
        print("✅ DEMO COMPLETED SUCCESSFULLY!")
        print("💡 The interactive interface allows real-time testing.")
        print("   Run: python src/interactive_test.py")
        print("   Then enter your own sentences to test!")
        print("="*70)

    except Exception as e:
        print(f"❌ ERROR: {e}")
        print("\n🔧 Make sure the model is trained first:")
        print("   wsl python3 /mnt/e/projects/nlp/src/train.py")

if __name__ == "__main__":
    demo_predictions()