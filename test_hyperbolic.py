#!/usr/bin/env python3
"""
Test the enhanced model with hyperbolic statements like "i am the monster".
"""

import sys
sys.path.append('src')
from inference import predict_figurative_language

def test_hyperbolic_detection():
    """Test hyperbolic statement detection."""
    test_sentences = [
        'i am the monster',
        'i will fly like a bird tomorrow',
        'oh sure i am the most important person here',
        'thanks for the amazing help',
        'i can run faster than a cheetah',
        'i am god among men',
        'i am the center of the universe',
        'i am unbeatable in everything'
    ]

    print('🧪 TESTING ENHANCED MODEL WITH HYPERBOLIC DETECTION')
    print('=' * 60)

    for sentence in test_sentences:
        result, confidence = predict_figurative_language(sentence)
        print(f'Input: "{sentence}"')
        print(f'Prediction: {result} ({confidence:.1%})')

        # Add interpretation
        if result == 'Impossible/Hyperbolic':
            print('💫 CORRECTLY DETECTED AS HYPERBOLIC!')
        elif result == 'Sarcastic':
            print('😏 Detected as sarcastic')
        elif result == 'Ironic':
            print('🎯 Detected as ironic')
        else:
            print('✅ Detected as neutral')

        print('-' * 60)

if __name__ == "__main__":
    test_hyperbolic_detection()