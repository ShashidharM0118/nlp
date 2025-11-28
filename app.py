#!/usr/bin/env python3
"""
Flask Web Application for Sarcasm & Irony Detection
Features:
- Text analysis interface for figurative language detection
- Chat interface for interacting with Groq API
- Beautiful UI with real-time results
"""

from flask import Flask, render_template, request, jsonify
import sys
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.insert(0, 'src')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'sarcasm-irony-detection-key'

# Import our modules
try:
    from inference import predict_figurative_language
    from groq_interface import GroqSarcasmDetector
    MODEL_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Model not available - {e}")
    MODEL_AVAILABLE = False

# Initialize Groq detector
groq_detector = GroqSarcasmDetector()

@app.route('/')
def home():
    """Home page with both interfaces."""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_text():
    """Analyze text for figurative language."""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()

        if not text:
            return jsonify({
                'error': 'Please enter some text to analyze'
            }), 400

        if not MODEL_AVAILABLE:
            return jsonify({
                'error': 'Analysis system not available. Please check model files.'
            }), 500

        # Get model prediction
        model_result, model_confidence = predict_figurative_language(text)

        # Map to standard categories
        category_map = {
            'Neutral': 'NEUTRAL',
            'Sarcastic': 'SARCASM',
            'Ironic': 'IRONY',
            'Impossible/Hyperbolic': 'HYPERBOLIC'
        }

        model_category = category_map.get(model_result, model_result)

        # Get Groq analysis if available
        groq_analysis = None
        if groq_detector.is_connected:
            groq_result = groq_detector.analyze_text(text)
            groq_analysis = {
                'category': groq_result.get('classification', 'UNKNOWN'),
                'confidence': groq_result.get('confidence', 0.0),
                'explanation': groq_result.get('explanation', ''),
                'indicators': groq_result.get('indicators', [])
            }

        # Prepare response
        response = {
            'text': text,
            'model': {
                'category': model_category,
                'confidence': float(model_confidence),
                'raw_result': model_result
            },
            'groq': groq_analysis,
            'agreement': groq_analysis and groq_analysis['category'] == model_category
        }

        return jsonify(response)

    except Exception as e:
        print(f"Analysis error: {e}")
        return jsonify({
            'error': f'Analysis failed: {str(e)}'
        }), 500

@app.route('/chat', methods=['POST'])
def chat_with_groq():
    """Chat with Groq API."""
    try:
        data = request.get_json()
        message = data.get('message', '').strip()

        if not message:
            return jsonify({
                'error': 'Please enter a message'
            }), 400

        if not groq_detector.is_connected:
            return jsonify({
                'error': 'Groq API not connected. Please check your API key.'
            }), 500

        # Create a helpful system prompt for chat
        system_prompt = """You are a helpful AI assistant specializing in figurative language analysis.
You can help users understand sarcasm, irony, hyperbole, and other forms of figurative language.
Be friendly, informative, and engaging. If users ask about figurative language, provide clear examples and explanations."""

        try:
            response = groq_detector.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.7,
                max_tokens=500
            )

            bot_response = response.choices[0].message.content.strip()

            return jsonify({
                'response': bot_response,
                'status': 'success'
            })

        except Exception as api_error:
            print(f"Groq API error: {api_error}")
            return jsonify({
                'error': f'API request failed: {str(api_error)}'
            }), 500

    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({
            'error': f'Chat failed: {str(e)}'
        }), 500

@app.route('/status')
def get_status():
    """Get system status."""
    return jsonify({
        'model_available': MODEL_AVAILABLE,
        'groq_connected': groq_detector.is_connected,
        'system_ready': MODEL_AVAILABLE and groq_detector.is_connected
    })

if __name__ == '__main__':
    print("🎭 Starting Sarcasm & Irony Detection Web App...")
    print(f"🤖 Model Available: {MODEL_AVAILABLE}")
    print(f"🔗 Groq API Connected: {groq_detector.is_connected}")
    print("🌐 Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)