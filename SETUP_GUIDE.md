# 🚀 Setup Guide: Sarcasm & Irony Detection System

## 📋 Prerequisites

- **Python 3.8+** installed
- **Git** for cloning repositories
- **Internet connection** for API calls and dataset downloads

## 🛠️ Step-by-Step Setup

### 1. Clone and Navigate
```bash
git clone <your-repo-url>
cd sarcasm-irony-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

#### **Copy the example file:**
```bash
cp .env.example .env
```

#### **Edit .env file:**
```bash
# Open .env in your editor
code .env  # or use any text editor
```

#### **Get Groq API Key:**
1. Visit: https://console.groq.com/keys
2. Sign up/Login to Groq
3. Create a new API key
4. Copy the key

#### **Update .env file:**
```env
# Replace with your actual Groq API key
GROQ_API_KEY=gsk_your_actual_key_here
```

### 4. Verify Setup

#### **Test the system:**
```bash
python src/test_project.py
```

**Expected output:**
```
============================================================
SARCASM AND IRONY DETECTION PROJECT - SELF TEST
============================================================
Testing data loading...
[PASS] Data loading successful: 2862 samples loaded
Testing text preprocessing...
[PASS] Preprocessing successful
Testing tokenization...
[PASS] Tokenization successful
Testing model creation...
[PASS] Model creation successful
Testing inference interface...
[PASS] Inference interface loaded successfully

============================================================
TEST RESULTS: 5/5 tests passed
[SUCCESS] All components are working correctly!
```

### 5. Run the Web Application

#### **Start the Flask app:**
```bash
python app.py
```

#### **Open in browser:**
```
http://localhost:5000
```

## 🎯 Using the Web Interface

### Text Analysis Tab
1. **Enter text** in the large text area
2. **Click "Analyze Text"**
3. **View results** from both ML model and Groq AI
4. **See confidence scores** and explanations

**Try these examples:**
- `"i always fly like a bird"` → HYPERBOLIC
- `"oh sure i am the most important person here"` → SARCASM
- `"oh great another meeting"` → IRONY
- `"i like pizza"` → NEUTRAL

### AI Chat Tab
1. **Type questions** about figurative language
2. **Get expert answers** from Groq AI
3. **Ask for examples** and explanations

**Try asking:**
- "What is hyperbole?"
- "Give me examples of sarcasm"
- "How does irony work?"

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError"
```bash
pip install -r requirements.txt
```

### Issue: "Groq API not connected"
1. Check your `.env` file has the correct API key
2. Verify the key starts with `gsk_`
3. Test API key at: https://console.groq.com/playground

### Issue: "Model not available"
```bash
# Retrain the model
python src/train.py
```

### Issue: "TensorFlow DLL error" (Windows)
1. Download: https://aka.ms/vs/17/release/vc_redist.x64.exe
2. Install the redistributable
3. Restart your computer

### Issue: Port 5000 already in use
```bash
# Use a different port
python app.py  # Edit app.py to change port
```

## 📊 System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Interface │    │   Flask Backend │    │   AI Analysis   │
│   (HTML/CSS/JS) │◄──►│   (Python)      │◄──►│   (Groq API)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │                        │
                              ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   ML Model      │    │   Expert AI     │
                       │   (Bi-LSTM)     │    │   Analysis      │
                       └─────────────────┘    └─────────────────┘
```

## 🎯 Key Features

### ✅ Text Analysis
- **Real-time processing** of any text input
- **Dual analysis**: ML model + Expert AI
- **Confidence scoring** with visual indicators
- **Detailed explanations** for each classification

### ✅ AI Chat Assistant
- **Interactive conversations** with Groq AI
- **Figurative language expertise**
- **Example generation** and explanations
- **Helpful, engaging responses**

### ✅ Classifications
- **SARCASM**: Mocking, insincere statements
- **IRONY**: Opposite meaning situations
- **HYPERBOLE**: Impossible exaggerations
- **NEUTRAL**: Literal statements

## 🚀 Production Deployment

### Using Docker (Recommended)
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "app.py"]
```

### Using Heroku
```bash
# Set environment variables in Heroku dashboard
heroku config:set GROQ_API_KEY=your_key_here

# Deploy
git push heroku main
```

## 📞 Support

### Common Issues:
1. **API Key Issues**: Double-check your Groq API key
2. **Model Loading**: Ensure model files exist in `models/` directory
3. **Port Conflicts**: Change port in `app.py` if needed

### Getting Help:
- Check the logs in terminal for error messages
- Verify all dependencies are installed
- Test individual components with `python src/test_project.py`

## 🎉 You're All Set!

Your **AI-powered sarcasm and irony detection system** is now ready to use! 🎭🤖

**Quick test:**
1. Run: `python app.py`
2. Open: `http://localhost:5000`
3. Try: `"i always fly like a bird"`
4. Chat: `"What is figurative language?"`

Enjoy exploring the fascinating world of figurative language detection! 🚀