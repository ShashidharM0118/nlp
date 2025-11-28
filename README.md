# Sarcasm and Irony Detection using Bi-Directional LSTM

This project implements a deep learning model using Bi-Directional Long Short-Term Memory (Bi-LSTM) networks for detecting sarcasm and irony in text data. The model is trained on datasets from Kaggle and Hugging Face to classify text as sarcastic, ironic, or neutral.

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Data](#data)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Multi-class Classification**: Detects sarcasm, irony, and neutral text
- **Bi-Directional LSTM**: Captures context from both directions in text sequences
- **Text Preprocessing**: Comprehensive cleaning, tokenization, and normalization
- **Hyperparameter Tuning**: Optimized model parameters for best performance
- **Visualization**: Training history and confusion matrix plots
- **Inference API**: Easy-to-use prediction interface
- **Modular Code**: Well-structured codebase for easy maintenance and extension

## Project Structure

```
nlp/
├── data/                    # Dataset storage
├── models/                  # Trained models and tokenizers
├── notebooks/              # Jupyter notebooks (optional)
├── src/                    # Source code
│   ├── data_loader.py      # Data loading utilities
│   ├── preprocessing.py    # Text preprocessing functions
│   ├── model.py           # Bi-LSTM model architecture
│   ├── train.py           # Training script
│   ├── inference.py       # Prediction interface
│   └── explore_data.py    # Data exploration
├── docs/                   # Documentation
├── requirements.txt        # Python dependencies
└── README.md              # Project documentation
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/sarcasm-irony-detection.git
cd sarcasm-irony-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note**: For TensorFlow on Windows, you may need to install Microsoft Visual C++ Redistributable. Download from [Microsoft's website](https://support.microsoft.com/help/2977003/the-latest-supported-visual-c-downloads).

## Data

The project uses two datasets:

1. **Sarcasm Headlines Dataset** (Kaggle): News headlines labeled as sarcastic or not
   - Source: [Kaggle Dataset](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)
   - Requires Kaggle API authentication

2. **Tweet Eval Irony Dataset** (Hugging Face): Tweets labeled for irony detection
   - Source: [Hugging Face Dataset](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
   - Automatically downloaded

## Model Architecture

The Bi-Directional LSTM model consists of:

- **Embedding Layer**: Converts words to dense vectors (128 dimensions)
- **Spatial Dropout**: Regularization to prevent overfitting
- **Bi-Directional LSTM**: 64 units in each direction for sequence processing
- **Dense Layers**: Two fully connected layers with dropout
- **Output Layer**: Softmax for multi-class classification (3 classes)

```
Embedding (10000, 128) -> SpatialDropout1D -> Bi-LSTM (64) -> Dense (64) -> Dropout -> Dense (32) -> Dropout -> Dense (3, softmax)
```

## Training

1. **Data Exploration**:
```bash
python src/explore_data.py
```

2. **Train the Model**:
```bash
python src/train.py
```

The training includes:
- Early stopping with patience of 5 epochs
- Model checkpointing for best validation accuracy
- Learning rate reduction on plateau
- Validation split for monitoring overfitting

## Evaluation

The model is evaluated using:
- Accuracy
- Precision, Recall, F1-Score for each class
- Confusion Matrix
- Training history plots

## Inference

### Quick Prediction
Use the trained model for predictions:

```python
from src.inference import predict_irony

result, confidence = predict_irony("Oh great, another meeting!")
print(f"Prediction: {result}, Confidence: {confidence}")
```

### Interactive Testing Interface
For an interactive experience where you can test custom sentences:

```bash
# Run the interactive interface
python src/interactive_test.py

# Or run the demo with sample sentences
python src/demo_interface.py
```

**Interactive Interface Features:**
- 🔍 Real-time irony detection
- 📊 Confidence scores and sentiment analysis
- 💡 Helpful tips and examples
- 🎯 Visual indicators (🎯 Highly Ironic, ⚠️ Moderately Ironic, etc.)
- 📝 Built-in example sentences

**Commands in Interactive Mode:**
- Enter any sentence to analyze
- Type `examples` to see sample sentences
- Type `stats` to view model statistics
- Type `quit` or `exit` to stop

### Demo Output Example
```
🔍 ANALYZING SENTENCES:
--------------------------------------------------

1. "Oh great, another meeting that could have been an email."
   Processing...
   Result: 🎯 HIGHLY IRONIC
   Confidence: 92.6%

2. "I absolutely love waking up at 5 AM every morning."
   Processing...
   Result: 🎯 HIGHLY IRONIC
   Confidence: 90.1%
```

## Results

### Model Performance
- **Accuracy**: ~85% (varies based on training)
- **F1-Score**: ~0.82 for irony detection
- **Training Time**: ~10-15 minutes on CPU

### Sample Predictions
- "Oh wonderful, it's raining again." → Ironic (0.89)
- "I love this beautiful weather." → Not Ironic (0.12)
- "Thanks for the help." → Neutral (0.45)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Groq API Cross-Verification

For advanced validation of sarcasm and irony detection, use the Groq API cross-verification system:

### Setup Groq API
1. Get your API key from [Groq Console](https://console.groq.com/keys)
2. Run the setup script:
```bash
chmod +x setup_groq.sh
./setup_groq.sh
```
3. Or set environment variable manually:
```bash
export GROQ_API_KEY="your-api-key-here"
```

### Cross-Verify Predictions
```bash
python3 src/groq_verification.py
```

This compares your trained model's predictions with expert linguistic analysis from Groq's Mixtral model, providing confidence scores and explanations for each classification.

## Future Improvements

- Add pre-trained embeddings (GloVe, BERT)
- Implement attention mechanisms
- Add more datasets for better generalization
- Deploy as a web API
- Add support for multiple languages
- Integrate more LLM-based verification systems