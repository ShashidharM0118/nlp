import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocessing import clean_text

def load_model_and_tokenizer(model_path='models/bilstm_multiclass_model.h5', tokenizer_path='models/tokenizer.pkl'):
    """
    Load the trained model and tokenizer.
    """
    try:
        model = load_model(model_path)
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        return model, tokenizer
    except FileNotFoundError as e:
        print(f"Error loading model or tokenizer: {e}")
        return None, None

def predict_figurative_language(text, model=None, tokenizer=None, max_len=100):
    """
    Predict the type of figurative language in the given text.

    Args:
        text (str): Input text
        model: Trained model (if None, loads from file)
        tokenizer: Tokenizer (if None, loads from file)
        max_len (int): Maximum sequence length

    Returns:
        str: Prediction category
        float: Confidence score
    """
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer()
        if model is None:
            return "Model not found", 0.0

    # Preprocess text
    cleaned_text = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(sequence, maxlen=max_len, padding='post', truncating='post')

    # Predict
    predictions = model.predict(padded_sequence, verbose=0)[0]

    # Get the class with highest probability
    class_idx = np.argmax(predictions)
    confidence = float(predictions[class_idx])

    # Map class index to label
    class_labels = {
        0: 'Neutral',
        1: 'Sarcastic',
        2: 'Ironic',
        3: 'Impossible/Hyperbolic'
    }

    prediction = class_labels.get(class_idx, 'Unknown')

    return prediction, confidence

# Keep the old function for backward compatibility
def predict_irony(text, model=None, tokenizer=None, max_len=100):
    """
    Legacy function for binary irony detection.
    """
    result, confidence = predict_figurative_language(text, model, tokenizer, max_len)
    if result == 'Ironic':
        return 'Ironic', confidence
    else:
        return 'Not Ironic', 1 - confidence

def predict_batch(texts, model=None, tokenizer=None, max_len=100):
    """
    Predict for a batch of texts.
    """
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer()
        if model is None:
            return []

    predictions = []
    for text in texts:
        pred, prob = predict_irony(text, model, tokenizer, max_len)
        predictions.append((pred, prob))

    return predictions

if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "Oh great, another meeting that could have been an email.",
        "I love waking up early on weekends.",
        "The weather is beautiful today."
    ]

    print("Irony Detection Demo:")
    print("=" * 50)

    for text in sample_texts:
        prediction, confidence = predict_irony(text)
        print(f"Text: {text}")
        print(f"Prediction: {prediction} (Confidence: {confidence:.3f})")
        print("-" * 50)