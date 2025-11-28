"""
Bi-Directional LSTM Model for Sarcasm and Irony Detection

This module implements a clean and explainable Bi-Directional LSTM architecture
designed for natural language processing tasks, specifically for detecting
sarcasm, irony, hyperbole, and neutral statements.

Perfect for presentations and educational purposes.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np


def build_bilstm_model(vocab_size, max_len, num_classes=4, embedding_dim=128, lstm_units=64, dropout_rate=0.5):
    """
    Build a clean Bi-Directional LSTM model for text classification.

    This function creates a neural network that can understand context from both
    directions in text sequences, making it excellent for detecting subtle language
    patterns like sarcasm and irony.

    Architecture Overview:
    1. Embedding Layer: Convert words to dense vectors
    2. Bi-Directional LSTM: Process text in both forward and backward directions
    3. Dense Layers: Learn complex patterns and make final classification

    Args:
        vocab_size (int): Total number of unique words in our vocabulary
        max_len (int): Maximum length of input sequences (in words)
        num_classes (int): Number of output categories (2 for binary, 4 for multi-class)
        embedding_dim (int): Size of word embeddings (how we represent each word)
        lstm_units (int): Number of LSTM memory cells (learning capacity)
        dropout_rate (float): Fraction of neurons to randomly disable during training

    Returns:
        tensorflow.keras.Model: Compiled and ready-to-train model
    """

    # Initialize Sequential model (layers stacked one after another)
    model = Sequential(name='BiDirectional_LSTM_Classifier')

    print("🏗️  Building Bi-Directional LSTM Model...")
    print(f"   📊 Vocabulary Size: {vocab_size} words")
    print(f"   📏 Max Sequence Length: {max_len} words")
    print(f"   🎯 Number of Classes: {num_classes}")
    print(f"   🧠 LSTM Units: {lstm_units}")

    # =================================================================
    # LAYER 1: EMBEDDING LAYER
    # =================================================================
    # Purpose: Convert integer word indices into dense vector representations
    # Why: Words with similar meanings should have similar vector representations
    # Example: "happy" and "joyful" would have similar vectors
    print("   📝 Adding Embedding Layer...")
    model.add(Embedding(
        input_dim=vocab_size,        # Size of our vocabulary
        output_dim=embedding_dim,    # Dimension of each word vector (128)
        input_length=max_len,        # Length of input sequences
        mask_zero=True,              # Ignore padding tokens (0s)
        name='word_embeddings'
    ))

    # =================================================================
    # LAYER 2: SPATIAL DROPOUT (Regularization)
    # =================================================================
    # Purpose: Prevent overfitting by randomly disabling neurons during training
    # Why: Helps the model generalize better to new, unseen data
    print("   🛡️  Adding Spatial Dropout for regularization...")
    model.add(SpatialDropout1D(
        dropout_rate,                # Fraction of neurons to drop
        name='spatial_dropout'
    ))

    # =================================================================
    # LAYER 3: BI-DIRECTIONAL LSTM (The Heart of Our Model)
    # =================================================================
    # Purpose: Process text sequences in both forward and backward directions
    # Why: Understanding context from both directions helps detect sarcasm/irony
    # Example: "Oh great, another meeting" - sarcasm depends on tone + context
    print("   🔄 Adding Bi-Directional LSTM Layer...")
    model.add(Bidirectional(
        LSTM(
            units=lstm_units,              # Number of memory cells
            dropout=dropout_rate,          # Dropout for input connections
            recurrent_dropout=dropout_rate, # Dropout for recurrent connections
            return_sequences=False,        # Return final output only (not sequence)
            name='lstm_layer'
        ),
        name='bidirectional_lstm'
    ))

    # =================================================================
    # LAYER 4-5: DENSE LAYERS (Pattern Learning)
    # =================================================================
    # Purpose: Learn complex patterns and relationships in the LSTM outputs
    # Why: Transform LSTM features into classification decisions
    print("   🧠 Adding Dense Layers for pattern recognition...")

    # First dense layer
    model.add(Dense(
        64,                         # 64 neurons
        activation='relu',           # ReLU activation (good for hidden layers)
        name='dense_64'
    ))
    model.add(Dropout(dropout_rate, name='dropout_64'))

    # Second dense layer
    model.add(Dense(
        32,                         # 32 neurons
        activation='relu',           # ReLU activation
        name='dense_32'
    ))
    model.add(Dropout(dropout_rate, name='dropout_32'))

    # =================================================================
    # LAYER 6: OUTPUT LAYER (Final Classification)
    # =================================================================
    # Purpose: Make the final prediction
    # Binary classification: sarcasm vs not sarcasm
    # Multi-class: sarcasm, irony, hyperbole, neutral
    print("   🎯 Adding Output Layer...")

    if num_classes == 2:
        # Binary Classification (Sarcasm vs Not Sarcasm)
        model.add(Dense(1, activation='sigmoid', name='output_binary'))
        loss = 'binary_crossentropy'
        metrics = ['accuracy']
        print("   🔍 Binary Classification: Sarcasm Detection")
    else:
        # Multi-class Classification (4 categories)
        model.add(Dense(num_classes, activation='softmax', name='output_multiclass'))
        loss = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']
        print("   🔍 Multi-class Classification: Sarcasm, Irony, Hyperbole, Neutral")

    # =================================================================
    # COMPILATION: Prepare Model for Training
    # =================================================================
    print("   ⚙️  Compiling model with Adam optimizer...")

    optimizer = Adam(
        learning_rate=0.001,        # Learning rate (how fast the model learns)
        name='adam_optimizer'
    )

    model.compile(
        optimizer=optimizer,
        loss=loss,                   # Loss function (how we measure errors)
        metrics=metrics              # What to track during training
    )

    print("   ✅ Model built successfully!")
    print(f"   📊 Total parameters: {model.count_params():,}")

    return model

def get_callbacks(model_save_path='models/bilstm_model.h5'):
    """
    Get training callbacks for the model.
    """
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ModelCheckpoint(model_save_path, monitor='val_accuracy', save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    ]
    return callbacks

def load_glove_embeddings(glove_path, word_index, embedding_dim=100):
    """
    Load GloVe embeddings for the embedding layer.
    Note: Requires GloVe file to be downloaded.
    """
    embeddings_index = {}
    try:
        with open(glove_path, encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                coefs = np.asarray(values[1:], dtype='float32')
                embeddings_index[word] = coefs
    except FileNotFoundError:
        print(f"GloVe file not found at {glove_path}. Using random embeddings.")
        return None

    embedding_matrix = np.zeros((len(word_index) + 1, embedding_dim))
    for word, i in word_index.items():
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector

    return embedding_matrix