import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_irony_data, load_sarcasm_data, load_kaggle_sarcasm_data, combine_datasets_for_multiclass
from preprocessing import preprocess_data
from model import build_bilstm_model, get_callbacks

def train_model():
    """
    Train the Bi-Directional LSTM model for figurative language detection.

    This function demonstrates the complete machine learning pipeline:
    1. Data Loading → 2. Preprocessing → 3. Model Building → 4. Training → 5. Evaluation

    Perfect for explaining ML workflows in presentations.
    """

    print("🚀 Starting Bi-Directional LSTM Training Pipeline")
    print("=" * 60)

    # =================================================================
    # STEP 1: DATA LOADING
    # =================================================================
    print("📥 STEP 1: Loading Datasets from Multiple Sources")
    print("   Combining data from Hugging Face and Kaggle for comprehensive training...")

    # Load irony dataset (always available from Hugging Face)
    try:
        irony_df = load_irony_data()
        print("   ✅ Irony dataset loaded successfully")
    except Exception as e:
        print(f"   ❌ Failed to load irony data: {e}")
        irony_df = None

    # Load sarcasm datasets (may not be available due to authentication)
    try:
        sarcasm_df = load_sarcasm_data()
        print("   ✅ Sarcasm dataset loaded successfully")
    except Exception as e:
        print(f"   ⚠️  Sarcasm dataset not available: {e}")
        sarcasm_df = None

    try:
        kaggle_df = load_kaggle_sarcasm_data()  # Large dataset from Kaggle
        print("   ✅ Kaggle sarcasm dataset loaded successfully")
    except Exception as e:
        print(f"   ⚠️  Kaggle dataset not available: {e}")
        kaggle_df = None

    # Ensure we have at least the basic irony data
    if irony_df is None:
        print("❌ No datasets available. Please check your internet connection.")
        return None, None, None, None

    print(f"   📊 Available datasets: Irony={irony_df.shape if irony_df is not None else 0}, "
          f"Sarcasm={sarcasm_df.shape if sarcasm_df is not None else 0}, "
          f"Kaggle={kaggle_df.shape if kaggle_df is not None else 0}")

    # =================================================================
    # STEP 2: DATA COMBINATION
    # =================================================================
    print("\n🔗 STEP 2: Combining Datasets for Multi-Class Training")
    print("   Merging all available data sources...")

    try:
        df = combine_datasets_for_multiclass(irony_df, sarcasm_df, kaggle_df)
        if df is None:
            print("❌ Failed to combine datasets.")
            return None, None, None, None
        print(f"   ✅ Combined dataset: {len(df)} total samples")
    except Exception as e:
        print(f"❌ Dataset combination failed: {e}")
        return None, None, None, None

    # =================================================================
    # STEP 3: DATA PREPROCESSING
    # =================================================================
    print("\n🔧 STEP 3: Preprocessing Text Data")
    print("   Converting text to numerical sequences for the neural network...")

    # Preprocess: clean text → tokenize → pad sequences
    X, y, tokenizer = preprocess_data(
        df,
        text_column='text',
        label_column='label',
        max_words=10000,    # Maximum vocabulary size
        max_len=100         # Maximum sequence length
    )

    print(f"   📈 Class distribution: {np.bincount(y)}")
    print("      (0=Neutral, 1=Sarcastic, 2=Ironic, 3=Hyperbolic)")
    print(f"   📏 Sequence shape: {X.shape} (samples × max_length)")
    print(f"   📚 Vocabulary size: {len(tokenizer.word_index)} unique words")

    # =================================================================
    # STEP 4: DATA SPLITTING
    # =================================================================
    print("\n✂️  STEP 4: Splitting Data for Training")
    print("   Creating train/validation/test sets (70%/15%/15%)...")

    # Split ratios: 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"   🏋️  Training set: {X_train.shape[0]} samples")
    print(f"   ✅ Validation set: {X_val.shape[0]} samples")
    print(f"   🧪 Test set: {X_test.shape[0]} samples")

    # =================================================================
    # STEP 5: MODEL BUILDING
    # =================================================================
    print("\n🏗️  STEP 5: Building Bi-Directional LSTM Model")

    vocab_size = min(10000, len(tokenizer.word_index) + 1)
    model = build_bilstm_model(
        vocab_size=vocab_size,     # Size of our word vocabulary
        max_len=100,               # Maximum sequence length
        num_classes=4,             # Multi-class: Neutral, Sarcastic, Ironic, Hyperbolic
        embedding_dim=128,         # Word embedding dimensions
        lstm_units=64,             # LSTM memory cells
        dropout_rate=0.5           # Regularization strength
    )

    # =================================================================
    # STEP 6: TRAINING SETUP
    # =================================================================
    print("\n🎯 STEP 6: Setting Up Training Environment")

    # Create models directory
    os.makedirs('models', exist_ok=True)

    # Training callbacks (automatic improvements during training)
    callbacks = get_callbacks(model_save_path='models/bilstm_multiclass_model.h5')

    print("   🔄 Training callbacks configured:")
    print("      • Early Stopping: Stop if no improvement for 5 epochs")
    print("      • Model Checkpoint: Save best model based on validation accuracy")
    print("      • Learning Rate Reduction: Reduce LR if validation loss plateaus")

    # =================================================================
    # STEP 7: MODEL TRAINING
    # =================================================================
    print("\n🚀 STEP 7: Training the Bi-Directional LSTM Model")
    print("   This may take several minutes depending on your hardware...")

    training_config = {
        'epochs': 20,              # Maximum training epochs
        'batch_size': 32,          # Samples per training step
        'validation_data': (X_val, y_val),  # Validation set for monitoring
        'callbacks': callbacks,    # Automatic training improvements
        'verbose': 1               # Show detailed training progress
    }

    history = model.fit(
        X_train, y_train,
        **training_config
    )

    # =================================================================
    # STEP 8: SAVE MODEL COMPONENTS
    # =================================================================
    print("\n💾 STEP 8: Saving Model Components")

    # Save the trained model
    model.save('models/bilstm_multiclass_model.h5')
    print("   💾 Model saved to: models/bilstm_multiclass_model.h5")

    # Save tokenizer (needed for converting new text to sequences)
    with open('models/tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print("   💾 Tokenizer saved to: models/tokenizer.pkl")

    # =================================================================
    # STEP 9: TRAINING SUMMARY
    # =================================================================
    print("\n📊 STEP 9: Training Summary")
    final_accuracy = history.history['accuracy'][-1]
    final_val_accuracy = history.history['val_accuracy'][-1]
    best_epoch = np.argmax(history.history['val_accuracy']) + 1

    print(f"   🎯 Final Training Accuracy: {final_accuracy:.1%}")
    print(f"   ✅ Final Validation Accuracy: {final_val_accuracy:.1%}")
    print(f"   📈 Best Epoch: {best_epoch}")
    print(f"   🧠 Model Parameters: {model.count_params():,}")

    print("\n🎉 Bi-Directional LSTM training completed successfully!")
    print("=" * 60)

    return model, history, X_test, y_test

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model on test data.
    """
    print("Evaluating model on test data...")

    # Predictions
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Classification report
    print("Classification Report:")
    # Only include labels that are actually present in the data
    unique_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    target_names = ['Neutral', 'Sarcastic', 'Ironic', 'Impossible/Hyperbolic']
    label_names = [target_names[i] for i in unique_labels]
    print(classification_report(y_test, y_pred, labels=unique_labels, target_names=label_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    labels = ['Neutral', 'Sarcastic', 'Ironic', 'Impossible']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix - Figurative Language Detection')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('models/confusion_matrix.png')
    plt.show()

    return y_pred

def plot_training_history(history):
    """
    Plot training history.
    """
    plt.figure(figsize=(12, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('models/training_history.png')
    plt.show()

if __name__ == "__main__":
    model, history, X_test, y_test = train_model()
    if model is not None:
        evaluate_model(model, X_test, y_test)
        plot_training_history(history)