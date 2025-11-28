import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

def clean_text(text):
    """
    Clean and preprocess text data.
    - Remove URLs, mentions, hashtags
    - Remove punctuation
    - Convert to lowercase
    - Remove stopwords
    """
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove mentions
    text = re.sub(r'@\w+', '', text)
    # Remove hashtags
    text = re.sub(r'#\w+', '', text)
    # Remove punctuation and numbers
    text = re.sub(r'[^\w\s]', '', text)
    # Convert to lowercase
    text = text.lower()
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 1]
    return ' '.join(tokens)

def preprocess_data(df, text_column='text', label_column='label', max_words=10000, max_len=100):
    """
    Preprocess the dataset for model training.
    Returns padded sequences, labels, and tokenizer.
    """
    print("Cleaning text data...")
    df = df.copy()
    df['clean_text'] = df[text_column].apply(clean_text)

    print("Tokenizing and padding sequences...")
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['clean_text'])
    sequences = tokenizer.texts_to_sequences(df['clean_text'])
    padded_sequences = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    labels = df[label_column].values

    print(f"Vocabulary size: {len(tokenizer.word_index)}")
    print(f"Max sequence length: {max_len}")
    print(f"Shape of padded sequences: {padded_sequences.shape}")

    return padded_sequences, labels, tokenizer