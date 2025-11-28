from data_loader import load_sarcasm_data, load_irony_data, combine_datasets
import pandas as pd

def explore_data():
    """
    Load and explore the datasets for sarcasm and irony detection.
    """
    print("Loading irony data...")
    irony_df = load_irony_data()

    # For now, skip sarcasm data loading due to Kaggle authentication
    print("Note: Skipping sarcasm data loading (requires Kaggle authentication)")
    sarcasm_df = None

    print("Using irony dataset only for demonstration...")
    combined_df = irony_df.copy() if irony_df is not None else None
    if combined_df is not None:
        combined_df['label'] = combined_df['label'].map({'not_ironic': 0, 'ironic': 1})

    if combined_df is not None:
        print("\n=== Combined Dataset Exploration ===")
        print(f"Total samples: {len(combined_df)}")
        print(f"Columns: {list(combined_df.columns)}")

        print("\nFirst 5 samples:")
        print(combined_df.head())

        print("\nLabel distribution:")
        print(combined_df['label'].value_counts())
        print(combined_df['label'].value_counts(normalize=True))

        print("\nText length statistics:")
        combined_df['text_length'] = combined_df['text'].str.len()
        print(combined_df['text_length'].describe())

        print("\nSample texts by label:")
        for label in combined_df['label'].unique():
            print(f"\nLabel {label}:")
            samples = combined_df[combined_df['label'] == label]['text'].head(3)
            for sample in samples:
                print(f"  - {sample}")

if __name__ == "__main__":
    explore_data()