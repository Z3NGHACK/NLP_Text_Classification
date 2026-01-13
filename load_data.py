import pandas as pd

import os

def load_data():
    """Load IMDb dataset and split into positive/negative lists"""
    print("\n" + "="*70)
    print("Loading Real IMDb Data")
    print("="*70)
    
    df = pd.read_csv('IMDB Dataset.csv')
    print(f"Loaded {len(df)} reviews from IMDB Dataset.csv")
    
    # Map sentiment to 1/0
    df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    
    positive_reviews = df[df['label'] == 1]['review'].tolist()
    negative_reviews = df[df['label'] == 0]['review'].tolist()
    
    print(f"Positive reviews: {len(positive_reviews):,}")
    print(f"Negative reviews: {len(negative_reviews):,}")
    
    # You still need word lists → keep loading them (or use better ones later)
        
    with open('positive-words.txt', 'r', encoding='latin-1') as f:
        positive_words = set(line.strip().lower() for line in f if line.strip())

    with open('negative-words.txt', 'r', encoding='latin-1') as f:
        negative_words = set(line.strip().lower() for line in f if line.strip())
    
    print(f"Using {len(positive_words)} positive words and {len(negative_words)} negative words")
    
    print("Current working directory:", os.getcwd())

    
    return positive_words, negative_words, positive_reviews, negative_reviews