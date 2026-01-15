# from feature_extract import create_feature_dataset
# from sklearn.feature_extraction.text import TfidfVectorizer
# import numpy as np

# def split_data(positive_reviews, negative_reviews, positive_words, negative_words):
#     """Split first 80% train, last 20% test – as per assignment"""
#     print("\n" + "="*70)
#     print("Splitting Data (first 80% train, last 20% test)")
#     print("="*70)
    
#     pos_split = int(len(positive_reviews) * 0.8)
#     neg_split = int(len(negative_reviews) * 0.8)
    
#     train_pos = positive_reviews[:pos_split]
#     test_pos  = positive_reviews[pos_split:]
    
#     train_neg = negative_reviews[:neg_split]
#     test_neg  = negative_reviews[neg_split:]
    
#     print(f"Training: {len(train_pos) + len(train_neg):,} reviews")
#     print(f"Test: {len(test_pos) + len(test_neg):,} reviews")
    
#     train_reviews = train_pos + train_neg
#     train_labels  = [1] * len(train_pos) + [0] * len(train_neg)
    
#     test_reviews  = test_pos + test_neg
#     test_labels   = [1] * len(test_pos) + [0] * len(test_neg)
    
#     # Extract hand-crafted features (your 19)
#     X_train_hand, y_train = create_feature_dataset(train_reviews, train_labels, positive_words, negative_words)
#     X_test_hand, y_test   = create_feature_dataset(test_reviews, test_labels, positive_words, negative_words)
    
#     # Add TF-IDF features on full text
#     print("\nComputing TF-IDF features...")
#     # vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english')  # unigrams + bigrams, top 5000
#     vectorizer = TfidfVectorizer(
#         max_features=12000,          # ← increase from 5000
#         ngram_range=(1,3),           # ← unigrams + bigrams + trigrams
#         stop_words='english',
#         min_df=3,                    # ignore very rare words
#         max_df=0.95                  # ignore very common words
#     )
        
    
#     X_train_tfidf = vectorizer.fit_transform(train_reviews).toarray()  # Fit on train only
#     X_test_tfidf  = vectorizer.transform(test_reviews).toarray()
    
#     # Concatenate: hand-crafted + TF-IDF
#     X_train = np.hstack([X_train_hand, X_train_tfidf])
#     X_test  = np.hstack([X_test_hand, X_test_tfidf])
    
#     print(f"Final feature matrix shape (train): {X_train.shape}")  # Should be (40000, 5019)
    
#     # return X_train, X_test, y_train, y_test
#     return X_train, X_test, y_train, y_test, vectorizer



from feature_extract import create_feature_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def split_data(positive_reviews, negative_reviews, positive_words, negative_words):
    """
    Split first 80% train, last 20% test with improved TF-IDF
    """
    print("\n" + "="*70)
    print("Splitting Data (first 80% train, last 20% test)")
    print("="*70)
    
    pos_split = int(len(positive_reviews) * 0.8)
    neg_split = int(len(negative_reviews) * 0.8)
    
    train_pos = positive_reviews[:pos_split]
    test_pos  = positive_reviews[pos_split:]
    
    train_neg = negative_reviews[:neg_split]
    test_neg  = negative_reviews[neg_split:]
    
    print(f"Training: {len(train_pos) + len(train_neg):,} reviews")
    print(f"Test: {len(test_pos) + len(test_neg):,} reviews")
    
    train_reviews = train_pos + train_neg
    train_labels  = [1] * len(train_pos) + [0] * len(train_neg)
    
    test_reviews  = test_pos + test_neg
    test_labels   = [1] * len(test_pos) + [0] * len(test_neg)
    
    # Extract hand-crafted features
    X_train_hand, y_train = create_feature_dataset(train_reviews, train_labels, positive_words, negative_words)
    X_test_hand, y_test   = create_feature_dataset(test_reviews, test_labels, positive_words, negative_words)
    
    # Improved TF-IDF configuration for 90%+ accuracy
    print("\nComputing TF-IDF features (optimized)...")
    vectorizer = TfidfVectorizer(
        max_features=8000,           # Reduced from 12000 for faster training
        ngram_range=(1, 2),          # Unigrams + bigrams (trigrams too slow)
        stop_words='english',
        min_df=3,                    # Ignore very rare words
        max_df=0.9,                  # Ignore very common words  
        sublinear_tf=True,           # Use log scaling for TF
        use_idf=True,
        smooth_idf=True
    )
    
    X_train_tfidf = vectorizer.fit_transform(train_reviews).toarray()
    X_test_tfidf  = vectorizer.transform(test_reviews).toarray()
    
    # Concatenate features
    X_train = np.hstack([X_train_hand, X_train_tfidf])
    X_test  = np.hstack([X_test_hand, X_test_tfidf])
    
    print(f"Hand-crafted features: {X_train_hand.shape[1]}")
    print(f"TF-IDF features: {X_train_tfidf.shape[1]}")
    print(f"Total features: {X_train.shape[1]}")
    print(f"Final feature matrix shape (train): {X_train.shape}")
    
    return X_train, X_test, y_train, y_test, vectorizer