import re
import math
import numpy as np

def extract_features(review, positive_words, negative_words):
    """Extract all features from a review - improved version"""
    
    # Clean IMDb-specific HTML tags
    review = review.replace("<br />", " ").replace("<br>", " ").replace("</br>", " ")
    
    review_lower = review.lower()
    words = re.findall(r'\b\w+\b', review_lower)
    
    if not words:
        words = ['']  # avoid division by zero later
    
    # Required features (6)
    pos_count = sum(1 for word in words if word in positive_words)
    neg_count = sum(1 for word in words if word in negative_words)
    has_no = 1 if 'no' in words else 0
    pronouns = ['i', 'me', 'my', 'you', 'your']
    pronoun_count = sum(words.count(p) for p in pronouns)
    has_exclamation = 1 if '!' in review else 0
    log_length = math.log(len(review) + 1)
    
    # Additional original features
    avg_word_len = sum(len(word) for word in words) / len(words)
    capital_count = sum(1 for c in review if c.isupper())
    has_question = 1 if '?' in review else 0
    sentiment_ratio = neg_count / pos_count if pos_count > 0 else (neg_count if neg_count > 0 else 0)
    word_count = len(words)
    unique_ratio = len(set(words)) / len(words)
    intensifiers = ['very', 'really', 'extremely', 'absolutely', 'totally']
    intensifier_count = sum(words.count(i) for i in intensifiers)
    neg_prefix = sum(1 for word in words if word.endswith("n't"))
    long_word_ratio = sum(1 for word in words if len(word) > 6) / len(words)
    sentiment_score = pos_count - neg_count
    
    # New: Simple negation detection (look for negation word followed by sentiment word)
    negated_pos = 0
    negated_neg = 0
    negation_words = {'not', 'no', 'never', 'none', "n't", 'cannot', 'cant', 'nothing', 'nobody'}
    
    for i in range(len(words) - 1):
        if words[i] in negation_words:
            next_word = words[i + 1]
            if next_word in positive_words:
                negated_pos += 1
            elif next_word in negative_words:
                negated_neg += 1
    
    # Adjusted sentiment considering negations (simple rule)
    adjusted_sentiment = sentiment_score
    adjusted_sentiment -= 2 * negated_pos   # negated positive → becomes negative
    adjusted_sentiment += 2 * negated_neg   # negated negative → becomes positive
    
    return [
        pos_count, neg_count, has_no, pronoun_count, has_exclamation, log_length,
        avg_word_len, capital_count, has_question, sentiment_ratio, word_count,
        unique_ratio, intensifier_count, neg_prefix, long_word_ratio, sentiment_score,
        negated_pos, negated_neg, adjusted_sentiment   # ← added 3 new features (now 19 total)
    ]
    
def create_feature_dataset(reviews, labels, positive_words, negative_words):
    """Create feature matrix"""
    
    print("\nExtracting features...")
    X = []
    y = []
    
    for i, review in enumerate(reviews):
        if i % 5000 == 0:
            print(f"Processed {i}/{len(reviews)} reviews...")
        features = extract_features(review, positive_words, negative_words)
        X.append(features)
        y.append(labels[i])
    
    return np.array(X), np.array(y)