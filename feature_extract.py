# import re
# import math
# import numpy as np

# def extract_features(review, positive_words, negative_words):
#     """Extract all features from a review - improved version"""
    
#     # Clean IMDb-specific HTML tags
#     review = review.replace("<br />", " ").replace("<br>", " ").replace("</br>", " ")
    
#     review_lower = review.lower()
#     words = re.findall(r'\b\w+\b', review_lower)
    
#     if not words:
#         words = ['']  # avoid division by zero later
    
#     # Required features (6)
#     pos_count = sum(1 for word in words if word in positive_words)
#     neg_count = sum(1 for word in words if word in negative_words)
#     has_no = 1 if 'no' in words else 0
#     pronouns = ['i', 'me', 'my', 'you', 'your']
#     pronoun_count = sum(words.count(p) for p in pronouns)
#     has_exclamation = 1 if '!' in review else 0
#     log_length = math.log(len(review) + 1)
    
#     # Additional original features
#     avg_word_len = sum(len(word) for word in words) / len(words)
#     capital_count = sum(1 for c in review if c.isupper())
#     has_question = 1 if '?' in review else 0
#     sentiment_ratio = neg_count / pos_count if pos_count > 0 else (neg_count if neg_count > 0 else 0)
#     word_count = len(words)
#     unique_ratio = len(set(words)) / len(words)
#     intensifiers = ['very', 'really', 'extremely', 'absolutely', 'totally']
#     intensifier_count = sum(words.count(i) for i in intensifiers)
#     neg_prefix = sum(1 for word in words if word.endswith("n't"))
#     long_word_ratio = sum(1 for word in words if len(word) > 6) / len(words)
#     sentiment_score = pos_count - neg_count
    
#     # New: Simple negation detection (look for negation word followed by sentiment word)
#     negated_pos = 0
#     negated_neg = 0
#     negation_words = {'not', 'no', 'never', 'none', "n't", 'cannot', 'cant', 'nothing', 'nobody'}
    
#     for i in range(len(words) - 1):
#         if words[i] in negation_words:
#             next_word = words[i + 1]
#             if next_word in positive_words:
#                 negated_pos += 1
#             elif next_word in negative_words:
#                 negated_neg += 1
    
#     # Adjusted sentiment considering negations (simple rule)
#     adjusted_sentiment = sentiment_score
#     adjusted_sentiment -= 2 * negated_pos   # negated positive → becomes negative
#     adjusted_sentiment += 2 * negated_neg   # negated negative → becomes positive
    
#     return [
#         pos_count, neg_count, has_no, pronoun_count, has_exclamation, log_length,
#         avg_word_len, capital_count, has_question, sentiment_ratio, word_count,
#         unique_ratio, intensifier_count, neg_prefix, long_word_ratio, sentiment_score,
#         negated_pos, negated_neg, adjusted_sentiment   # ← added 3 new features (now 19 total)
#     ]
    
# def create_feature_dataset(reviews, labels, positive_words, negative_words):
#     """Create feature matrix"""
    
#     print("\nExtracting features...")
#     X = []
#     y = []
    
#     for i, review in enumerate(reviews):
#         if i % 5000 == 0:
#             print(f"Processed {i}/{len(reviews)} reviews...")
#         features = extract_features(review, positive_words, negative_words)
#         X.append(features)
#         y.append(labels[i])
    
#     return np.array(X), np.array(y)


import re
import math
import numpy as np

def extract_features(review, positive_words, negative_words):
    """
    Extract enhanced features from a review for 90%+ accuracy
    """
    
    # Clean HTML tags
    review = review.replace("<br />", " ").replace("<br>", " ").replace("</br>", " ")
    review_lower = review.lower()
    words = re.findall(r'\b\w+\b', review_lower)
    
    if not words:
        words = ['']
    
    # ===== REQUIRED FEATURES (6) =====
    pos_count = sum(1 for word in words if word in positive_words)
    neg_count = sum(1 for word in words if word in negative_words)
    has_no = 1 if 'no' in words else 0
    pronouns = ['i', 'me', 'my', 'you', 'your']
    pronoun_count = sum(words.count(p) for p in pronouns)
    has_exclamation = 1 if '!' in review else 0
    log_length = math.log(len(review) + 1)
    
    # ===== IMPROVED ADDITIONAL FEATURES =====
    
    # 1. Sentiment ratios and scores (more robust)
    sentiment_score = pos_count - neg_count
    if len(words) > 0:
        sentiment_ratio = (pos_count - neg_count) / len(words)
        pos_ratio = pos_count / len(words)
        neg_ratio = neg_count / len(words)
    else:
        sentiment_ratio = 0
        pos_ratio = 0
        neg_ratio = 0
    
    # 2. Advanced negation handling (context window)
    negation_words = {'not', 'no', 'never', 'none', "n't", 'cannot', 'cant', 
                      'nothing', 'nobody', 'nowhere', "don't", "doesn't", "didn't",
                      "won't", "wouldn't", "shouldn't", "couldn't"}
    
    negated_pos = 0
    negated_neg = 0
    # Look at 3-word window after negation
    for i in range(len(words) - 3):
        if words[i] in negation_words:
            for j in range(i+1, min(i+4, len(words))):
                if words[j] in positive_words:
                    negated_pos += 1
                    break
                elif words[j] in negative_words:
                    negated_neg += 1
                    break
    
    # Adjusted sentiment with negation
    adjusted_sentiment = sentiment_score - (2 * negated_pos) + (2 * negated_neg)
    
    # 3. Strong sentiment words
    very_positive = {'excellent', 'amazing', 'wonderful', 'fantastic', 'outstanding',
                     'brilliant', 'perfect', 'love', 'loved', 'awesome', 'superb',
                     'incredible', 'magnificent', 'exceptional', 'phenomenal'}
    very_negative = {'terrible', 'awful', 'horrible', 'worst', 'pathetic', 'useless',
                     'waste', 'disaster', 'garbage', 'trash', 'disgusting', 'dreadful',
                     'atrocious', 'abysmal', 'appalling'}
    
    strong_pos_count = sum(1 for word in words if word in very_positive)
    strong_neg_count = sum(1 for word in words if word in very_negative)
    
    # 4. Intensifiers and diminishers
    intensifiers = {'very', 'really', 'extremely', 'absolutely', 'totally', 'completely',
                   'utterly', 'highly', 'truly', 'incredibly', 'exceptionally'}
    diminishers = {'slightly', 'somewhat', 'rather', 'quite', 'fairly', 'barely',
                  'hardly', 'scarcely', 'almost', 'nearly'}
    
    intensifier_count = sum(1 for word in words if word in intensifiers)
    diminisher_count = sum(1 for word in words if word in diminishers)
    
    # 5. Punctuation features
    exclamation_count = review.count('!')
    question_count = review.count('?')
    all_caps_words = sum(1 for word in review.split() if word.isupper() and len(word) > 2)
    
    # 6. Word statistics
    word_count = len(words)
    unique_ratio = len(set(words)) / len(words) if len(words) > 0 else 0
    avg_word_len = sum(len(word) for word in words) / len(words)
    long_word_ratio = sum(1 for word in words if len(word) > 7) / len(words) if len(words) > 0 else 0
    
    # 7. Comparative and superlative
    comparatives = {'better', 'worse', 'more', 'less', 'greater', 'smaller'}
    superlatives = {'best', 'worst', 'greatest', 'most', 'least'}
    
    comparative_count = sum(1 for word in words if word in comparatives)
    superlative_count = sum(1 for word in words if word in superlatives)
    
    # 8. First and last sentiment (reviews often start/end with overall opinion)
    first_10_words = words[:10]
    last_10_words = words[-10:]
    
    first_pos = sum(1 for word in first_10_words if word in positive_words)
    first_neg = sum(1 for word in first_10_words if word in negative_words)
    last_pos = sum(1 for word in last_10_words if word in positive_words)
    last_neg = sum(1 for word in last_10_words if word in negative_words)
    
    # 9. Emotional words
    joy_words = {'happy', 'joy', 'delight', 'pleasure', 'enjoy', 'enjoyed', 'fun', 'entertaining'}
    anger_words = {'angry', 'annoyed', 'frustrated', 'irritated', 'disappointed', 'upset'}
    
    joy_count = sum(1 for word in words if word in joy_words)
    anger_count = sum(1 for word in words if word in anger_words)
    
    return [
        # Required features (6)
        pos_count, neg_count, has_no, pronoun_count, has_exclamation, log_length,
        
        # Sentiment scores (5)
        sentiment_score, sentiment_ratio, pos_ratio, neg_ratio, adjusted_sentiment,
        
        # Negation features (2)
        negated_pos, negated_neg,
        
        # Strong sentiment (2)
        strong_pos_count, strong_neg_count,
        
        # Intensifiers (2)
        intensifier_count, diminisher_count,
        
        # Punctuation (3)
        exclamation_count, question_count, all_caps_words,
        
        # Word statistics (4)
        word_count, unique_ratio, avg_word_len, long_word_ratio,
        
        # Comparatives (2)
        comparative_count, superlative_count,
        
        # Position-based (4)
        first_pos, first_neg, last_pos, last_neg,
        
        # Emotions (2)
        joy_count, anger_count
    ]
    # Total: 6 + 5 + 2 + 2 + 2 + 3 + 4 + 2 + 4 + 2 = 32 hand-crafted features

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