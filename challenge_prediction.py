"""
Challenge Data Prediction Script
Predict sentiment for 5000 reviews and output results in required format
"""

import numpy as np
import pickle
from feature_extract import extract_features

def load_challenge_data(filename='challenge_data.txt'):
    """Load challenge reviews from file"""
    print(f"\nLoading challenge data from {filename}...")
    
    with open(filename, 'r', encoding='utf-8') as f:
        reviews = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(reviews)} reviews")
    return reviews

def predict_challenge(model, scaler, vectorizer, positive_words, negative_words, challenge_reviews):
    """
    Predict sentiment for challenge reviews
    
    Args:
        model: Trained model (use your best one - Random Forest)
        scaler: Fitted StandardScaler
        vectorizer: Fitted TfidfVectorizer
        positive_words: Set of positive words
        negative_words: Set of negative words
        challenge_reviews: List of review strings
    
    Returns:
        predictions: Binary array (0=negative, 1=positive)
    """
    print("\nExtracting features for challenge data...")
    
    # Extract hand-crafted features
    X_hand = []
    for i, review in enumerate(challenge_reviews):
        if i % 1000 == 0:
            print(f"Processed {i}/{len(challenge_reviews)} reviews...")
        features = extract_features(review, positive_words, negative_words)
        X_hand.append(features)
    
    X_hand = np.array(X_hand)
    
    # Extract TF-IDF features
    print("\nComputing TF-IDF features...")
    X_tfidf = vectorizer.transform(challenge_reviews).toarray()
    
    # Combine features
    X_combined = np.hstack([X_hand, X_tfidf])
    
    # Scale features
    X_scaled = scaler.transform(X_combined)
    
    # Predict
    print("\nMaking predictions...")
    predictions = model.predict(X_scaled)
    
    return predictions

def save_predictions(predictions, output_filename='group##_mini_project_2_challenge.txt'):
    """
    Save predictions in required format:
    - 5000 consecutive characters
    - 0 or 1 only
    - No spaces or newlines
    
    Args:
        predictions: Binary array
        output_filename: Output file name (replace ## with your group number)
    """
    # Convert to string of 0s and 1s
    result_string = ''.join(str(int(pred)) for pred in predictions)
    
    # Verify format
    assert len(result_string) == len(predictions), "Length mismatch!"
    assert all(c in '01' for c in result_string), "Only 0 and 1 allowed!"
    assert ' ' not in result_string, "No spaces allowed!"
    assert '\n' not in result_string, "No newlines allowed!"
    
    # Save to file
    with open(output_filename, 'w') as f:
        f.write(result_string)
    
    print(f"\n{'='*70}")
    print(f"Predictions saved to: {output_filename}")
    print(f"Total predictions: {len(result_string)}")
    print(f"First 20 characters: {result_string[:20]}")
    print(f"Positive predictions: {result_string.count('1')} ({result_string.count('1')/len(result_string)*100:.1f}%)")
    print(f"Negative predictions: {result_string.count('0')} ({result_string.count('0')/len(result_string)*100:.1f}%)")
    print(f"{'='*70}")

def main():
    """Main function to run challenge prediction"""
    
    print("="*70)
    print("CHALLENGE DATA PREDICTION")
    print("="*70)
    
    # 1. Load your trained model and preprocessors
    # NOTE: You need to save these during training first!
    # Add this to your train_models() function:
    #
    # import pickle
    # with open('best_model.pkl', 'wb') as f:
    #     pickle.dump({
    #         'model': results['Random Forest']['model'],
    #         'scaler': scaler,
    #         'vectorizer': vectorizer
    #     }, f)
    
    try:
        print("\nLoading trained model and preprocessors...")
        with open('best_model.pkl', 'rb') as f:
            saved_data = pickle.load(f)
        
        model = saved_data['model']
        scaler = saved_data['scaler']
        vectorizer = saved_data['vectorizer']
        print("✓ Model loaded successfully!")
        
    except FileNotFoundError:
        print("\n⚠ Model file not found!")
        print("Please run your training script first and save the model.")
        print("Add this code to the end of train_models():")
        print("""
        import pickle
        with open('best_model.pkl', 'wb') as f:
            pickle.dump({
                'model': results['Random Forest']['model'],
                'scaler': scaler,
                'vectorizer': vectorizer
            }, f)
        """)
        return
    
    # 2. Load word lists
    print("\nLoading word lists...")
    with open('positive-words.txt', 'r', encoding='latin-1') as f:
        positive_words = set(line.strip().lower() for line in f if line.strip())
    
    with open('negative-words.txt', 'r', encoding='latin-1') as f:
        negative_words = set(line.strip().lower() for line in f if line.strip())
    
    print(f"✓ Loaded {len(positive_words)} positive words")
    print(f"✓ Loaded {len(negative_words)} negative words")
    
    # 3. Load challenge data
    challenge_reviews = load_challenge_data('challenge_data.txt')
    
    # 4. Make predictions
    predictions = predict_challenge(
        model, scaler, vectorizer, 
        positive_words, negative_words, 
        challenge_reviews
    )
    
    # 5. Save in required format
    # IMPORTANT: Replace ## with your actual group number!
    save_predictions(predictions, output_filename='group01_mini_project_2_challenge.txt')
    
    print("\n✓ Challenge prediction complete!")
    print("\nNext steps:")
    print("1. Rename the output file with your actual group number")
    print("2. Verify the file contains exactly 5000 characters (0s and 1s only)")
    print("3. Submit the file (group leader only)")

if __name__ == "__main__":
    main()