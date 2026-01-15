# version 1
# from load_data import load_data
# from split_data import split_data
# from train_model import train_models
# from evaluation_visualize import evaluate_models, plot_results

# def main():
#     print("="*70)
#     print("NLP SENTIMENT CLASSIFICATION PROJECT – REAL IMDb DATA + IMPROVED FEATURES")
#     print("="*70)
    
#     # NO generate_sample_data() here anymore
    
#     positive_words, negative_words, positive_reviews, negative_reviews = load_data()
    
#     X_train, X_test, y_train, y_test = split_data(
#         positive_reviews, negative_reviews, positive_words, negative_words
#     )
    
#     results, scaler = train_models(X_train, X_test, y_train, y_test)
    
#     evaluate_models(results, y_test)
#     plot_results(results)
    
#     print("\n" + "="*70)
#     print("ANALYSIS COMPLETE!")
#     print("="*70)

# if __name__ == "__main__":
#     main()
    
    
  
# version 2  
# new code  
# from load_data import load_data
# from split_data import split_data
# from train_model import train_models
# from evaluation_visualize import evaluate_models, plot_results
# from feature_extract import extract_features
# import numpy as np


# def main():
#     print("="*70)
#     print("NLP SENTIMENT CLASSIFICATION PROJECT – REAL IMDb DATA + IMPROVED FEATURES")
#     print("="*70)
    
#     positive_words, negative_words, positive_reviews, negative_reviews = load_data()
    
#     X_train, X_test, y_train, y_test, vectorizer = split_data(
#         positive_reviews, negative_reviews, positive_words, negative_words
#     )
    
#     results, scaler = train_models(X_train, X_test, y_train, y_test)
    
#     # Evaluate and visualize first (main results)
#     evaluate_models(results, y_test)
#     plot_results(results)
    
#     # Then interactive testing
#     predict_new_reviews(results, scaler, positive_words, negative_words, vectorizer)
    
#     print("\n" + "="*70)
#     print("ANALYSIS COMPLETE!")
#     print("="*70)


# def predict_new_reviews(results, scaler, positive_words, negative_words, vectorizer):
#     """Interactive prediction on new reviews"""
#     print("\n" + "="*70)
#     print("INTERACTIVE SENTIMENT PREDICTION")
#     print("="*70)
#     print("Enter a review (or 'quit' to exit):")
    
#     while True:
#         review = input("> ").strip()
#         if review.lower() == 'quit':
#             break
#         if not review:
#             continue
        
#         # Extract hand-crafted features
#         features_hand = extract_features(review, positive_words, negative_words)
        
#         # TF-IDF
#         tfidf_vec = vectorizer.transform([review]).toarray()
        
#         # Concatenate
#         features = np.hstack([np.array([features_hand]), tfidf_vec])
        
#         # Scale
#         features_scaled = scaler.transform(features)
        
#         # Predict
#         for name, result in results.items():
#             model = result['model']
#             pred = model.predict(features_scaled)[0]
#             label = "Positive" if pred == 1 else "Negative"
#             print(f"{name}: {label}")
        
#         print("-" * 50)


# if __name__ == "__main__":
#     main()


# version 3
from load_data import load_data
from split_data import split_data
from train_model import train_models
from evaluation_visualize import evaluate_models, plot_results

def main():
    print("="*70)
    print("NLP SENTIMENT CLASSIFICATION PROJECT – REAL IMDb DATA + IMPROVED FEATURES")
    print("="*70)
    
    # Load data
    positive_words, negative_words, positive_reviews, negative_reviews = load_data()
    
    # Split data and extract features
    X_train, X_test, y_train, y_test, vectorizer = split_data(
        positive_reviews, negative_reviews, positive_words, negative_words
    )
    
    # Train models (now saves the best one automatically)
    results, scaler = train_models(X_train, X_test, y_train, y_test, vectorizer)
    
    # Evaluate and visualize
    evaluate_models(results, y_test)
    plot_results(results)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nNext steps for challenge:")
    print("1. Run: python challenge_predict.py")
    print("2. Submit: group##_mini_project_2_challenge.txt")

if __name__ == "__main__":
    main()