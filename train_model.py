# version 1
# from sklearn.linear_model import LogisticRegression
# from sklearn.naive_bayes import GaussianNB
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.svm import SVC
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import accuracy_score
# from sklearn.model_selection import GridSearchCV

# def train_models(X_train, X_test, y_train, y_test):
#     """Train multiple classification models"""
#     print("\n" + "="*70)
#     print("Training Classification Models")
#     print("="*70)
    
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)
    
#     models = {
#         'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
#         'Naive Bayes': GaussianNB(),
#         'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
#         'SVM': SVC(kernel='rbf', random_state=42)
#     }
    
    
#     results = {}
    
#     for name, model in models.items():
#         print(f"\nTraining {name}...")
#         model.fit(X_train_scaled, y_train)
#         y_pred = model.predict(X_test_scaled)
#         accuracy = accuracy_score(y_test, y_pred)
#         results[name] = {
#             'model': model,
#             'accuracy': accuracy,
#             'predictions': y_pred
#         }
#         print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    
#     return results, scaler


# version 2
# new code
# from sklearn.linear_model import LogisticRegression
# from sklearn.naive_bayes import GaussianNB
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.svm import SVC
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import accuracy_score
# from sklearn.model_selection import GridSearchCV

# def train_models(X_train, X_test, y_train, y_test):
#     """Train multiple classification models with tuned Logistic Regression"""
#     print("\n" + "="*70)
#     print("Training Classification Models")
#     print("="*70)
    
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)
    
#     # Initialize results dictionary early
#     results = {}
    
#     # 1. Tuned Logistic Regression (GridSearchCV)
#     print("\nTuning Logistic Regression with GridSearchCV...")
#     lr = LogisticRegression(max_iter=2000, random_state=42, solver='liblinear')
    
#     param_grid = {
#         'C': [0.01, 0.1, 1, 10, 50, 100],
#         'penalty': ['l1', 'l2']
#     }
    
#     grid_search = GridSearchCV(
#         lr, 
#         param_grid, 
#         cv=5, 
#         scoring='accuracy', 
#         n_jobs=-1,
#         verbose=1  # shows progress
#     )
#     grid_search.fit(X_train_scaled, y_train)
    
#     print("Best Logistic params:", grid_search.best_params_)
#     print(f"Best CV accuracy: {grid_search.best_score_ * 100:.2f}%")
    
#     best_lr = grid_search.best_estimator_
#     y_pred_lr = best_lr.predict(X_test_scaled)
#     acc_lr = accuracy_score(y_test, y_pred_lr)
#     print(f"Tuned Logistic Regression Test Accuracy: {acc_lr * 100:.2f}%")
    
#     # Store tuned model in results
#     results['Tuned Logistic Regression'] = {
#         'model': best_lr,
#         'accuracy': acc_lr,
#         'predictions': y_pred_lr
#     }
    
#     # 2. Train the original models
#     models = {
#         'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
#         'Naive Bayes': GaussianNB(),
#         'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
#         'SVM': SVC(kernel='rbf', random_state=42)
#     }
    
#     for name, model in models.items():
#         print(f"\nTraining {name}...")
#         model.fit(X_train_scaled, y_train)
#         y_pred = model.predict(X_test_scaled)
#         accuracy = accuracy_score(y_test, y_pred)
#         results[name] = {
#             'model': model,
#             'accuracy': accuracy,
#             'predictions': y_pred
#         }
#         print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    
#     return results, scaler



# version 3

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score
import pickle
import time

def train_models(X_train, X_test, y_train, y_test, vectorizer):
    """
    Train optimized models for 90%+ accuracy
    SVM removed (too slow), replaced with SGD which is much faster
    """
    print("\n" + "="*70)
    print("Training Optimized Classification Models")
    print("="*70)
    
    # Scale features (important for Logistic Regression and SGD)
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Models optimized for speed and accuracy
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            C=1.0,  # Regularization 
            solver='saga',  # Fast solver
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        ),
        'Multinomial Naive Bayes': MultinomialNB(alpha=0.1),  # Works well with TF-IDF
        'Random Forest': RandomForestClassifier(
            n_estimators=200,  # More trees = better accuracy
            max_depth=50,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,  # Use all CPU cores
            verbose=1  # Show progress
        ),
        'SGD Classifier': SGDClassifier(
            loss='log_loss',  # Logistic regression loss
            penalty='l2',
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
    }
    
    results = {}
    best_accuracy = 0
    best_model_name = None
    
    for name, model in models.items():
        print(f"\n{'='*70}")
        print(f"Training {name}...")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        # Multinomial NB needs non-negative features
        if name == 'Multinomial Naive Bayes':
            # Scale to [0, 1] range
            scaler_nb = MinMaxScaler()
            X_train_nb = scaler_nb.fit_transform(X_train)
            X_test_nb = scaler_nb.transform(X_test)
            model.fit(X_train_nb, y_train)
            y_pred = model.predict(X_test_nb)
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        
        train_time = time.time() - start_time
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred,
            'train_time': train_time
        }
        
        print(f"✓ {name} Accuracy: {accuracy * 100:.2f}%")
        print(f"  Training time: {train_time:.1f} seconds")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name
    
    # Save the best model
    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"Accuracy: {best_accuracy * 100:.2f}%")
    print(f"{'='*70}")
    print("\nSaving model for challenge prediction...")
    
    with open('best_model.pkl', 'wb') as f:
        pickle.dump({
            'model': results[best_model_name]['model'],
            'scaler': scaler,
            'vectorizer': vectorizer,
            'model_name': best_model_name,
            'accuracy': best_accuracy
        }, f)
    
    print("✓ Model saved to 'best_model.pkl'")
    
    return results, scaler