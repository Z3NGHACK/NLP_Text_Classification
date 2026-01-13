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


# new code
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple classification models with tuned Logistic Regression"""
    print("\n" + "="*70)
    print("Training Classification Models")
    print("="*70)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize results dictionary early
    results = {}
    
    # 1. Tuned Logistic Regression (GridSearchCV)
    print("\nTuning Logistic Regression with GridSearchCV...")
    lr = LogisticRegression(max_iter=2000, random_state=42, solver='liblinear')
    
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 50, 100],
        'penalty': ['l1', 'l2']
    }
    
    grid_search = GridSearchCV(
        lr, 
        param_grid, 
        cv=5, 
        scoring='accuracy', 
        n_jobs=-1,
        verbose=1  # shows progress
    )
    grid_search.fit(X_train_scaled, y_train)
    
    print("Best Logistic params:", grid_search.best_params_)
    print(f"Best CV accuracy: {grid_search.best_score_ * 100:.2f}%")
    
    best_lr = grid_search.best_estimator_
    y_pred_lr = best_lr.predict(X_test_scaled)
    acc_lr = accuracy_score(y_test, y_pred_lr)
    print(f"Tuned Logistic Regression Test Accuracy: {acc_lr * 100:.2f}%")
    
    # Store tuned model in results
    results['Tuned Logistic Regression'] = {
        'model': best_lr,
        'accuracy': acc_lr,
        'predictions': y_pred_lr
    }
    
    # 2. Train the original models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42)
    }
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }
        print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    
    return results, scaler