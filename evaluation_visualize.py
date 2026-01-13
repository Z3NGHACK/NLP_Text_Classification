from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

def evaluate_models(results, y_test):
    """Detailed evaluation of all models"""
    print("\n" + "="*70)
    print("Detailed Model Evaluation")
    print("="*70)
    
    for name, result in results.items():
        print(f"\n{'='*70}")
        print(f"{name}")
        print('='*70)
        print(f"Accuracy: {result['accuracy'] * 100:.2f}%\n")
        print("Classification Report:")
        print(classification_report(y_test, result['predictions'], 
                                   target_names=['Negative', 'Positive']))
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, result['predictions'])
        print(cm)

def plot_results(results):
    """Plot comparison of model accuracies"""
    print("\nGenerating visualization...")
    
    names = list(results.keys())
    accuracies = [results[name]['accuracy'] * 100 for name in names]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, accuracies, color=['#4CAF50', '#2196F3', '#FF9800', '#9C27B0'])
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Model Comparison - Sentiment Classification', fontsize=14, fontweight='bold')
    plt.ylim(0, 100)
    
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("Chart saved as 'model_comparison.png'")
    plt.show()