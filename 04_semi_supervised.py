import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.metrics import f1_score, classification_report

def load_and_preprocess_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Impute missing values with median
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    return df

def perform_semi_supervised(df):
    """Simulates few labels, applies Label Spreading, and plots learning curve."""
    print("\nPreparing data for Semi-Supervised Learning...")
    X = df.drop('Potability', axis=1)
    y = df['Potability'].values
    
    # Standardize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split into train and true test
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    # Learning curve: varying the number of labeled samples
    labeled_ratios = [0.05, 0.1, 0.2, 0.3, 0.5]
    f1_scores = []
    
    print("\nEvaluating Label Spreading with varying amount of labeled data...")
    for ratio in labeled_ratios:
        # Create a mask for unlabeled points (-1)
        rng = np.random.RandomState(42)
        random_unlabeled_points = rng.rand(len(y_train)) > ratio
        
        y_train_masked = np.copy(y_train)
        y_train_masked[random_unlabeled_points] = -1
        
        # Train Label Spreading (k-NN graph based)
        label_prop_model = LabelSpreading(kernel='knn', n_neighbors=7, alpha=0.2)
        label_prop_model.fit(X_train, y_train_masked)
        
        # Predict on test set
        y_pred = label_prop_model.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        f1_scores.append(f1)
        print(f"Labeled Ratio: {ratio*100:2.0f}% -> F1 Score: {f1:.4f}")
        
        if ratio == 0.1:  # Save detailed analysis for the 10% label case
            model_at_10 = label_prop_model
            mask_at_10 = random_unlabeled_points
            y_train_masked_10 = y_train_masked
            
    # Plot Learning Curve
    plt.figure(figsize=(8, 5))
    plt.plot([r * 100 for r in labeled_ratios], f1_scores, marker='o')
    plt.xlabel('Percentage of Labeled Data (%)')
    plt.ylabel('F1 Score on Test Set')
    plt.title('Semi-Supervised Learning Curve (Label Spreading)')
    plt.grid(True)
    plt.savefig('04_semi_supervised_learning_curve.png')
    print("Saved learning curve to 04_semi_supervised_learning_curve.png")
    
    # Analyze pseudo-label errors (using the 10% labeled model on the train set pseudo-labels)
    print("\n--- Analyzing Pseudo-Label Errors (10% labeled scenario) ---")
    
    # Get pseudo-labels for initially unlabeled training points
    train_transductions = model_at_10.transduction_
    
    unlabeled_indices = np.where(mask_at_10)[0]
    true_labels_unlabeled = y_train[unlabeled_indices]
    pseudo_labels = train_transductions[unlabeled_indices]
    
    errors_mask = true_labels_unlabeled != pseudo_labels
    error_indices = unlabeled_indices[errors_mask]
    correct_indices = unlabeled_indices[~errors_mask]
    
    print(f"Total unlabeled points: {len(unlabeled_indices)}")
    print(f"Incorrect pseudo-labels: {len(error_indices)} ({(len(error_indices)/len(unlabeled_indices))*100:.1f}%)")
    
    if len(error_indices) > 0:
        # Are these errors in "sparse" / "low sample" regions?
        # Let's approximate density by distance to nearest labeled neighbor
        from sklearn.neighbors import NearestNeighbors
        
        labeled_indices = np.where(~mask_at_10)[0]
        X_labeled = X_train[labeled_indices]
        
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(X_labeled)
        
        # Distances of correctly vs incorrectly pseudo-labeled points to the nearest actual label
        distances_correct, _ = nn.kneighbors(X_train[correct_indices])
        distances_error, _ = nn.kneighbors(X_train[error_indices])
        
        plt.figure(figsize=(8, 5))
        sns.kdeplot(distances_correct.ravel(), label='Correct Pseudo-labels', fill=True, alpha=0.3)
        sns.kdeplot(distances_error.ravel(), label='Incorrect Pseudo-labels', fill=True, alpha=0.3)
        plt.xlabel('Distance to nearest labeled sample')
        plt.ylabel('Density')
        plt.title('Error Analysis: Are errors in low-density/sparse regions?')
        plt.legend()
        plt.savefig('04_pseudo_label_error_density.png')
        print("Saved error density plot to 04_pseudo_label_error_density.png")
        
        print(f"Average distance to label for CORRECT pseudo-labels: {distances_correct.mean():.4f}")
        print(f"Average distance to label for ERROR pseudo-labels:   {distances_error.mean():.4f}")

def main():
    filepath = "water_potability (1).csv"
    df = load_and_preprocess_data(filepath)
    perform_semi_supervised(df)

if __name__ == "__main__":
    main()
