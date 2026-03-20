import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, average_precision_score, precision_recall_curve, confusion_matrix, classification_report

def load_and_preprocess_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Impute missing values with median
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    return df

def perform_classification(df):
    """Trains a classifier and evaluates with F1, PR-AUC and error analysis."""
    print("\nPreparing data for classification...")
    X = df.drop('Potability', axis=1)
    y = df['Potability']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nTraining Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    clf.fit(X_train_scaled, y_train)
    
    y_pred = clf.predict(X_test_scaled)
    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluation
    f1 = f1_score(y_test, y_pred)
    pr_auc = average_precision_score(y_test, y_prob)
    
    print(f"\n--- Model Performance ---")
    print(f"F1 Score: {f1:.4f}")
    print(f"PR-AUC:   {pr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot PR Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.savefig('03_pr_curve.png')
    print("Saved PR curve to 03_pr_curve.png")
    
    # Error Analysis near threshold (0.5)
    print("\n--- Error Analysis (Near Decision Threshold 0.5) ---")
    margin = 0.1  # Consider probabilities between 0.4 and 0.6 as 'near threshold'
    
    test_results = pd.DataFrame({'True_Label': y_test, 'Predicted_Prob': y_prob, 'Predicted_Label': y_pred})
    test_results.index = X_test.index
    
    near_threshold = test_results[(test_results['Predicted_Prob'] >= 0.5 - margin) & 
                                  (test_results['Predicted_Prob'] <= 0.5 + margin)]
    
    errors_near_threshold = near_threshold[near_threshold['True_Label'] != near_threshold['Predicted_Label']]
    
    print(f"Total samples in test set: {len(test_results)}")
    print(f"Samples near threshold (prob {0.5-margin} to {0.5+margin}): {len(near_threshold)}")
    print(f"Errors near threshold: {len(errors_near_threshold)}")
    
    if not errors_near_threshold.empty:
        print("\nInvestigating characteristics of errors near threshold:")
        error_indices = errors_near_threshold.index
        error_features = X_test.loc[error_indices]
        
        # Compare error features to overall test features
        comparison = pd.DataFrame({
            'Error_Mean': error_features.mean(),
            'Overall_Test_Mean': X_test.mean(),
            'Difference_%': ((error_features.mean() - X_test.mean()) / X_test.mean() * 100)
        })
        print(comparison)
        
        # Feature combinations causing confusion
        print("\nThese samples are borderline. The model struggles because their feature values")
        print("often fall close to the overall means, lacking strong distinguishing characteristics,")
        print("or overlapping significantly between safe/unsafe profiles.")

def main():
    filepath = "water_potability (1).csv"
    df = load_and_preprocess_data(filepath)
    perform_classification(df)

if __name__ == "__main__":
    main()
