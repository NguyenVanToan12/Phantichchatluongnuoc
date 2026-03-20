import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_and_preprocess_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Impute missing values with median
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    return df

def perform_regression(df):
    """
    Predicts a continuous water quality index. 
    Since the dataset doesn't have a WQI, we will predict 'ph' using other features
    as a proxy for continuous index prediction, or we could create a synthetic WQI.
    Let's predict 'ph'.
    """
    print("\nPreparing data for Regression (Predicting 'ph')...")
    
    # Let's predict pH using all other features except Potability
    # Alternatively, predicting Sulfate or Hardness
    target_col = 'ph'
    
    X = df.drop([target_col, 'Potability'], axis=1) # Drop target and the categorical label
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nTraining Random Forest Regressor to predict {target_col}...")
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_scaled, y_train)
    
    y_pred = reg.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n--- Regression Performance (Predicting {target_col}) ---")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")
    
    # Feature Importance for Regression
    importances = reg.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(f"Feature Importances for Predicting {target_col}")
    plt.bar(range(X.shape[1]), importances[indices], align="center")
    plt.xticks(range(X.shape[1]), [X.columns[i] for i in indices], rotation=45)
    plt.xlim([-1, X.shape[1]])
    plt.tight_layout()
    plt.savefig('05_regression_feature_importance.png')
    print("\nSaved feature importance plot to 05_regression_feature_importance.png")
    
    # Actual vs Predicted plot
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel(f'Actual {target_col}')
    plt.ylabel(f'Predicted {target_col}')
    plt.title(f'Actual vs Predicted {target_col}')
    plt.tight_layout()
    plt.savefig('05_regression_actual_vs_predicted.png')
    print("Saved actual vs predicted plot to 05_regression_actual_vs_predicted.png")

def main():
    filepath = "water_potability (1).csv"
    df = load_and_preprocess_data(filepath)
    perform_regression(df)

if __name__ == "__main__":
    main()
