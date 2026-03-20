import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import numpy as np

def load_and_preprocess_data(filepath):
    """Loads dataset and handles missing values."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    print("\nMissing values before imputation:")
    print(df.isnull().sum())
    
    # Impute missing values with median
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    print("\nMissing values after imputation:")
    print(df.isnull().sum())
    return df

def discretize_data(df):
    """Discretizes continuous indices into risk categories based on WHO guidelines (approximations)."""
    print("\nDiscretizing data...")
    df_discrete = pd.DataFrame()
    
    # WHO Guidelines (approximated for demonstration)
    # ph: safe between 6.5 and 8.5
    df_discrete['ph_risk'] = ((df['ph'] < 6.5) | (df['ph'] > 8.5)).astype(int)
    
    # Hardness: generally safe, but very high (>200) can cause issues
    df_discrete['Hardness_risk'] = (df['Hardness'] > 200).astype(int)
    
    # Solids (TDS): desirable < 500, acceptable < 1000. Let's use > 1000 as risk
    # Dataset values seem very high (maybe mg/L), let's use 75th percentile as a proxy if it's very high
    # Actually, WHO limit is often 1000. Dataset has values in 10000s. Let's use > 20000 as high risk for this specific dataset
    df_discrete['Solids_risk'] = (df['Solids'] > 20000).astype(int)
    
    # Chloramines: WHO guideline < 3 mg/L. Dataset has higher values. Let's use > 4 as risk.
    df_discrete['Chloramines_risk'] = (df['Chloramines'] > 7).astype(int) # using 7 based on data distribution
    
    # Sulfate: WHO guideline < 250 mg/L. 
    df_discrete['Sulfate_risk'] = (df['Sulfate'] > 300).astype(int)
    
    # Conductivity: WHO guideline < 400 uS/cm.
    df_discrete['Conductivity_risk'] = (df['Conductivity'] > 400).astype(int)
    
    # Organic_carbon: generally < 2 mg/L in pure water, but can be higher. Use > 15 as risk.
    df_discrete['Organic_carbon_risk'] = (df['Organic_carbon'] > 15).astype(int)
    
    # Trihalomethanes: WHO guideline < 80 ug/L.
    df_discrete['Trihalomethanes_risk'] = (df['Trihalomethanes'] > 80).astype(int)
    
    # Turbidity: WHO guideline < 5 NTU.
    df_discrete['Turbidity_risk'] = (df['Turbidity'] > 5).astype(int)
    
    # Target
    df_discrete['Unsafe_Water'] = (df['Potability'] == 0).astype(int)

    return df_discrete

def mine_association_rules(df_discrete, min_support=0.1, min_confidence=0.5):
    """Mines association rules using Apriori."""
    print(f"\nMining association rules (min_support={min_support}, min_confidence={min_confidence})...")
    
    # Convert to boolean format for mlxtend
    df_bool = df_discrete.astype(bool)
    
    frequent_itemsets = apriori(df_bool, min_support=min_support, use_colnames=True)
    
    if frequent_itemsets.empty:
        print("No frequent itemsets found with given support.")
        return None
        
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    if rules.empty:
        print("No rules found with given confidence.")
        return None
        
    # Filter rules involving Unsafe_Water
    target_rules = rules[rules['consequents'].apply(lambda x: 'Unsafe_Water' in x)]
    
    # Sort by lift and confidence
    target_rules = target_rules.sort_values(by=['lift', 'confidence'], ascending=[False, False])
    
    print("\nTop 10 Rules indicating Unsafe Water (Risk Factors):")
    print(target_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
    
    return rules

def main():
    filepath = "water_potability (1).csv"
    df = load_and_preprocess_data(filepath)
    df_discrete = discretize_data(df)
    
    print("\nSample of discretized data (1 = Risk/Unsafe, 0 = Safe):")
    print(df_discrete.head())
    
    rules = mine_association_rules(df_discrete, min_support=0.1, min_confidence=0.6)
    
    # Optionally save to CSV
    if rules is not None and not rules.empty:
        rules.to_csv("01_association_rules_output.csv", index=False)
        print("\nRules saved to 01_association_rules_output.csv")

if __name__ == "__main__":
    main()
