import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def load_and_preprocess_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Impute missing values with median
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    return df

def perform_clustering(df):
    """Performs K-Means clustering and dynamic K selection."""
    print("\nPreparing data for clustering...")
    X = df.drop('Potability', axis=1)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    print("\nDetermining optimal K...")
    max_k = 10
    wcss = []
    silhouette_scores = []
    k_values = range(2, max_k + 1)

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))

    # Plotting to find Elbow and Silhouette peaks
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(k_values, wcss, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Number of clusters (K)')
    plt.ylabel('WCSS')
    
    plt.subplot(1, 2, 2)
    plt.plot(k_values, silhouette_scores, marker='o')
    plt.title('Silhouette Score')
    plt.xlabel('Number of clusters (K)')
    plt.ylabel('Silhouette Score')
    
    plt.tight_layout()
    plt.savefig('02_clustering_evaluation.png')
    print("Saved K evaluation plot to 02_clustering_evaluation.png")
    
    # Automatically choosing best K based on silhouette score (simplified approach)
    best_k_idx = np.argmax(silhouette_scores)
    optimal_k = k_values[best_k_idx]
    print(f"Dynamically Selected Optimal K = {optimal_k} based on highest Silhouette Score.")

    # Perform clustering with optimal K
    print(f"\nClustering with K={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Cluster Profiling
    print("\nCluster Profiling:")
    cluster_means = df.groupby('Cluster').mean()
    print(cluster_means)
    
    # Visualize Cluster Profiles (Heatmap)
    plt.figure(figsize=(10, 6))
    sns.heatmap(scaler.inverse_transform(kmeans.cluster_centers_), annot=True, 
                xticklabels=X.columns, yticklabels=[f'Cluster {i}' for i in range(optimal_k)], fmt='.2f', cmap='viridis')
    plt.title('Cluster Centers (Original Scale)')
    plt.tight_layout()
    plt.savefig('02_cluster_profiles.png')
    print("Saved cluster profiles plot to 02_cluster_profiles.png")

    # Risk Warning
    print("\nCluster Risk Warnings:")
    # Calculate unsafe percentage per cluster
    risk_rates = df.groupby('Cluster')['Potability'].agg(lambda x: 1 - x.mean())
    for cluster, risk in risk_rates.items():
        if risk > 0.6:
            print(f"WARNING: Cluster {cluster} is a HIGH RISK ZONE ({risk*100:.1f}% unsafe).")
        else:
            print(f"Cluster {cluster} has moderate/low risk ({risk*100:.1f}% unsafe).")

    return df

def main():
    filepath = "water_potability (1).csv"
    df = load_and_preprocess_data(filepath)
    df_clustered = perform_clustering(df)
    
    df_clustered.to_csv("02_clustered_output.csv", index=False)
    print("\nClustered data saved to 02_clustered_output.csv")

if __name__ == "__main__":
    main()
