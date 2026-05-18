import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Create a Synthetic Customer Dataset for demonstration
print("Generating customer dataset...")
np.random.seed(42)
data = {
    'CustomerID': range(1, 201),
    'Age': np.random.randint(18, 70, size=200),
    'AnnualIncome_k': np.random.randint(15, 130, size=200),
    'SpendingScore': np.random.randint(1, 100, size=200)
}
df = pd.DataFrame(data)

# 2. Feature Selection
# We use Annual Income and Spending Score to segment customers
X = df[['AnnualIncome_k', 'SpendingScore']]

# 3. Data Preprocessing (Scaling the features)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Building the Machine Learning Model (K-Means)
# We choose 4 clusters as an optimal segmentation target
optimal_clusters = 4
model = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
df['Cluster_Labels'] = model.fit_predict(X_scaled)

# 5. Model Evaluation
sil_score = silhouette_score(X_scaled, df['Cluster_Labels'])

print("\n--- Model Execution Successful ---")
print(print(df.head(10).to_string(index=False)))
print(f"\nTotal Clusters Generated: {optimal_clusters}")
print(f"Model Evaluation (Silhouette Score): {sil_score:.4f}")
print("\nProject complete. Ready for final export.")