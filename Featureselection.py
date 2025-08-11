import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Load your merged dataset
df = pd.read_csv("features.csv")

# Separate features and label
X = df.drop(columns=['image_name', 'ripeness', 'fruit_id', 'view'])  # drop non-numeric/meta
y = df['ripeness']


# Compute correlation matrix
corr_matrix = X.corr().abs()

# Select upper triangle of correlation matrix
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Drop features with correlation > 0.9
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]
X_reduced = X.drop(columns=to_drop)

print(f"Removed {len(to_drop)} highly correlated features.")

# Apply SelectKBest with ANOVA F-test
selector = SelectKBest(score_func=f_classif, k='all')
selector.fit(X_reduced, y)

# Create a DataFrame to see feature scores
feature_scores = pd.DataFrame({
    'Feature': X_reduced.columns,
    'Score': selector.scores_
}).sort_values(by='Score', ascending=False)

print(feature_scores)

# Standardize features
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X_reduced)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Plot
plt.figure(figsize=(8, 6))
for label in y.unique():
    plt.scatter(X_pca[y == label, 0], X_pca[y == label, 1], label=label)
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.legend()
plt.title('PCA of Strawberry Features')
plt.show()

# Choose top 15 features from SelectKBest
top_features = feature_scores.head(15)['Feature'].tolist()
final_X = X_reduced[top_features]

# Merge with target label for modeling
df_final = pd.concat([final_X, y], axis=1)
df_final.to_csv("Selected_Features.csv", index=False)
print("✅ Saved selected feature dataset as Selected_features.csv")






