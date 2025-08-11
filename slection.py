import pandas as pd
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("E:\Strawberry --\defective_feature_ex.csv")

# Separate features and target
X = df.drop(columns=["image_name", "label"])  # drop ID and label columns
y = df["label"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Compute correlation matrix
corr_matrix = pd.DataFrame(X_scaled, columns=X.columns).corr().abs()

# Select upper triangle of correlation matrix
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Find features with correlation > 0.9
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]

# Drop them
X_filtered = pd.DataFrame(X_scaled, columns=X.columns).drop(columns=to_drop)
print(f"Dropped correlated features: {to_drop}")
selector = SelectKBest(score_func=f_classif, k=10)
X_kbest = selector.fit_transform(X_filtered, y)

# Get selected feature names
new = pd.DataFrame(X_filtered).columns[selector.get_support()]
print("Top 10 selected features:")
print(new)
pca = PCA(n_components=0.95)  # Retain 95% variance
X_pca = pca.fit_transform(X_scaled)

print("Number of components selected:", X_pca.shape[1])
# For SelectKBest-based features
X_selected = pd.DataFrame(X_kbest, columns=new)
X_selected["defect_label"] = y
X_selected.to_csv("new.csv", index=False)


