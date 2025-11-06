import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# ---- Config ----
INPUT_FEATURES_CSV = "features.csv"  # produced by FeatureExtraction.py
LABELS_CSV = "Labels.csv"
OUTPUT_SELECTED = "Selected_Features.csv"
TOP_K = 15


def load_and_merge(features_path=INPUT_FEATURES_CSV, labels_path=LABELS_CSV):
    f = pd.read_csv(features_path)
    l = pd.read_csv(labels_path)

    # If features already contain ripeness (FeatureExtraction merged it), skip merge
    if 'ripeness' in f.columns:
        print("Note: input features already contain 'ripeness' column — skipping merge step.")
        return f

    # Normalize image name keys
    if 'image_name' not in l.columns:
        for alt in ['image', 'filename', 'file', 'image_name']:
            if alt in l.columns:
                l = l.rename(columns={alt: 'image_name'})
                break

    f['image_name_norm'] = f['image_name'].astype(str).str.strip().str.lower()
    l['image_name_norm'] = l['image_name'].astype(str).str.strip().str.lower()

    merged = f.merge(l[['image_name_norm', 'ripeness']], on='image_name_norm', how='left')

    # Report merge sanity
    total_labels = l['image_name_norm'].nunique()
    matched = merged['ripeness'].notna().sum()
    print(f"Merged features ({len(f)}) with labels ({total_labels} unique). Matched rows with ripeness: {matched}.")
    if matched < 0.95 * len(f):
        print("Warning: less than 95% of feature rows matched a label — inspect filename normalization or Labels.csv formatting.")

    # Drop intermediate norm column
    merged = merged.drop(columns=['image_name_norm'])
    return merged


def main():
    df = load_and_merge()

    # Ensure ripeness exists
    if 'ripeness' not in df.columns:
        raise RuntimeError("'ripeness' not found after merge. Ensure Labels.csv contains the column named 'ripeness'.")

    # Prepare X, y
    y = df['ripeness']

    # Drop non-feature columns safely
    meta_cols = ['image_name', 'id', 'file', 'filename']
    X = df.drop(columns=[c for c in meta_cols if c in df.columns], errors='ignore')
    # Ensure label not in X
    if 'ripeness' in X.columns:
        X = X.drop(columns=['ripeness'])

    # Keep only numeric columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X = X[numeric_cols]

    # Drop columns with all-NaN
    allnan = X.columns[X.isna().all()].tolist()
    if allnan:
        print(f"Dropping {len(allnan)} all-NaN columns: {allnan}")
        X = X.drop(columns=allnan)

    # Impute remaining NaNs with mean
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # Remove highly correlated features
    corr_matrix = X_imputed.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
    if to_drop:
        print(f"Removing {len(to_drop)} highly correlated features (r>0.95)")
    X_reduced = X_imputed.drop(columns=to_drop)

    # Feature scoring
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X_reduced, y)
    feature_scores = pd.DataFrame({'Feature': X_reduced.columns, 'Score': selector.scores_}).sort_values('Score', ascending=False)
    print(feature_scores.head(30))

    # Choose top K
    top_features = feature_scores.head(TOP_K)['Feature'].tolist()
    final_X = X_reduced[top_features]

    # Save selected features with target
    df_final = pd.concat([final_X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    df_final.to_csv(OUTPUT_SELECTED, index=False)
    print(f"✅ Saved selected features to: {OUTPUT_SELECTED}")

    # Quick PCA plot saved to Results/
    try:
        X_scaled = StandardScaler().fit_transform(final_X)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        plt.figure(figsize=(6, 5))
        for label in y.unique():
            plt.scatter(X_pca[y == label, 0], X_pca[y == label, 1], label=label, alpha=0.6)
        plt.legend(); plt.xlabel('PC1'); plt.ylabel('PC2'); plt.title('PCA (top features)')
        import os
        os.makedirs('Results', exist_ok=True)
        plt.tight_layout(); plt.savefig(os.path.join('Results', 'pca_top_features.png')); plt.close()
    except Exception as e:
        print(f"PCA/plot failed: {e}")


if __name__ == '__main__':
    main()






