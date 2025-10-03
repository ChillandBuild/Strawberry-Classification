# Exploratory Data Analysis for Strawberry Classification

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Create 'EDA_Plots' directory if it doesn't exist
import os
os.makedirs('EDA_Plots', exist_ok=True)

# Load features and labels
df = pd.read_csv('features.csv')

# 1. Class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='ripeness', data=df)
plt.title('Ripeness Class Distribution')
plt.xlabel('Ripeness')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join('EDA_Plots', 'class_distribution.png'))
plt.close()

# 2. Feature distributions (plotting first N features as example)
feature_cols = [col for col in df.columns if col not in ['image_name', 'fruit_id', 'view', 'ripeness']]
NUM_FEATURES_TO_PLOT = 6  # Change this value to plot more or fewer features
for col in feature_cols[:NUM_FEATURES_TO_PLOT]:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join('EDA Plots', f'distribution_{col}.png'))
    plt.close()

# 3. Correlation heatmap
plt.figure(figsize=(12,10))
corr = df[feature_cols].corr()
sns.heatmap(corr, cmap='coolwarm', annot=False)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join('EDA_Plots', 'correlation_heatmap.png'))
plt.close()

# 4. Pairplot for top 4 features by variance
top4 = df[feature_cols].var().sort_values(ascending=False).head(4).index.tolist()
pairplot = sns.pairplot(df, vars=top4, hue='ripeness')
pairplot.fig.suptitle('Pairplot of Top 4 Features by Variance', y=1.02)
pairplot.savefig(os.path.join('EDA_Plots', 'pairplot_top4_features.png'))
plt.close(pairplot.fig)

# 5. Example images per class (if images available)
# (Optional: Add code to display sample images from Preprocessed/ folder)
