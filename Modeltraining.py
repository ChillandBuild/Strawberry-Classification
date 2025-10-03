import os
import pandas as pd

# Create 'Results' directory if it doesn't exist
os.makedirs("Results", exist_ok=True)

# Load the dataset with selected features
df = pd.read_csv("Selected_Features.csv")

# Split features and labels
X = df.drop(columns=['ripeness'])
y = df['ripeness']

from sklearn.preprocessing import LabelEncoder

# Convert ripeness levels to numeric labels (e.g., Mature -> 2)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Check encoding
print(dict(zip(le.classes_, le.transform(le.classes_))))

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Create models
svm = SVC(kernel='rbf', probability=True, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)

# Fit models
svm.fit(X_train, y_train)
rf.fit(X_train, y_train)
knn.fit(X_train, y_train)

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def evaluate_model(model, name):
    print(f"\n🔍 Evaluation for {name}")
    y_pred = model.predict(X_test)
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=le.classes_))

evaluate_model(svm, "SVM")
evaluate_model(rf, "Random Forest")
evaluate_model(knn, "k-NN")

def plot_and_save_confusion_matrix(model, title, filename):
    disp = ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=le.classes_,
        cmap='Blues', normalize=None
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join("Results", filename))
    plt.close()

plot_and_save_confusion_matrix(svm, "SVM Confusion Matrix", "svm_confusion_matrix.png")
plot_and_save_confusion_matrix(rf, "Random Forest Confusion Matrix", "rf_confusion_matrix.png")
plot_and_save_confusion_matrix(knn, "k-NN Confusion Matrix", "knn_confusion_matrix.png")

import joblib
import shap

joblib.dump(rf, "ripeness_model_rf.pkl")
print("✅ Saved best model as ripeness_model_rf.pkl")
import shap

# XAI: SHAP feature importance for Random Forest with error handling
try:
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test)

    # Save SHAP summary plot for all classes
    plt.figure()
    shap.summary_plot(shap_values, X_test, feature_names=X_test.columns, class_names=le.classes_, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "shap_summary_plot.png"))
    plt.close()

    # Save SHAP feature importance bar plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, feature_names=X_test.columns, class_names=le.classes_, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(os.path.join("Results", "shap_feature_importance_bar.png"))
    plt.close()
except Exception as e:
    print(f"❌ SHAP analysis failed: {e}")
