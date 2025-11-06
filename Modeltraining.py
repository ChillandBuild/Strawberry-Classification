import os, joblib, warnings
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, accuracy_score
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# --- IO and constants
RESULTS_DIR = Path("Results"); RESULTS_DIR.mkdir(exist_ok=True)
SEED = 42

# Read the full features (with ripeness merged by FeatureExtraction)
df = pd.read_csv("features.csv")
if 'ripeness' not in df.columns:
    raise RuntimeError("features.csv must contain 'ripeness' column. Run FeatureExtraction.py first.")

# Prepare X, y (keep only numeric features)
y = df['ripeness']
X = df.drop(columns=[c for c in ['image_name', 'id', 'ripeness'] if c in df.columns])
X = X.select_dtypes(include=[np.number])

# Label encode (fit on train after split for strictness)

# Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

le = LabelEncoder()
le.fit(y_train)
y_train_enc = le.transform(y_train)
y_test_enc = le.transform(y_test)

print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# --- Helpers
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def evaluate_and_plot(clf, name, fn_stub, X_test_local, y_test_local):
    print(f"\n🔍 Evaluation for {name}")
    y_pred = clf.predict(X_test_local)
    print(confusion_matrix(y_test_local, y_pred))
    print(classification_report(y_test_local, y_pred, target_names=le.classes_))

    # raw CM
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test_local, y_pred, display_labels=le.classes_, cmap="Blues", normalize=None
    )
    disp.ax_.set_title(f"{name} Confusion Matrix")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / f"{fn_stub}_cm.png"); plt.close()

    # normalized CM
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test_local, y_pred, display_labels=le.classes_, cmap="Blues", normalize="true"
    )
    disp.ax_.set_title(f"{name} Confusion Matrix (normalized)")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / f"{fn_stub}_cm_norm.png"); plt.close()

    return {
        "model": name,
        "accuracy": accuracy_score(y_test_local, y_pred),
        "f1_macro": f1_score(y_test_local, y_pred, average="macro"),
        "f1_weighted": f1_score(y_test_local, y_pred, average="weighted")
    }


# --- Build pipelines with imputation and selection inside (no leakage)
selector = SelectKBest(score_func=f_classif)

# SVM pipeline
svm_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy='mean')),
    ("scaler", StandardScaler()),
    ("selector", selector),
    ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED))
])
svm_param = {
    "selector__k": [10, 15, 20],
    "clf__C": [0.5, 1, 2],
    "clf__gamma": ["scale", 0.01, 0.05]
}
svm_gs = GridSearchCV(svm_pipe, svm_param, cv=cv, n_jobs=-1, scoring="f1_macro")
svm_gs.fit(X_train, y_train_enc)
svm_best = svm_gs.best_estimator_
svm_cal = CalibratedClassifierCV(svm_best, cv=3, method="sigmoid")
svm_cal.fit(X_train, y_train_enc)

# Random Forest pipeline (no scaler needed)
rf_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy='mean')),
    ("selector", SelectKBest(score_func=f_classif)),
    ("clf", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1))
])
rf_param = {
    "selector__k": [10, 15, 20],
    "clf__n_estimators": [200, 300],
    "clf__max_depth": [None, 20]
}
rf_gs = GridSearchCV(rf_pipe, rf_param, cv=cv, n_jobs=-1, scoring="f1_macro")
rf_gs.fit(X_train, y_train_enc)
rf_best = rf_gs.best_estimator_
rf_cal = CalibratedClassifierCV(rf_best, cv=3, method="sigmoid")
rf_cal.fit(X_train, y_train_enc)

# k-NN pipeline
knn_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy='mean')),
    ("scaler", StandardScaler()),
    ("selector", SelectKBest(score_func=f_classif)),
    ("clf", KNeighborsClassifier(weights="distance", n_jobs=-1))
])
knn_param = {
    "selector__k": [10, 15, 20],
    "clf__n_neighbors": [3, 5, 7],
    "clf__p": [1, 2]
}
knn_gs = GridSearchCV(knn_pipe, knn_param, cv=cv, n_jobs=-1, scoring="f1_macro")
knn_gs.fit(X_train, y_train_enc)

# --- Evaluate
scores = []
scores.append(evaluate_and_plot(svm_cal, "SVM (calibrated)", "svm", X_test, y_test_enc))
scores.append(evaluate_and_plot(rf_cal, "Random Forest (calibrated)", "rf", X_test, y_test_enc))
scores.append(evaluate_and_plot(knn_gs.best_estimator_, "k-NN", "knn", X_test, y_test_enc))

pd.DataFrame(scores).to_csv(RESULTS_DIR / "model_scores.csv", index=False)

# --- Save the best model pack (label encoder + best estimators + feature order info)
best = max(scores, key=lambda d: d["f1_macro"]) ["model"]
model_pack = {
    "label_encoder": le,
    "feature_names": X.columns.tolist(),
    "svm": svm_cal,
    "rf": rf_cal,
    "knn": knn_gs.best_estimator_,
    "best_by_f1_macro": best,
    "seed": SEED
}
model_pack_path = RESULTS_DIR / "ripeness_model_pack.pkl"
joblib.dump(model_pack, model_pack_path)
print(f"✅ Saved models and encoders as {model_pack_path} (best: {best})")

# Optional SHAP (on raw RF)
try:
    import shap
    rf_raw = rf_gs.best_estimator_.named_steps['clf'] if hasattr(rf_gs.best_estimator_, 'named_steps') else rf_best
    explainer = shap.TreeExplainer(rf_raw)
    shap_vals = explainer.shap_values(X_test)

    plt.figure()
    shap.summary_plot(shap_vals, X_test, feature_names=X_test.columns, class_names=le.classes_, show=False)
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "shap_summary_rf.png"); plt.close()

    plt.figure()
    shap.summary_plot(shap_vals, X_test, feature_names=X_test.columns, class_names=le.classes_, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "shap_importance_rf.png"); plt.close()
except Exception as e:
    print(f"❌ SHAP analysis failed: {e}")
