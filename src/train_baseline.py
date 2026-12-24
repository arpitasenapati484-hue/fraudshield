import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# 1. Load processed data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


def evaluate(name, model, X_test, y_test):
    """Print metrics and return them as a dict."""
    proba = model.predict_proba(X_test)[:, 1]  # fraud probability
    preds = (proba >= 0.5).astype(int)         # default threshold
    result = {
        "model": name,
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "pr_auc": average_precision_score(y_test, proba),
    }
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, preds))
    print({k: (round(v, 4) if k != "model" else v) for k, v in result.items()})
    return result


results = []

# 2. Logistic Regression + class weights
print("Training Logistic Regression...")
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(X_train, y_train)
results.append(evaluate("LogReg (class weights)", lr, X_test, y_test))

# 3. Random Forest, plain
print("Training Random Forest (plain)...")
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
results.append(evaluate("RandomForest (plain)", rf, X_test, y_test))

# 4. Random Forest + class weights
print("Training Random Forest (class weights)...")
rf_w = RandomForestClassifier(
    n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=42
)
rf_w.fit(X_train, y_train)
results.append(evaluate("RandomForest (class weights)", rf_w, X_test, y_test))

# 5. Random Forest + SMOTE (only the TRAIN data is resampled!)
print("Training Random Forest (SMOTE)... this one is slower")
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)
rf_s = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf_s.fit(X_res, y_res)
results.append(evaluate("RandomForest (SMOTE)", rf_s, X_test, y_test))

# 6. Summary table
summary = pd.DataFrame(results).set_index("model").round(4)
print("\n\nSUMMARY (higher is better)")
print(summary)

# 7. Save the best model by PR-AUC
models = {
    "LogReg (class weights)": lr,
    "RandomForest (plain)": rf,
    "RandomForest (class weights)": rf_w,
    "RandomForest (SMOTE)": rf_s,
}
best_name = summary["pr_auc"].idxmax()
joblib.dump(models[best_name], "models/baseline_best.joblib")
summary.to_csv("models/baseline_results.csv")
print("\nBest model by PR-AUC:", best_name, "-> saved to models/baseline_best.joblib")