import copy

import mlflow
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("FraudShield")

# ---------- Load data ----------
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


def compute_metrics(y_true, proba, threshold=0.5):
    preds = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds),
        "f1": f1_score(y_true, preds),
        "pr_auc": average_precision_score(y_true, proba),
    }


# ---------- Scikit-learn runs ----------
def run_sklearn(run_name, model, params, X, y):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        model.fit(X, y)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, proba)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        print(run_name, {k: round(v, 4) for k, v in metrics.items()})


print("Running scikit-learn experiments...")

run_sklearn(
    "LogReg_class_weights",
    LogisticRegression(class_weight="balanced", max_iter=1000),
    {"model_type": "LogisticRegression", "imbalance": "class_weight"},
    X_train, y_train,
)

run_sklearn(
    "RF_plain",
    RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    {"model_type": "RandomForest", "imbalance": "none", "n_estimators": 100},
    X_train, y_train,
)

run_sklearn(
    "RF_class_weights",
    RandomForestClassifier(
        n_estimators=100, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED,
    ),
    {"model_type": "RandomForest", "imbalance": "class_weight", "n_estimators": 100},
    X_train, y_train,
)

X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
run_sklearn(
    "RF_SMOTE",
    RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    {"model_type": "RandomForest", "imbalance": "smote", "n_estimators": 100},
    X_res, y_res,
)


# ---------- PyTorch run ----------
class FraudNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def predict_proba(m, X):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(X)).numpy()


def run_pytorch(lr=1e-3, batch_size=1024, dropout_note=0.2, epochs=50, patience=5):
    print("Running PyTorch experiment...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=SEED
    )
    to_t = lambda d: torch.tensor(d.values, dtype=torch.float32)
    Xt, yt, Xv, Xte = to_t(X_tr), to_t(y_tr), to_t(X_val), to_t(X_test)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)

    model = FraudNet(X_train.shape[1])
    neg, pos = (y_tr == 0).sum(), (y_tr == 1).sum()
    pos_weight = torch.tensor(float(np.sqrt(neg / pos)))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    with mlflow.start_run(run_name="PyTorch_NN"):
        mlflow.log_params({
            "model_type": "PyTorchNN", "imbalance": "pos_weight_sqrt",
            "lr": lr, "batch_size": batch_size, "dropout": dropout_note,
            "pos_weight": round(pos_weight.item(), 2),
        })

        best_ap, best_state, wait = 0.0, None, 0
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(xb)

            val_ap = average_precision_score(y_val, predict_proba(model, Xv))
            mlflow.log_metric("train_loss", total / len(Xt), step=epoch)
            mlflow.log_metric("val_pr_auc", val_ap, step=epoch)

            if val_ap > best_ap:
                best_ap, best_state, wait = val_ap, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict(best_state)
        metrics = compute_metrics(y_test, predict_proba(model, Xte))
        mlflow.log_metrics(metrics)
        mlflow.pytorch.log_model(model, name="model")
        print("PyTorch_NN", {k: round(v, 4) for k, v in metrics.items()})


run_pytorch()
print("\nAll runs logged. Open the dashboard with: mlflow ui --backend-store-uri sqlite:///mlflow.db")