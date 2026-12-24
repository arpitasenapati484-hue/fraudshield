import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# 1. Load processed data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# 2. Hold out a validation set from the TRAIN data
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, stratify=y_train, random_state=SEED
)


def to_tensor(df_or_series):
    return torch.tensor(df_or_series.values, dtype=torch.float32)


Xt, yt = to_tensor(X_tr), to_tensor(y_tr)
Xv, yv = to_tensor(X_val), to_tensor(y_val)
Xte = to_tensor(X_test)

train_loader = DataLoader(TensorDataset(Xt, yt), batch_size=1024, shuffle=True)


# 3. The model
class FraudNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)  # raw score (logit)


model = FraudNet(X_train.shape[1])

# 4. Loss: weight fraud examples more heavily
neg, pos = (y_tr == 0).sum(), (y_tr == 1).sum()
pos_weight = torch.tensor(float(np.sqrt(neg / pos)))
print("pos_weight:", round(pos_weight.item(), 1))
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def predict_proba(m, X):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(X)).numpy()


# 5. Training loop with early stopping
EPOCHS, PATIENCE = 50, 5
best_ap, best_state, wait = 0.0, None, 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(xb)

    val_ap = average_precision_score(y_val, predict_proba(model, Xv))
    print(
        f"Epoch {epoch:02d} | train loss {total_loss / len(Xt):.4f} "
        f"| val PR-AUC {val_ap:.4f}"
    )

    if val_ap > best_ap:
        best_ap, best_state, wait = val_ap, copy.deepcopy(model.state_dict()), 0
    else:
        wait += 1
        if wait >= PATIENCE:
            print("Early stopping.")
            break

model.load_state_dict(best_state)
print("\nBest validation PR-AUC:", round(best_ap, 4))

# 6. Final evaluation on the untouched TEST set
proba = predict_proba(model, Xte)
preds = (proba >= 0.5).astype(int)

print("\n" + "=" * 50)
print("PyTorch NN (test set)")
print("=" * 50)
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y_test, preds))
results = {
    "precision": precision_score(y_test, preds),
    "recall": recall_score(y_test, preds),
    "f1": f1_score(y_test, preds),
    "pr_auc": average_precision_score(y_test, proba),
}
print({k: round(v, 4) for k, v in results.items()})

# 7. Compare with the baselines
baseline = pd.read_csv("models/baseline_results.csv", index_col="model")
baseline.loc["PyTorch NN"] = results
print("\nCOMPARISON")
print(baseline.round(4))

# 8. Save the model
torch.save(model.state_dict(), "models/fraud_nn.pt")
print("\nSaved models/fraud_nn.pt")