from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

# 1. Load and clean
df = pd.read_csv("data/creditcard.csv")
df = df.drop_duplicates()
df = df.drop(columns=["Time"])

X = df.drop(columns=["Class"])
y = df["Class"]

# 2. Split (stratify keeps the same fraud % in train and test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train = X_train.copy()
X_test = X_test.copy()

# 3. Scale Amount (learn from train only!)
scaler = RobustScaler()
X_train[["Amount"]] = scaler.fit_transform(X_train[["Amount"]])
X_test[["Amount"]] = scaler.transform(X_test[["Amount"]])

# 4. Save everything for the next steps
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(exist_ok=True)

X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)
joblib.dump(scaler, "models/scaler.joblib")

# 5. Report
print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
print("Fraud in train: {} ({:.3f}%)".format(y_train.sum(), y_train.mean() * 100))
print("Fraud in test:  {} ({:.3f}%)".format(y_test.sum(), y_test.mean() * 100))
print("Saved processed data and scaler.")