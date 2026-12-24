# FraudShield: End-to-End Fraud Detection with MLOps

A machine learning project that detects fraudulent credit card transactions and serves predictions through a containerized API.

## What this project covers
- Exploratory data analysis and preprocessing of a highly imbalanced dataset (0.17% fraud)
- Imbalance handling: class weights and SMOTE
- Models: Logistic Regression, Random Forest (Scikit-learn) and a neural network (PyTorch)
- Experiment tracking with MLflow
- REST API built with FastAPI
- Containerized with Docker

## Dataset
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle (284,807 transactions, 492 frauds). Download `creditcard.csv` and place it in the `data/` folder.

## Results
Accuracy is misleading on imbalanced data, so models are compared with precision, recall, F1 and PR-AUC on a held-out test set.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression (class weights) | 0.0557 | 0.8737 | 0.1047 | 0.6752 |
| Random Forest (plain) | 0.9722 | 0.7368 | 0.8383 | 0.7936 |
| Random Forest (class weights) | 0.9855 | 0.7158 | 0.8293 | 0.8047 |
| Random Forest (SMOTE) | 0.9136 | 0.7789 | 0.8409 | 0.8040 |
| PyTorch Neural Network | 0.5954 | 0.8211 | 0.6903 | 0.7671 |

**Best model by PR-AUC:** Random Forest (class weights), 0.8047. **Best F1:** Random Forest (SMOTE), 0.8409.

![MLflow comparison](reports/mlflow_comparison.png)

## Key learnings
- Accuracy would be about 99.8% for a model that never flags fraud, so PR-AUC, precision and recall were used instead.
- Logistic Regression found the most fraud (recall 0.87) but with very low precision (0.06), which means many false alarms.
- Random Forest models were the strongest and very close to each other. Class weights gave the best PR-AUC and SMOTE the best F1.
- The PyTorch network had high recall (0.82) but lower precision than Random Forest, so on this tabular data tree models performed better.

## Project structure
```
fraudshield/
├── api/            # FastAPI app
├── notebooks/      # EDA notebook
├── src/            # preprocessing and training scripts
├── reports/        # charts and screenshots
├── Dockerfile
└── requirements.txt
```

## How to run
```bash
# 1. Setup
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Put creditcard.csv in data/, then:
python src/preprocess.py
python src/train_baseline.py

# 3. Run the API
uvicorn api.main:app --reload
# Open http://127.0.0.1:8000/docs

# 4. Or run with Docker
docker build -t fraudshield-api .
docker run -p 8000:8000 fraudshield-api
```

Docker image: `lory2424/fraudshield-api` on Docker Hub.

## Tech stack
Python, Pandas, Scikit-learn, PyTorch, imbalanced-learn, MLflow, FastAPI, Docker