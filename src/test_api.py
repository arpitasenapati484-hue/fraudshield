import pandas as pd
import requests

df = pd.read_csv("data/creditcard.csv").drop(columns=["Time"])

fraud = df[df["Class"] == 1].iloc[0].drop("Class").to_dict()
normal = df[df["Class"] == 0].iloc[0].drop("Class").to_dict()

for name, tx in [("FRAUD row", fraud), ("NORMAL row", normal)]:
    r = requests.post("http://127.0.0.1:8000/predict", json=tx)
    print(name, "->", r.json())