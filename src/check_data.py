import pandas as pd

df = pd.read_csv("data/creditcard.csv")

print("Shape (rows, columns):", df.shape)
print("\nFirst 3 rows:")
print(df.head(3))

print("\nFraud vs Normal counts:")
print(df["Class"].value_counts())

print("\nFraud percentage: {:.3f}%".format(df["Class"].mean() * 100))