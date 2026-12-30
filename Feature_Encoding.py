
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv(r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\feature_engineered_stock_dataset.csv")

print("Dataset Loaded Successfully!")

print("Original Dataset Shape:", df.shape)

le = LabelEncoder()

df["symbol"] = le.fit_transform(df["symbol"].astype(str))

print("Feature Encoding Completed Successfully!")

print("Encoded Dataset Shape:", df.shape)

df.to_csv(r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\encoded_stock_market_dataset.csv", index=False)

print("Encoded Dataset Saved Successfully!")

print(df.head())
