
import pandas as pd

df = pd.read_csv(r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\Data.csv")

print("Dataset Loaded Successfully!")

print("Missing Values:\n", df.isnull().sum())

df = df.drop_duplicates()

df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

numeric_cols = ["open", "high", "low", "close", "volume"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["date", "symbol"] + numeric_cols)

df = df.drop_duplicates(subset=["date", "symbol"])

df = df.sort_values(["symbol", "date"])

print("Data Types:\n", df.dtypes)

df.to_csv(r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\cleaned_stock_market_dataset.csv", index=False)

print("Cleaned Dataset Saved Successfully!")
