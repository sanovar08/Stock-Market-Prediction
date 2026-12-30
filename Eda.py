
import pandas as pd

df = pd.read_csv(r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\Data.csv")

print("Basic Information About Stock Market Dataset:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

stock_analysis = df.groupby("symbol")["close"].mean()
print("\nStock-wise Average Closing Price:")
print(stock_analysis)

highest_price = df.groupby("symbol")["high"].max()
print("\nStock-wise Highest Price:")
print(highest_price)

lowest_price = df.groupby("symbol")["low"].min()
print("\nStock-wise Lowest Price:")
print(lowest_price)

volume_analysis = df.groupby("symbol")["volume"].sum()
print("\nStock-wise Total Trading Volume:")
print(volume_analysis)

print("\nTotal Records:", len(df))
print("Total Stocks:", df["symbol"].nunique())
print("Average Closing Price:", df["close"].mean())
print("Highest Market Price:", df["high"].max())
print("Lowest Market Price:", df["low"].min())
print("Total Trading Volume:", df["volume"].sum())
