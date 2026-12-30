
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("cleaned_stock_market_dataset.csv")

df["date"] = pd.to_datetime(df["date"], errors="coerce")

stock_name = "20MICRONS"

stock_df = df[df["symbol"] == stock_name].copy()

stock_df = stock_df.sort_values("date")

plt.figure(figsize=(12, 5))
plt.plot(stock_df["date"], stock_df["close"])

plt.title("Stock Market Closing Price Trend")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.xticks(rotation=45)
plt.grid()
plt.tight_layout()
plt.savefig("closing_price.png")
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(stock_df["date"], stock_df["volume"])

plt.title("Stock Trading Volume Trend")
plt.xlabel("Date")
plt.ylabel("Trading Volume")
plt.xticks(rotation=45)
plt.grid()
plt.tight_layout()
plt.savefig("volume.png")
plt.show()

stock_average = df.groupby("symbol")["close"].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 5))
stock_average.plot(kind="bar")

plt.title("Top 10 Stocks Average Closing Price")
plt.xlabel("Stock Name")
plt.ylabel("Average Closing Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("top_10_stocks.png")
plt.show()

print("Data Visualization Completed Successfully!")
