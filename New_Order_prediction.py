
import pandas as pd
import joblib

model = joblib.load(
    r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\random_forest_model.pkl"
)

df = pd.read_csv(
    r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\encoded_stock_market_dataset.csv"
)

print("Random Forest Model Loaded Successfully!")

stock_symbol = int(input("Enter Encoded Stock Symbol: "))

stock_data = df[df["symbol"] == stock_symbol].copy()

stock_data = stock_data.sort_values("date")

if stock_data.empty:
    print("Stock Symbol Not Found!")

else:
    latest = stock_data.iloc[-1]

    features = [
        "open", "high", "low", "close", "volume",
        "Year", "Month", "Day", "DayOfWeek",
        "Price_Range", "Open_Close_Diff",
        "Daily_Return", "MA_5", "MA_10",
        "Previous_Close", "symbol"
    ]

    input_data = pd.DataFrame([latest[features]])

    predicted_price = model.predict(input_data)[0]

    print("\nStock Prediction Result")
    print("Stock Symbol:", stock_symbol)
    print("Latest Closing Price:", latest["close"])
    print("Predicted Next Day Closing Price:", predicted_price)

    if predicted_price > latest["close"]:
        print("Prediction: Stock Price May Increase")

    elif predicted_price < latest["close"]:
        print("Prediction: Stock Price May Decrease")

    else:
        print("Prediction: Stock Price May Remain Same")
