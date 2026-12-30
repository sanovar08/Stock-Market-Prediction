
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv(r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\encoded_stock_market_dataset.csv")

print("Dataset Loaded Successfully!")

features = [
    "open", "high", "low", "close", "volume",
    "Year", "Month", "Day", "DayOfWeek",
    "Price_Range", "Open_Close_Diff",
    "Daily_Return", "MA_5", "MA_10",
    "Previous_Close", "symbol"
]

target = "Next_Close"

df = df.dropna(subset=features + [target])

X = df[features]
y = df[target]

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Random Forest Model Trained Successfully!")

y_pred = model.predict(X_test)

print("\nModel Evaluation")

print("MAE:", mean_absolute_error(y_test, y_pred))

print("MSE:", mean_squared_error(y_test, y_pred))

print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

print("R2 Score:", r2_score(y_test, y_pred))

result = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred
})

result.to_csv(
    r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\random_forest_predictions.csv",
    index=False
)

joblib.dump(
    model,
    r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\random_forest_model.pkl"
)

print("\nPrediction Results Saved Successfully!")
print("Random Forest Model Saved Successfully!")
print(result.head(10))
