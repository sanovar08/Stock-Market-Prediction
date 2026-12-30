
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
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

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
}

results = []

for name, model in models.items():
    print("\nTraining:", name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

comparison = pd.DataFrame(results)

print("\nModel Comparison Results:")
print(comparison)

comparison.to_csv(
    r"C:\Users\ADMIN\Desktop\Stock market prediction project\data\model_comparison_results.csv",
    index=False
)

print("\nModel Comparison Completed Successfully!")
print("Results Saved Successfully!")
