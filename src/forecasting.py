
import pandas as pd
from pathlib import Path

# Locate the project folder
project_folder = Path(__file__).resolve().parents[1]

# Load simulation history
file_path = project_folder / "results" / "simulation_history.csv"

df = pd.read_csv(file_path)

# Display the first five rows
print("FIRST FIVE ROWS")
print(df.head())

# Check dataset size
print("\nDATASET SIZE")
print(df.shape)

# Check column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check demand statistics
print("\nDEMAND STATISTICS")
print(df["demand"].describe())


# FEATURE ENGINEERING

# Arrange data chronologically
df = df.sort_values("day").copy()

# Previous demand values
df["demand_lag_1"] = df["demand"].shift(1)
df["demand_lag_7"] = df["demand"].shift(7)
df["demand_lag_14"] = df["demand"].shift(14)

# Average demand over previous days
df["rolling_mean_7"] = (
    df["demand"].shift(1).rolling(window=7).mean()
)

df["rolling_mean_14"] = (
    df["demand"].shift(1).rolling(window=14).mean()
)

# Remove rows without enough historical data
df = df.dropna()

print("\nFEATURE ENGINEERING COMPLETE")
print(df.head())

print("\nNEW DATASET SIZE:")
print(df.shape)

# MACHINE LEARNING MODEL

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# 1. Select features (inputs)
features = [
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "rolling_mean_7",
    "rolling_mean_14"
]

X = df[features]
y = df["demand"]

# 2. Split data chronologically
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 3. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 4. Train the model
model.fit(X_train, y_train)

# 5. Predict demand
predictions = model.predict(X_test)

# 6. Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nRANDOM FOREST RESULTS")
print("MAE:", mae)
print("RMSE:", rmse)

# COMPARING ML WITH TRADITIONAL FORECASTING

# Method 1: Yesterday's demand
naive_predictions = X_test["demand_lag_1"]

# Method 2: Previous 7-day average
moving_avg_predictions = X_test["rolling_mean_7"]

# Evaluate Naive model
naive_mae = mean_absolute_error(y_test, naive_predictions)
naive_rmse = np.sqrt(mean_squared_error(y_test, naive_predictions))

# Evaluate Moving Average
ma_mae = mean_absolute_error(y_test, moving_avg_predictions)
ma_rmse = np.sqrt(mean_squared_error(y_test, moving_avg_predictions))

print("\nFORECASTING MODEL COMPARISON")

print("\nRandom Forest")
print("MAE:", mae)
print("RMSE:", rmse)

print("\nNaive Forecast")
print("MAE:", naive_mae)
print("RMSE:", naive_rmse)

print("\nMoving Average")
print("MAE:", ma_mae)
print("RMSE:", ma_rmse)

# SAVE FORECAST RESULTS

import pandas as pd
import matplotlib.pyplot as plt
import os

forecast_results = pd.DataFrame({
    "day": df.iloc[split:]["day"].values,
    "actual_demand": y_test.values,
    "random_forest": predictions,
    "naive_forecast": naive_predictions.values,
    "moving_average": moving_avg_predictions.values
})

# Create results folder if it doesn't exist
os.makedirs("results", exist_ok=True)

# Save predictions
forecast_results.to_csv(
    "results/forecast_comparison.csv",
    index=False
)

print("\nFORECAST COMPARISON SAVED SUCCESSFULLY")

# Plot actual vs predicted demand
plt.figure(figsize=(12, 6))

plt.plot(
    forecast_results["day"],
    forecast_results["actual_demand"],
    label="Actual Demand"
)

plt.plot(
    forecast_results["day"],
    forecast_results["random_forest"],
    label="Random Forest"
)

plt.plot(
    forecast_results["day"],
    forecast_results["moving_average"],
    label="Moving Average"
)

plt.title("Actual vs Predicted Factory Demand")
plt.xlabel("Day")
plt.ylabel("Demand (Units)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# ==========================================
# 5-DAY DEMAND FORECASTING MODEL
# ==========================================

# 1. Create a target representing total demand
# over the NEXT 5 days

df["demand_next_5_days"] = sum(
    df["demand"].shift(-day)
    for day in range(1, 6)
)

df["demand_next_2_days"] = sum(
    df["demand"].shift(-day)
    for day in range(1, 3)
)
# Remove the last 5 rows because their
# complete future demand is not available

forecast_df = df.dropna(
    subset=["demand_next_5_days"]
).copy()


# 2. Select input features and target

X_5day = forecast_df[features]

y_5day = forecast_df["demand_next_5_days"]


# 3. Split data chronologically with a 5-day gap

split_5day = int(len(forecast_df) * 0.8)

train_end = split_5day - 5

X_train_5day = X_5day.iloc[:train_end]
X_test_5day = X_5day.iloc[split_5day:]

y_train_5day = y_5day.iloc[:train_end]
y_test_5day = y_5day.iloc[split_5day:]


# 4. Create and train a new Random Forest model

model_5day = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_5day.fit(X_train_5day, y_train_5day)


# 5. Predict total demand for the next 5 days

predictions_5day = model_5day.predict(X_test_5day)

# BASELINE 5-DAY FORECASTS

naive_5day = X_test_5day["demand_lag_1"] * 5

moving_average_5day = (
    X_test_5day["rolling_mean_7"] * 5
)

# COMPARE ALL THREE MODELS

print("\n5-DAY MODEL COMPARISON")

for name, prediction in [
    ("Random Forest", predictions_5day),
    ("Naive Forecast", naive_5day),
    ("Moving Average", moving_average_5day)
]:

    comparison_mae = mean_absolute_error(
        y_test_5day, prediction
    )

    comparison_rmse = np.sqrt(
        mean_squared_error(y_test_5day, prediction)
    )

    print(f"\n{name}")
    print("MAE:", comparison_mae)
    print("RMSE:", comparison_rmse)


# 6. Evaluate the model

mae_5day = mean_absolute_error(
    y_test_5day,
    predictions_5day
)

rmse_5day = np.sqrt(
    mean_squared_error(y_test_5day, predictions_5day)
)


print("\n5-DAY FORECASTING RESULTS")

print("MAE:", mae_5day)
print("RMSE:", rmse_5day)


# 7. Compare actual and predicted demand

comparison_5day = pd.DataFrame({
    "Actual_5_Day_Demand": y_test_5day.values,
    "Predicted_5_Day_Demand": predictions_5day
})

print("\n5-DAY DEMAND COMPARISON")
print(comparison_5day.head(10))

# TWO-DAY FORECASTING DATASET

forecast_df_2day = df.dropna(
    subset=["demand_next_2_days"]
).copy()

X_2day = forecast_df_2day[features]
y_2day = forecast_df_2day["demand_next_2_days"]

# Chronological train-test split
split_2day = int(len(forecast_df_2day) * 0.8)
train_end_2day = split_2day - 2

# Separate training and test data
X_train_2day = X_2day.iloc[:train_end_2day]
X_test_2day = X_2day.iloc[split_2day:]

y_train_2day = y_2day.iloc[:train_end_2day]
y_test_2day = y_2day.iloc[split_2day:]

# Split training data for safety-stock calibration
calibration_split = int(len(X_train_2day) * 0.8)

X_fit = X_train_2day.iloc[:calibration_split]
X_calibration = X_train_2day.iloc[calibration_split:]

y_fit = y_train_2day.iloc[:calibration_split]
y_calibration = y_train_2day.iloc[calibration_split:]

# Train model
model_2day = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_2day.fit(X_fit, y_fit)

# Calculate calibration forecast errors
calibration_predictions = model_2day.predict(X_calibration)

forecast_errors = (
    y_calibration.to_numpy() - calibration_predictions
)

# Calculate safety stock
safety_stock = max(
    0,
    np.quantile(forecast_errors, 0.95)
)

# Evaluate on untouched test data
predictions_2day = model_2day.predict(X_test_2day)

print("\nTWO-DAY FORECASTING RESULTS")
print("MAE:", mean_absolute_error(y_test_2day, predictions_2day))
print("RMSE:", np.sqrt(mean_squared_error(y_test_2day, predictions_2day)))

print("\nML SAFETY STOCK:", safety_stock)


# Evaluate
print("\nTWO-DAY FORECASTING RESULTS")

print(
    "MAE:",
    mean_absolute_error(y_test_2day, predictions_2day)
)

print(
    "RMSE:",
    np.sqrt(
        mean_squared_error(y_test_2day, predictions_2day)
    )
)