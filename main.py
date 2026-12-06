
import random
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.simulation import run_simulation
from src.demand_generator import generate_demand


# ------------------------------------------------
# 1. LOAD HISTORICAL DATA AND TRAIN ML MODEL
# ------------------------------------------------

df = pd.read_csv("results/simulation_history.csv")

df = df.sort_values("day").copy()

features = [
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "rolling_mean_7",
    "rolling_mean_14"
]

df["demand_lag_1"] = df["demand"].shift(1)
df["demand_lag_7"] = df["demand"].shift(7)
df["demand_lag_14"] = df["demand"].shift(14)

df["rolling_mean_7"] = (
    df["demand"].shift(1).rolling(7).mean()
)

df["rolling_mean_14"] = (
    df["demand"].shift(1).rolling(14).mean()
)

df["demand_next_2_days"] = (
    df["demand"].shift(-1) +
    df["demand"].shift(-2)
)

forecast_df = df.dropna().copy()

X = forecast_df[features]
y = forecast_df["demand_next_2_days"]

split = int(len(forecast_df) * 0.8)
train_end = split - 2

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

calibration_split = int(len(X_train) * 0.8)

X_fit = X_train.iloc[:calibration_split]
y_fit = y_train.iloc[:calibration_split]

X_calibration = X_train.iloc[calibration_split:]
y_calibration = y_train.iloc[calibration_split:]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_fit, y_fit)

calibration_predictions = model.predict(X_calibration)

forecast_errors = (
    y_calibration.to_numpy() - calibration_predictions
)

safety_stock = max(
    0,
    np.quantile(forecast_errors, 0.95)
)

print("ML SAFETY STOCK:", round(safety_stock, 2))


# ------------------------------------------------
# 2. GENERATE DEMAND FOR SIMULATION
# ------------------------------------------------

random.seed(42)

demand_data = generate_demand(
    days=365,
    baseline_demand=20
)


# ------------------------------------------------
# 3. GENERATE DAILY ML REORDER POINTS
# ------------------------------------------------

observed_history = df["demand"].tolist()[-14:]

reorder_points = []

for demand in demand_data:

    # Observe today's demand
    observed_history.append(demand)

    # Build features using only observed demand
    feature_row = pd.DataFrame([{
        "demand_lag_1": observed_history[-1],
        "demand_lag_7": observed_history[-7],
        "demand_lag_14": observed_history[-14],
        "rolling_mean_7": np.mean(observed_history[-7:]),
        "rolling_mean_14": np.mean(observed_history[-14:])
    }])

    predicted_demand = model.predict(feature_row)[0]

    current_rop = predicted_demand + safety_stock

    reorder_points.append(current_rop)


# ------------------------------------------------
# 4. FACTORY CONFIGURATION
# ------------------------------------------------

parameters = {
    "initial_inventory": 100,
    "daily_demand": 20,
    "lead_time": 2,
    "order_quantity": 100,
    "holding_cost": 2,
    "ordering_cost": 500,
    "stockout_penalty": 50,
    "reorder_point": 40,
    "demand_data": demand_data
}


# ------------------------------------------------
# 5. RUN TRADITIONAL SIMULATION
# ------------------------------------------------

traditional_parameters = parameters.copy()

traditional_parameters["output_file"] = (
    "results/traditional_history.csv"
)

traditional_results = run_simulation(
    traditional_parameters
)


# ------------------------------------------------
# 6. RUN ML-BASED SIMULATION
# ------------------------------------------------

ml_parameters = parameters.copy()

ml_parameters["reorder_points"] = reorder_points

ml_parameters["output_file"] = (
    "results/ml_history.csv"
)

ml_results = run_simulation(ml_parameters)


# ------------------------------------------------
# 7. COMPARE RESULTS
# ------------------------------------------------

def calculate_fill_rate(results, demand_data):

    total_demand = sum(demand_data)

    fulfilled = total_demand - results["total_lost_sales"]

    return (fulfilled / total_demand) * 100


def calculate_average_inventory(results):

    history = results["history"]

    return np.mean([
        record["on_hand"] for record in history
    ])


print("\n========== FINAL COMPARISON ==========")

print("\nMETRIC                 TRADITIONAL       ML")

print(
    f"Total Cost             "
    f"{traditional_results['total_cost']:12.2f} "
    f"{ml_results['total_cost']:12.2f}"
)

print(
    f"Lost Sales             "
    f"{traditional_results['total_lost_sales']:12.2f} "
    f"{ml_results['total_lost_sales']:12.2f}"
)

print(
    f"Holding Cost           "
    f"{traditional_results['total_holding_cost']:12.2f} "
    f"{ml_results['total_holding_cost']:12.2f}"
)

print(
    f"Ordering Cost          "
    f"{traditional_results['total_ordering_cost']:12.2f} "
    f"{ml_results['total_ordering_cost']:12.2f}"
)

print(
    f"Stockout Cost          "
    f"{traditional_results['total_stockout_cost']:12.2f} "
    f"{ml_results['total_stockout_cost']:12.2f}"
)

print(
    f"Average Inventory      "
    f"{calculate_average_inventory(traditional_results):12.2f} "
    f"{calculate_average_inventory(ml_results):12.2f}"
)

print(
    f"Fill Rate (%)          "
    f"{calculate_fill_rate(traditional_results, demand_data):12.2f} "
    f"{calculate_fill_rate(ml_results, demand_data):12.2f}"
)

print("\nSimulation completed!")
