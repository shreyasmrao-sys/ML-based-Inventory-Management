import pandas as pd
import matplotlib.pyplot as plt

# Load inventory simulation data
df = pd.read_csv("results/simulation_history.csv")

print(df.head())

# Display column names
print("Columns:", df.columns)

# Number of rows and columns
print("Dataset size:", df.shape)

# Understand data types and missing values
print(df.info())

# Statistical summary
print(df.describe())

# Total demand
print("Total demand:", df["demand"].sum())

# Total fulfilled demand
print("Total fulfilled:", df["fulfilled"].sum())

# Total lost sales
print("Total lost sales:", df["lost_sales"].sum())

# Average inventory
print("Average inventory:", df["on_hand"].mean())

# Maximum inventory
print("Maximum inventory:", df["on_hand"].max())

# Minimum inventory
print("Minimum inventory:", df["on_hand"].min())

# Number of stockout days
print("Stockout days:", (df["lost_sales"] > 0).sum())

fill_rate = (
    df["fulfilled"].sum() / df["demand"].sum()
) * 100

print("Fill rate:", round(fill_rate, 2), "%")

plt.plot(df["day"], df["on_hand"], marker="o")

plt.title("Daily On-Hand Inventory")
plt.xlabel("Day")
plt.ylabel("Inventory Units")

plt.grid()
plt.show()

plt.plot(df["day"], df["demand"], label="Demand")
plt.plot(df["day"], df["fulfilled"], label="Fulfilled")

plt.title("Demand vs Fulfilled Demand")
plt.xlabel("Day")
plt.ylabel("Units")

plt.legend()
plt.grid()
plt.show()

plt.plot(df["day"], df["inventory_position"], marker="o")

plt.title("Daily Inventory Position")
plt.xlabel("Day")
plt.ylabel("Inventory Position")

plt.grid()
plt.show()

plt.bar(df["day"], df["order_placed"])

plt.title("Daily Replenishment Orders")
plt.xlabel("Day")
plt.ylabel("Order Quantity")

plt.grid(axis="y")
plt.show()

# Identify days with stockouts

stockout_days = df[df["lost_sales"] > 0]

print("\nSTOCKOUT ANALYSIS")

print(stockout_days[
    ["day", "demand", "fulfilled",
     "lost_sales", "on_hand", "on_order"]
])

# Find the day with the lowest inventory

lowest_inventory = df["on_hand"].idxmin()

print("\nLOWEST INVENTORY DAY")

print(df.loc[lowest_inventory])