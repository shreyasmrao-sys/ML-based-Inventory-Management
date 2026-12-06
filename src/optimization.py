
import numpy as np


def calculate_safety_stock(forecast_errors, service_level=0.95):
    errors = np.array(forecast_errors)
    return max(0, np.quantile(errors, service_level))


def calculate_reorder_point(predicted_demand, safety_stock):
    return predicted_demand + safety_stock


def should_reorder(inventory_position, reorder_point):
    return inventory_position <= reorder_point
