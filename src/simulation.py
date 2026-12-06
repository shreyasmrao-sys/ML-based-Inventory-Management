import csv
import os


def run_simulation(parameters):

    # Extract factory parameters
    initial_inventory = parameters["initial_inventory"]
    lead_time = parameters["lead_time"]
    order_quantity = parameters["order_quantity"]
    holding_cost = parameters["holding_cost"]
    ordering_cost = parameters["ordering_cost"]
    stockout_penalty = parameters["stockout_penalty"]
    reorder_point = parameters.get("reorder_point", 0)
    reorder_points = parameters.get("reorder_points")
    demand_data = parameters["demand_data"]

    # Initial state
    inventory = initial_inventory
    day = 1
    orders = []
    history = []

    # Cost trackers
    total_lost_sales = 0
    total_holding_cost = 0
    total_ordering_cost = 0
    total_stockout_cost = 0

    # Simulation loop
    for day_index, demand in enumerate(demand_data):

        # Receive deliveries
        for order in orders[:]:
            if order[0] == day:
                inventory += order[1]
                orders.remove(order)

        # Fulfil demand
        fulfilled = min(demand, inventory)
        lost_sales = demand - fulfilled
        inventory -= fulfilled

        total_lost_sales += lost_sales

        # Inventory position
        on_order = sum(order[1] for order in orders)
        inventory_position = inventory + on_order

        # Reorder decision
        order_placed = 0

        # Select fixed or daily ML-based reorder point
        if reorder_points is not None:
            current_reorder_point = reorder_points[day_index]
        else:
            current_reorder_point = reorder_point

        if inventory_position <= current_reorder_point:
            orders.append([day + lead_time, order_quantity])
            order_placed = order_quantity
            
            

        on_order = sum(order[1] for order in orders)
        inventory_position = inventory + on_order

        # Daily costs
        daily_holding_cost = inventory * holding_cost
        daily_ordering_cost = (
            ordering_cost if order_placed > 0 else 0
        )
        daily_stockout_cost = lost_sales * stockout_penalty

        total_holding_cost += daily_holding_cost
        total_ordering_cost += daily_ordering_cost
        total_stockout_cost += daily_stockout_cost

        # Record daily data
        day_record = {
            "day": day,
            "demand": demand,
            "fulfilled": fulfilled,
            "lost_sales": lost_sales,
            "on_hand": inventory,
            "on_order": on_order,
            "inventory_position": inventory_position,
            "order_placed": order_placed,
            "holding_cost": daily_holding_cost,
            "ordering_cost": daily_ordering_cost,
            "stockout_cost": daily_stockout_cost,
            "reorder_point": current_reorder_point
        }

        history.append(day_record)

        day += 1

    # Final cost
    total_cost = (
        total_holding_cost
        + total_ordering_cost
        + total_stockout_cost
    )

    # Export data
    output_file = parameters.get(
            "output_file",
            "results/simulation_history.csv"
    )

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(
        output_file,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    # Return results to main.py
    return {
        "history": history,
        "total_lost_sales": total_lost_sales,
        "total_holding_cost": total_holding_cost,
        "total_ordering_cost": total_ordering_cost,
        "total_stockout_cost": total_stockout_cost,
        "total_cost": total_cost
    }