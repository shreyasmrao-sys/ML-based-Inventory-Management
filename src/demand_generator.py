import random


def generate_demand(days, baseline_demand):

    demand_data = []

    # Weekly demand pattern
    weekly_pattern = [-2, -1, 0, 1, 2, 3, -3]

    for day in range(days):

        # 1. Seasonal variation
        seasonal_variation = weekly_pattern[day % 7]

        # 2. Gradual demand growth
        trend = day * 0.01

        # 3. Random variation
        random_variation = random.randint(-4, 4)

        # 4. Calculate total demand
        demand = (
            baseline_demand
            + seasonal_variation
            + trend
            + random_variation
        )

        # Demand cannot be negative
        demand = max(0, round(demand))

        demand_data.append(demand)

    return demand_data


# Test the generator when running this file directly
if __name__ == "__main__":

    demand = generate_demand(365, 20)

    print("Generated demand:", demand)
    print("Total demand:", sum(demand))
    print("Average demand:", sum(demand) / len(demand))