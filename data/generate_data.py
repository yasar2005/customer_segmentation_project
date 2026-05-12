import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

data = pd.DataFrame({
    "customer_id": range(1, n + 1),
    "age": np.random.randint(18, 70, n),
    "annual_income": np.random.randint(20000, 120000, n),
    "spending_score": np.random.randint(1, 100, n),       # 1-100 loyalty/spending score
    "purchase_frequency": np.random.randint(1, 50, n),    # purchases per year
    "avg_order_value": np.round(np.random.uniform(20, 500, n), 2),
    "gender": np.random.choice(["Male", "Female"], n),
    "region": np.random.choice(["North", "South", "East", "West"], n),
})

data.to_csv("data/customers.csv", index=False)
print("Dataset saved to data/customers.csv")
