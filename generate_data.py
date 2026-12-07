from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
def main():
    rng = np.random.default_rng(42)
    n = 1500
    age = rng.integers(21, 66, n)
    income = np.clip(rng.normal(52000, 19000, n), 12000, 160000).round().astype(int)
    loan = np.clip(rng.normal(220000, 110000, n), 20000, 800000).round().astype(int)
    debt = np.clip(rng.normal(90000, 65000, n), 0, 500000).round().astype(int)
    job_years = np.clip(rng.normal(6, 4, n), 0, 35).round(1)
    delays = rng.poisson(1.2, n).clip(0, 12)
    history = np.clip(rng.normal(5, 3, n), 0, 25).round(1)
    savings = np.clip(rng.normal(80000, 65000, n), 0, 500000).round().astype(int)
    loans = rng.integers(0, 5, n)
    employment = rng.choice(["Salaried", "Self-employed", "Contract"], n, p=[.62,.25,.13])
    dti = (debt + loan * .08) / np.maximum(income, 1)
    score = (1 + (income-50000)/35000 + job_years/8 + history/9 + savings/120000
             - delays*.62 - dti*1.8 - loans*.35 - (employment=="Contract")*.25
             + rng.normal(0,1.15,n))
    df = pd.DataFrame({
        "age":age, "monthly_income":income, "loan_amount":loan, "existing_debt":debt,
        "employment_years":job_years, "payment_delays":delays,
        "credit_history_years":history, "savings_balance":savings,
        "existing_loans":loans, "employment_type":employment,
        "creditworthy":(score > .55).astype(int)
    })
    (ROOT/"data").mkdir(exist_ok=True)
    df.to_csv(ROOT/"data"/"credit_data.csv", index=False)
    print(f"Generated {len(df)} synthetic records.")
if __name__ == "__main__": main()
