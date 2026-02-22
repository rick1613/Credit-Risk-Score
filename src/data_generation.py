from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(42)


def generate_synthetic_credit_data(
    n_users=2000,
    n_months=18
):
    records = []

    for user_id in range(1, n_users + 1):

        base_income = np.random.randint(20000, 150000)
        income_volatility = np.random.uniform(0.05, 0.6)

        savings_balance = np.random.uniform(
            1.5, 4.0
        ) * base_income

        credit_utilization = np.random.uniform(0.1, 0.4)

        for month in range(1, n_months + 1):

            variable_income = np.random.normal(
                0, base_income * income_volatility * 0.3
            )
            total_income = max(
                10000, base_income + variable_income
            )

            rent = total_income * np.random.uniform(0.25, 0.4)
            food = total_income * np.random.uniform(0.08, 0.15)
            travel = total_income * np.random.uniform(0.03, 0.12)
            discretionary = total_income * np.random.uniform(0.05, 0.2)

            emi_amount = total_income * np.random.uniform(0.15, 0.45)
            subscription_amount = np.random.uniform(300, 5000)

            emergency_expense = 0
            if np.random.rand() < 0.08:
                emergency_expense = np.random.uniform(5000, 50000)

            total_expenses = (
                rent + food + travel +
                discretionary + emi_amount +
                subscription_amount + emergency_expense
            )

            savings_balance += total_income - total_expenses
            savings_balance = max(0, savings_balance)

            credit_utilization += np.random.normal(
                0.02 if savings_balance < total_income else -0.01,
                0.05
            )
            credit_utilization = np.clip(
                credit_utilization, 0.05, 0.95
            )

            payment_delay_days = 0
            if credit_utilization > 0.7 or savings_balance < total_income:
                payment_delay_days = np.random.randint(1, 30)

            records.append({
                "user_id": user_id,
                "month": month,
                "monthly_income_fixed": base_income,
                "monthly_income_variable": variable_income,
                "total_income": total_income,
                "income_volatility": income_volatility,
                "rent_expense": rent,
                "food_expense": food,
                "travel_expense": travel,
                "discretionary_expense": discretionary,
                "emi_amount": emi_amount,
                "subscription_amount": subscription_amount,
                "emergency_expense": emergency_expense,
                "credit_utilization": credit_utilization,
                "payment_delay_days": payment_delay_days,
                "savings_balance": savings_balance
            })

    return pd.DataFrame(records)



def label_financial_stress(df, horizon=3):
    df = df.sort_values(["user_id", "month"])

    stress_scores = []

    for user_id, group in df.groupby("user_id"):
        group = group.reset_index(drop=True)

        for i in range(len(group)):
            future = group.iloc[i + 1:i + 1 + horizon]

            if len(future) < horizon:
                stress_scores.append(np.nan)
                continue

            score = (
                future["credit_utilization"].mean() * 40
                + (future["emi_amount"] / future["total_income"]).mean() * 30
                + future["payment_delay_days"].mean() * 0.5
                + (future["emergency_expense"] > 0).sum() * 10
            )

            stress_scores.append(score)

    df["stress_score"] = stress_scores

    df["risk_label"] = pd.cut(
        df["stress_score"],
        bins=[-1, 35, 60, 100],
        labels=["Low", "Medium", "High"]
    )

    return df





if __name__ == "__main__":
    df = generate_synthetic_credit_data()
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "synthetic_credit_data.csv", index=False)
