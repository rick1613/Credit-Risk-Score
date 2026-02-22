# src/feature_engineering.py

import pandas as pd


def create_ratio_features(df):

    df["emi_ratio"] = df["emi_amount"] / df["total_income"]

    df["expense_ratio"] = (
        df["rent_expense"]
        + df["food_expense"]
        + df["travel_expense"]
        + df["discretionary_expense"]
    ) / df["total_income"]

    df["savings_to_income"] = df["savings_balance"] / df["total_income"]

    return df


def create_behavioral_features(df):

    df = df.sort_values(["user_id", "month"])

    df["utilization_3m_avg"] = (
        df.groupby("user_id")["credit_utilization"]
        .transform(lambda x: x.rolling(3).mean())
    )

    df["delay_flag"] = (df["payment_delay_days"] > 5).astype(int)

    df["delay_3m_count"] = (
        df.groupby("user_id")["delay_flag"]
        .transform(lambda x: x.rolling(3).sum())
    )

    return df