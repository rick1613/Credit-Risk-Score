# src/eda.py

import pandas as pd


def basic_summary(df):
    """
    Returns shape and basic statistics of dataset.
    """
    summary = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "describe": df.describe()
    }
    return summary


def missing_summary(df):
    """
    Returns missing value counts and percentages.
    """
    missing = df.isnull().sum()
    percent = (missing / len(df)) * 100

    return pd.DataFrame({
        "missing_count": missing,
        "missing_percent": percent
    })


def risk_distribution(df, target_col="risk_encoded"):
    """
    Returns class distribution.
    """
    return df[target_col].value_counts(normalize=True)


def correlation_matrix(df):
    """
    Returns correlation matrix for numeric columns.
    """
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.corr()


def group_feature_means(df, group_col, feature_cols):
    """
    Returns mean feature values grouped by target.
    """
    return df.groupby(group_col)[feature_cols].mean()