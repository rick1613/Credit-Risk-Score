# src/modeling.py

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def train_models(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    logit = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    logit.fit(X_train, y_train)

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42
    )

    xgb.fit(X_train, y_train)

    return logit, xgb, X_test, y_test