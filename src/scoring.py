# src/scoring.py

def score_customers(model, X):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    return predictions, probabilities