import numpy as np
import pandas as pd

from modelling.model import fit_logistic, predict
from testing.metrics import accuracy, precision, recall


def evaluation(data, train_ratio=0.8, rolling_window=20):

    data = data.sort_values("Date").reset_index(drop=True)

    # Automatically identify features
    features = [
        col for col in data.columns
        if col not in ["Date", "y"]
    ]

    X = data[features].to_numpy(dtype=float)
    y = data["y"].to_numpy(dtype=float)

    cut = int(len(data) * train_ratio)

    actuals = []
    predictions = []

    # Daily expanding-window Walk-forward
    for i in range(cut, len(data)):

        X_train = X[:i]
        y_train = y[:i]

        X_test = X[i:i+1]
        actual = y[i]

        # Skip missing target
        if np.isnan(actual):
            continue

        # Standardisation
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)
        std[std == 0] = 1

        X_train = (X_train - mean) / std
        X_test = (X_test - mean) / std

        # Train and predict
        w, b, loss = fit_logistic(X_train, y_train)
        pred = predict(X_test, w, b)[0]

        actuals.append(actual)
        predictions.append(pred)

    actuals = np.array(actuals)
    predictions = np.array(predictions)

    # Overall metrics
    overall = {
        "accuracy": round(float(accuracy(actuals, predictions)) * 100, 2),
        "precision": round(float(precision(actuals, predictions)) * 100, 2),
        "recall": round(float(recall(actuals, predictions)) * 100, 2)
    }

    # Recent metrics
    recent_actuals = actuals[-rolling_window:]
    recent_predictions = predictions[-rolling_window:]

    recent = {
        "accuracy": round(float(accuracy(recent_actuals, recent_predictions)) * 100, 2),
        "precision": round(float(precision(recent_actuals, recent_predictions)) * 100, 2),
        "recall": round(float(recall(recent_actuals, recent_predictions)) * 100, 2)
    }

    return {
        "overall": overall,
        "recent": recent
    }
