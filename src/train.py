import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


DATA_PATH = "data/energy.csv"
MODEL_PATH = "models/model.pkl"


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    # Example feature engineering for time-series
    df["hour"] = pd.to_datetime(df["datetime"]).dt.hour
    df["dayofweek"] = pd.to_datetime(df["datetime"]).dt.dayofweek
    df["lag_1"] = df["load"].shift(1)
    df["rolling_mean_3"] = df["load"].rolling(window=3).mean()

    df = df.dropna()
    return df


def train_model(X, y):
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    model.fit(X, y)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("Model Evaluation:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Performing feature engineering...")
    df = feature_engineering(df)

    X = df[["hour", "dayofweek", "lag_1", "rolling_mean_3"]]
    y = df["load"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate_model(model, X_test, y_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
