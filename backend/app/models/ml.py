import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from app.features.engineering import FEATURE_COLUMNS

MODEL_DIR = "storage/models"


def train_models(df: pd.DataFrame) -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)

    data = df.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
    X = data[FEATURE_COLUMNS]
    y = data["target"].astype(int)

    if len(data) < 300:
        raise ValueError("Not enough rows to train. Ingest more historical data.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=False
    )

    models = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=7,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
    except Exception:
        pass

    report = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)[:, 1]
        else:
            proba = preds

        path = f"{MODEL_DIR}/{name}.joblib"
        joblib.dump(model, path)

        report[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "model_path": path,
            "latest_probability": float(proba[-1]),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }

    return report


def latest_ml_signal(df: pd.DataFrame, model_name: str = "random_forest") -> dict:
    path = f"{MODEL_DIR}/{model_name}.joblib"

    if not os.path.exists(path):
        train_models(df)

    model = joblib.load(path)
    latest = df.dropna(subset=FEATURE_COLUMNS).iloc[-1:]
    X = latest[FEATURE_COLUMNS]

    probability = float(model.predict_proba(X)[0][1])
    signal = int(probability >= 0.55)

    reasons = {
        "price_above_sma_200": int(latest["price_above_sma_200"].iloc[0]),
        "rsi_14": float(latest["rsi_14"].iloc[0]),
        "macd_above_signal": bool(latest["macd"].iloc[0] > latest["macd_signal"].iloc[0]),
        "volume_spike_ratio": float(latest["volume_spike_ratio"].iloc[0]),
    }

    return {
        "model": model_name,
        "signal": signal,
        "confidence": probability,
        "timestamp": str(latest["timestamp"].iloc[0]),
        "close": float(latest["close"].iloc[0]),
        "reason_features": reasons,
    }


def add_historical_ml_signals(
    df: pd.DataFrame,
    model_name: str = "random_forest",
    threshold: float = 0.55,
) -> pd.DataFrame:
    """
    Time-series-safe historical ML strategy.

    It trains on the first 70% of rows and only backtests on the final 30%.
    This avoids training on future data for the evaluated region.
    """
    data = df.dropna(subset=FEATURE_COLUMNS + ["target"]).copy().reset_index(drop=True)

    if len(data) < 300:
        raise ValueError("Not enough rows for historical ML backtest.")

    split_idx = int(len(data) * 0.70)

    train = data.iloc[:split_idx].copy()
    test = data.iloc[split_idx:].copy()

    X_train = train[FEATURE_COLUMNS]
    y_train = train["target"].astype(int)
    X_test = test[FEATURE_COLUMNS]

    if model_name == "logistic_regression":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        )
    elif model_name == "xgboost":
        try:
            from xgboost import XGBClassifier

            model = XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
            )
        except Exception:
            model = RandomForestClassifier(
                n_estimators=250,
                max_depth=7,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced",
            )
    else:
        model = RandomForestClassifier(
            n_estimators=250,
            max_depth=7,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    test["signal"] = (probabilities >= threshold).astype(int)
    test["ml_probability"] = probabilities

    return test.reset_index(drop=True)