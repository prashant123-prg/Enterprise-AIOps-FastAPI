import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import MODEL_DIR, REPORT_DIR, TARGET_COLUMNS
from app.data_utils import load_clean_data

warnings.filterwarnings("ignore", category=UserWarning)

DROP_FEATURES = set(TARGET_COLUMNS + ["timestamp", "record_id", "server_id", "log_message"])


def add_time_features(df):
    result = df.copy()
    result["hour_utc"] = result["timestamp"].dt.hour
    result["day_of_week_utc"] = result["timestamp"].dt.dayofweek
    return result


def make_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def chronological_split(frame, target):
    """Train before the 80th-percentile timestamp; leave a 30-minute boundary gap."""
    cutoff = frame["timestamp"].quantile(0.80)
    train_mask = frame["timestamp"] < (cutoff - pd.Timedelta(minutes=30))
    test_mask = frame["timestamp"] >= cutoff
    train = frame.loc[train_mask].copy()
    test = frame.loc[test_mask].copy()
    train = train.dropna(subset=[target])
    test = test.dropna(subset=[target])
    return train, test, str(cutoff)


def train_classifier(df, target, model_name, estimator):
    frame = df.dropna(subset=[target]).copy()
    if target == "incident_next_30m":
        # Early warning is evaluated only on rows that are currently normal.
        frame = frame.loc[frame["is_anomaly"] == 0].copy()

    train, test, cutoff = chronological_split(frame, target)
    if train.empty or test.empty:
        raise ValueError(f"Not enough chronological data to train {target}")

    feature_frame = add_time_features(train)
    test_features = add_time_features(test)
    feature_columns = [
        c for c in feature_frame.columns
        if c not in DROP_FEATURES
    ]
    X_train = feature_frame[feature_columns]
    X_test = test_features[feature_columns]
    y_train = train[target]
    y_test = test[target]

    # Keep tree-model training responsive on a laptop. Sampling happens only
    # inside the training period; the chronological test set remains untouched.
    if isinstance(estimator, RandomForestClassifier):
        sampled_indices = []
        for _, class_rows in train.groupby(target):
            sampled_indices.extend(class_rows.sample(
                n=min(len(class_rows), 12000), random_state=42
            ).index.tolist())
        X_train = X_train.loc[sampled_indices]
        y_train = y_train.loc[sampled_indices]

    # A simple majority-class baseline provides a minimum comparison.
    majority_class = y_train.mode().iloc[0]
    baseline = np.full(len(y_test), majority_class)

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", estimator),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    labels_raw = sorted(pd.unique(y_train).tolist(), key=lambda value: str(value))
    labels = [str(value) for value in labels_raw]
    report = {
        "target": target,
        "model": model_name,
        "cutoff_timestamp_utc": cutoff,
        "train_rows": len(train),
        "model_fit_rows": len(X_train),
        "test_rows": len(test),
        "feature_count": len(feature_columns),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "majority_baseline_macro_f1": float(f1_score(y_test, baseline, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels_raw).tolist(),
        "confusion_matrix_labels": labels,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "features": feature_columns,
        "target": target,
    }, MODEL_DIR / f"{target}.joblib")
    return report


def train_forecaster(df, target_column, model_name):
    """Predict the value six 5-minute observations ahead on the same server."""
    frame = df.sort_values(["server_id", "timestamp"]).copy()
    grouped = frame.groupby("server_id", sort=False)
    future_value = grouped[target_column].shift(-6)
    future_time = grouped["timestamp"].shift(-6)
    frame[f"future_{target_column}"] = future_value
    frame["future_timestamp"] = future_time

    # Require exactly 30 minutes between current and future observation.
    valid_horizon = (
        frame["future_timestamp"] - frame["timestamp"]
    ) == pd.Timedelta(minutes=30)
    frame = frame.loc[valid_horizon & frame[f"future_{target_column}"].notna()].copy()
    target = f"future_{target_column}"

    cutoff = frame["timestamp"].quantile(0.80)
    train = frame.loc[frame["timestamp"] < cutoff - pd.Timedelta(minutes=30)].copy()
    test = frame.loc[frame["timestamp"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError(f"Not enough data to forecast {target_column}")

    train = add_time_features(train)
    test = add_time_features(test)
    feature_columns = [c for c in train.columns if c not in DROP_FEATURES
                       and c not in {target, "future_timestamp"}]
    X_train, X_test = train[feature_columns], test[feature_columns]
    y_train, y_test = train[target], test[target]
    if len(X_train) > 12000:
        sampled = train.sample(n=12000, random_state=42).index
        X_train = X_train.loc[sampled]
        y_train = y_train.loc[sampled]

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", RandomForestRegressor(
            n_estimators=20, max_depth=10, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        )),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    report = {
        "target": target_column,
        "forecast_horizon": "30 minutes",
        "model": model_name,
        "cutoff_timestamp_utc": str(cutoff),
        "train_rows": len(train),
        "model_fit_rows": len(X_train),
        "test_rows": len(test),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
    }
    joblib.dump({
        "pipeline": pipeline,
        "features": feature_columns,
        "target": target,
    }, MODEL_DIR / f"forecast_{target_column}.joblib")
    return report


def train_all_models():
    df = load_clean_data()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [
        ("is_anomaly", "LogisticRegression", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
        ("incident_type", "RandomForestClassifier", RandomForestClassifier(
            n_estimators=35, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )),
        ("incident_severity", "RandomForestClassifier", RandomForestClassifier(
            n_estimators=35, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )),
        ("incident_next_30m", "LogisticRegression", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ]

    results = {"classification": {}, "forecasting": {}}
    for target, name, estimator in tasks:
        print(f"Training {target} ...")
        results["classification"][target] = train_classifier(df, target, name, estimator)

    for column in ["cpu_usage_pct", "memory_usage_pct"]:
        print(f"Training 30-minute forecast for {column} ...")
        results["forecasting"][column] = train_forecaster(
            df, column, "RandomForestRegressor"
        )

    (REPORT_DIR / "model_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"Training finished. Metrics saved to {REPORT_DIR / 'model_metrics.json'}")
    return results


if __name__ == "__main__":
    train_all_models()
