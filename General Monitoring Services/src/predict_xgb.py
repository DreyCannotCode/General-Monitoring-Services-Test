import json
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier


MODEL_FEATURE_COLUMNS = [
    'metric_1',
    'metric_2',
    'metric_3',
    'cpu_usage',
    'battery_level',
    'network_latency',
    'packet_loss',
    'uptime_hours',
    'workload_intensity',
]


def load_xgb_model(model_path: str = "models/xgb_model.json") -> XGBClassifier:
    """Load the trained XGBoost model saved by train.py."""
    model = XGBClassifier()
    model.load_model(model_path)
    return model


def load_xgb_metadata(metadata_path: str = "models/xgb_metadata.json") -> dict[str, object]:
    metadata_file = Path(metadata_path)
    if not metadata_file.exists():
        return {}
    return json.loads(metadata_file.read_text(encoding="utf-8"))


def predict_from_csv(input_csv: str):
    """Load a CSV, run XGB predictions, and print failure risk."""
    df = pd.read_csv(input_csv)

    model = load_xgb_model()
    metadata = load_xgb_metadata()
    feature_cols = metadata.get("feature_columns", MODEL_FEATURE_COLUMNS)
    threshold = float(metadata.get("threshold", 0.5))
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0)

    preds = model.predict_proba(X)[:, 1]

    df["failure_risk"] = preds
    df["will_fail_predicted"] = (df["failure_risk"] >= threshold).astype(int)
    print(df[["timestamp", "asset_id", "failure_risk", "will_fail_predicted"]])
    
    df.to_csv("data/predictions_debug.csv", index=False)

if __name__ == "__main__":
    predict_from_csv("data/logs_labeled.csv")