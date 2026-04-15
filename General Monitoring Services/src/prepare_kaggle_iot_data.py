"""Prepare the Kaggle IoT Failure Prediction dataset for this project.

This keeps the real telemetry columns and adds a compatibility view so the
existing dashboard/training flow can use the data without relying on the
synthetic injected logs.

Notes
-----
- `timestamp` is represented as an observation label (`obs_00001`, etc.)
  because the Kaggle file does not include real timestamps.
- `will_fail_24h` is a compatibility proxy derived from `Failure_Type != 0`.
  It means "failure flagged" rather than a literal 24-hour horizon.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def prepare_dataset(
    input_csv: str = "data/IoT_Failure_Prediction_Dataset.csv",
    output_csv: str = "data/IoT_Failure_Prediction_Mapped.csv",
) -> pd.DataFrame:
    df = pd.read_csv(input_csv)

    mapped = pd.DataFrame(
        {
            "timestamp": [f"obs_{index:05d}" for index in range(1, len(df) + 1)],
            "asset_id": "DEVICE_" + df["Device_ID"].astype(str),
            "metric_1": df["Temperature (°C)"],
            "metric_2": df["Memory_Usage (%)"],
            "metric_3": df["Error_Count"],
            "cpu_usage": df["CPU_Usage (%)"],
            "battery_level": df["Battery_Level (%)"],
            "network_latency": df["Network_Latency (ms)"],
            "packet_loss": df["Packet_Loss (%)"],
            "uptime_hours": df["Uptime (hrs)"],
            "workload_intensity": df["Workload_Intensity"],
            "failure_type_label": df["Failure_Type"].map(lambda value: f"type_{value}"),
            "will_fail_24h": (df["Failure_Type"] != 0).astype(int),
        }
    )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(output_path, index=False)
    return mapped


if __name__ == "__main__":
    prepared = prepare_dataset()
    print(f"Prepared {len(prepared)} rows -> data/IoT_Failure_Prediction_Mapped.csv")
    print(prepared.head())
