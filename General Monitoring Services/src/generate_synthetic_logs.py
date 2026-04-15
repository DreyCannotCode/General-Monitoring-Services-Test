from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_logs(
    output_csv: str = "data/logs_labeled.csv",
    n_assets: int = 5,
    hours_per_asset: int = 24 * 60,  # 60 days hourly
    base_failures_per_asset: int = 3,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)

    rows = []
    asset_catalog = [
        "PERIPHERAL_01",
        "CHAIR_01",
        "MONITOR_01",
        "PRINTER_01",
        "ROUTER_01",
    ]

    for asset_idx in range(n_assets):
        asset_id = asset_catalog[asset_idx] if asset_idx < len(asset_catalog) else f"ASSET_{asset_idx+1:02d}"

        # start time for this asset
        start_time = pd.Timestamp("2025-11-10")
        timestamps = [start_time + pd.Timedelta(hours=h) for h in range(hours_per_asset)]

        # baseline metrics
        m1 = rng.normal(loc=50, scale=5, size=hours_per_asset)
        m2 = rng.normal(loc=70, scale=7, size=hours_per_asset)
        m3 = rng.normal(loc=30, scale=4, size=hours_per_asset)

        # pick some failure times (indices) for this asset
        # ensure they are not too close to the edges
        possible_idxs = np.arange(24, hours_per_asset - 24)
        n_fail = base_failures_per_asset
        if n_fail > len(possible_idxs):
            n_fail = max(1, len(possible_idxs) // 10)

        failure_indices = sorted(rng.choice(possible_idxs, size=n_fail, replace=False))

        will_fail_24h = np.zeros(hours_per_asset, dtype=int)

        for f_idx in failure_indices:
            # mark 24h window before failure as 1
            start_idx = max(0, f_idx - 24)
            will_fail_24h[start_idx:f_idx] = 1

            # make metrics drift worse before failure
            drift = np.linspace(0, 15, f_idx - start_idx)
            m1[start_idx:f_idx] += drift
            m2[start_idx:f_idx] += drift * 0.8
            m3[start_idx:f_idx] += drift * 1.2

            # optional: add a sudden spike at failure time
            m1[f_idx] += 20
            m2[f_idx] += 25
            m3[f_idx] += 15

        for t, v1, v2, v3, y in zip(timestamps, m1, m2, m3, will_fail_24h):
            rows.append(
                {
                    "timestamp": t.isoformat(),
                    "asset_id": asset_id,
                    "metric_1": float(v1),
                    "metric_2": float(v2),
                    "metric_3": float(v3),
                    "will_fail_24h": int(y),
                }
            )

    df = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} rows to {output_csv}")


if __name__ == "__main__":
    generate_synthetic_logs()