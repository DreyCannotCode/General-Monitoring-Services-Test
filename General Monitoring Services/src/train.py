"""Training entry points for XGB and BiLSTM models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from src.data_loader import (
    chronological_train_test_split_df,
    load_csv,
    tail_validation_split,
    train_test_split_df,
)
from src.models import build_bilstm_model, build_xgb_model
from src.utils import classification_metrics, regression_metrics


def format_metrics(metrics: dict[str, float]) -> str:
    """Format metric dictionaries for concise console output."""
    return ", ".join(f"{name}={value:.3f}" for name, value in metrics.items())


def print_overfitting_check(model_name: str, train_score: float, test_score: float, metric_name: str = "F1") -> None:
    """Print a compact overfitting summary based on the train/test gap."""
    train_score = float(train_score)
    test_score = float(test_score)
    gap = train_score - test_score
    verdict = "Likely overfitting" if gap > 0.10 else "Looks okay"
    print(
        f"{model_name} overfitting check -> train {metric_name}={train_score:.3f}, "
        f"test {metric_name}={test_score:.3f}, gap={gap:.3f} ({verdict})"
    )


def select_binary_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    max_false_positive_rate: float = 0.50,
) -> tuple[float, dict[str, float]]:
    """Pick a decision threshold under a false-positive-rate cap when possible."""
    y_true_arr = np.asarray(y_true).astype(int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    negative_count = max(int((y_true_arr == 0).sum()), 1)

    best_threshold = 0.5
    best_metrics: dict[str, float] = {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": -1.0,
        "f1": -1.0,
        "false_negatives": float("inf"),
        "false_positives": float("inf"),
        "false_positive_rate": float("inf"),
    }
    best_is_eligible = False

    for threshold in np.arange(0.20, 0.81, 0.02):
        predictions = (probabilities >= threshold).astype(int)
        metrics = classification_metrics(y_true_arr, predictions)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, predictions, labels=[0, 1]).ravel()
        metrics["false_negatives"] = float(fn)
        metrics["false_positives"] = float(fp)
        metrics["false_positive_rate"] = float(fp / negative_count)
        is_eligible = metrics["false_positive_rate"] <= max_false_positive_rate

        candidate_key = (
            1 if is_eligible else 0,
            metrics["recall"] if is_eligible else -metrics["false_positive_rate"],
            metrics["f1"],
            metrics["precision"],
            -metrics["false_negatives"],
            -abs(threshold - 0.40),
        )
        current_key = (
            1 if best_is_eligible else 0,
            best_metrics["recall"] if best_is_eligible else -best_metrics["false_positive_rate"],
            best_metrics["f1"],
            best_metrics["precision"],
            -best_metrics["false_negatives"],
            -abs(best_threshold - 0.40),
        )
        if candidate_key > current_key:
            best_threshold = float(round(threshold, 2))
            best_metrics = metrics
            best_is_eligible = is_eligible

    return best_threshold, best_metrics


def train_xgb_will_fail_classification(csv_path: str) -> None:
    """Train an XGBoost classifier on will_fail_24h using metric_* features."""

    # 1. Load labeled log data
    df = pd.read_csv(csv_path)
    print(df.shape)
    print(df["will_fail_24h"].value_counts(normalize=True)) 

    # 2. Define features and target
    feature_cols = ["metric_1", "metric_2", "metric_3"]  # adjust to your real names
    target_col = "will_fail_24h"

    X = df[feature_cols]
    y = df[target_col]

    # 3. Train/validation split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=True,
        stratify=y,  # keeps class balance
        random_state=42,
    )

    # 4. Build XGBoost model via your factory
    model = build_xgb_model(
        task="classification",
        max_depth=5,
        n_estimators=200,
        learning_rate=0.1,
        tree_method="hist",  # later: "gpu_hist" in WSL with CUDA
    )

    # 5. Train
    model.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = model.predict(X_test)
    metrics = classification_metrics(y_test.to_numpy(), y_pred)
    print(f"XGB test metrics: {format_metrics(metrics)}")

    # 7. Save model
    Path("models").mkdir(exist_ok=True)
    model.save_model("models/xgb_will_fail_24h.json")
    print("Saved XGB model to models/xgb_will_fail_24h.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train XGB + BiLSTM for monitoring data")
    parser.add_argument("--data", required=True, help="Path to labeled CSV data")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="regression",
        help="Training task type",
    )
    parser.add_argument("--output-dir", default="models", help="Where to save artifacts")
    parser.add_argument("--epochs", type=int, default=20, help="BiLSTM training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="BiLSTM batch size")
    parser.add_argument("--window-size", type=int, default=20, help="Sequence window size for BiLSTM")
    parser.add_argument(
        "--split-method",
        choices=["random", "time"],
        default="random",
        help="Data split strategy. Use 'time' for chronological evaluation.",
    )
    parser.add_argument(
        "--time-column",
        default=None,
        help="Optional column used to sort rows for chronological split.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.1,
        help="Validation fraction from the train partition (used strongly with --split-method time).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience in epochs for BiLSTM (try 2 or 3)",
    )
    parser.add_argument(
        "--max-fp-rate",
        type=float,
        default=0.50,
        help="Maximum validation false-positive rate allowed during threshold selection.",
    )
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_csv(args.data)
    if args.split_method == "time":
        X_train, X_test, y_train, y_test = chronological_train_test_split_df(
            df,
            target_column=args.target,
            test_size=0.2,
            time_column=args.time_column,
        )
        print("Using chronological split (train=past, test=future).")
        X_fit, X_val, y_fit, y_val = tail_validation_split(
            X_train,
            y_train,
            val_size=args.val_size,
        )
        print(f"Chronological validation size: {len(X_val)} rows")
    else:
        X_train, X_test, y_train, y_test = train_test_split_df(
            df,
            target_column=args.target,
            test_size=0.2,
        )
        X_fit, X_val, y_fit, y_val = X_train, None, y_train, None

    # Drop non-numeric columns that XGBoost cannot handle (e.g., timestamp)
    non_numeric_cols = X_fit.select_dtypes(include=["object", "string"]).columns.tolist()
    if non_numeric_cols:
        print("Dropping non-numeric columns:", non_numeric_cols)
        X_fit = X_fit.drop(columns=non_numeric_cols)
        X_test = X_test.drop(columns=non_numeric_cols)
        if X_val is not None:
            X_val = X_val.drop(columns=non_numeric_cols)

    class_labels: list[int | str] = []
    num_classes = 1
    if args.task == "classification":
        label_frames = [y_fit.reset_index(drop=True), y_test.reset_index(drop=True)]
        if y_val is not None:
            label_frames.append(y_val.reset_index(drop=True))
        class_labels = sorted(pd.unique(pd.concat(label_frames)).tolist())
        num_classes = len(class_labels)
        print(f"Detected classification labels: {class_labels}")

    # XGBoost training
    xgb_kwargs: dict[str, object] = {}
    if args.task == "classification" and num_classes > 2:
        xgb_kwargs = {
            "objective": "multi:softprob",
            "num_class": num_classes,
        }
    elif args.task == "classification" and num_classes == 2:
        negative_count = int((y_fit == 0).sum())
        positive_count = int((y_fit == 1).sum())
        scale_pos_weight = (negative_count / positive_count) if positive_count else 1.0
        xgb_kwargs = {
            "scale_pos_weight": scale_pos_weight,
            "random_state": 42,
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "tree_method": "hist",
        }
        print(f"XGBoost scale_pos_weight={scale_pos_weight:.3f} (negatives={negative_count}, positives={positive_count})")

    xgb = build_xgb_model(task=args.task, **xgb_kwargs)
    xgb_binary = cast(Any, xgb)
    xgb.fit(X_fit, y_fit)
    xgb_threshold = 0.5
    xgb_threshold_metrics: dict[str, float] | None = None

    if args.task == "classification" and num_classes == 2:
        xgb_train_proba = xgb_binary.predict_proba(X_fit)[:, 1]
        xgb_test_proba = xgb_binary.predict_proba(X_test)[:, 1]
        xgb_val_proba = xgb_binary.predict_proba(X_val)[:, 1] if X_val is not None else None

        if xgb_val_proba is not None and y_val is not None:
            xgb_threshold, xgb_threshold_metrics = select_binary_threshold(
                y_val,
                xgb_val_proba,
                max_false_positive_rate=args.max_fp_rate,
            )
            print(
                "Selected XGBoost threshold "
                f"{xgb_threshold:.2f} -> recall={xgb_threshold_metrics['recall']:.3f}, "
                f"f1={xgb_threshold_metrics['f1']:.3f}, "
                f"false_negatives={int(xgb_threshold_metrics['false_negatives'])}, "
                f"false_positives={int(xgb_threshold_metrics['false_positives'])}, "
                f"false_positive_rate={xgb_threshold_metrics['false_positive_rate']:.3f}"
            )

        xgb_train_pred = (xgb_train_proba >= xgb_threshold).astype(int)
        xgb_pred = (xgb_test_proba >= xgb_threshold).astype(int)
        xgb_val_pred = (xgb_val_proba >= xgb_threshold).astype(int) if xgb_val_proba is not None else None
    else:
        xgb_train_pred = xgb.predict(X_fit)
        xgb_pred = xgb.predict(X_test)
        xgb_val_pred = xgb.predict(X_val) if X_val is not None else None

    if args.task == "regression":
        xgb_metrics = regression_metrics(y_test.to_numpy(), xgb_pred)
        print("XGBoost metrics:", xgb_metrics)
        if xgb_val_pred is not None and y_val is not None:
            xgb_val_metrics = regression_metrics(y_val.to_numpy(), xgb_val_pred)
            print("XGBoost validation metrics:", xgb_val_metrics)
    else:
        xgb_train_metrics = classification_metrics(y_fit.to_numpy(), xgb_train_pred)
        xgb_metrics = classification_metrics(y_test.to_numpy(), xgb_pred)
        xgb_val_metrics = (
            classification_metrics(y_val.to_numpy(), xgb_val_pred)
            if xgb_val_pred is not None and y_val is not None
            else None
        )
        print(f"XGBoost train metrics: {format_metrics(xgb_train_metrics)}")
        if xgb_val_metrics is not None:
            print(f"XGBoost val metrics:   {format_metrics(xgb_val_metrics)}")
        print(f"XGBoost test metrics:  {format_metrics(xgb_metrics)}")
        print_overfitting_check("XGBoost", xgb_train_metrics["f1"], xgb_metrics["f1"], "F1")

        cm = confusion_matrix(y_test, xgb_pred, labels=class_labels or None)
        if num_classes == 2:
            tn, fp, fn, tp = confusion_matrix(y_test, xgb_pred, labels=[0, 1]).ravel()
            print(f"XGBoost confusion counts -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title("XGBoost Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        tick_positions = list(range(len(class_labels))) if class_labels else list(range(cm.shape[0]))
        tick_labels = [str(label) for label in (class_labels or tick_positions)]
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels(tick_labels)
        ax.set_yticklabels(tick_labels)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax)
        cm_path = os.path.join(args.output_dir, "xgb_confusion_matrix.png")
        fig.tight_layout()
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        print(f"Saved confusion matrix to {cm_path}")

    # BiLSTM training (requires sequence windows)
    seq_cols = X_fit.columns.tolist()
    x_train_seq = (
        X_fit[seq_cols].reset_index(drop=True).astype(float)
    )
    x_test_seq = (
        X_test[seq_cols].reset_index(drop=True).astype(float)
    )
    x_val_seq = (
        X_val[seq_cols].reset_index(drop=True).astype(float)
        if X_val is not None
        else None
    )

    from src.data_loader import create_time_series_windows

    # Adjust window_size if too large for small datasets
    min_train_len = len(x_train_seq)
    min_test_len = len(x_test_seq)
    candidate_lengths = [min_train_len, min_test_len]
    if x_val_seq is not None:
        candidate_lengths.append(len(x_val_seq))
    effective_window_size = min(args.window_size, *(length - 1 for length in candidate_lengths))
    if effective_window_size < 2:
        raise ValueError("Not enough rows to create sequence windows. Increase data size or reduce splits/window-size.")
    if effective_window_size != args.window_size:
        print(f"Adjusting window_size from {args.window_size} to {effective_window_size} for small dataset")
    else:
        effective_window_size = args.window_size

    X_train_win = create_time_series_windows(x_train_seq, effective_window_size)
    X_test_win = create_time_series_windows(x_test_seq, effective_window_size)
    X_val_win = (
        create_time_series_windows(x_val_seq, effective_window_size)
        if x_val_seq is not None
        else None
    )

    # Align y for windows
    y_train_win = y_fit.reset_index(drop=True).iloc[effective_window_size - 1 :].to_numpy()
    y_test_win = y_test.reset_index(drop=True).iloc[effective_window_size - 1 :].to_numpy()
    y_val_win = (
        y_val.reset_index(drop=True).iloc[effective_window_size - 1 :].to_numpy()
        if y_val is not None
        else None
    )

    bilstm_output_dim = num_classes if args.task == "classification" and num_classes > 2 else 1
    bilstm = build_bilstm_model(
        input_shape=X_train_win.shape[1:],
        task=args.task,
        output_dim=bilstm_output_dim,
    )

    from tensorflow.keras.callbacks import EarlyStopping

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        restore_best_weights=True,
        verbose=1,
    )

    class_weight: dict[int, float] | None = None
    if args.task == "classification":
        classes = pd.Series(y_train_win).sort_values().unique()
        class_weights_array = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train_win,
        )
        class_weight = {
            int(label): float(weight)
            for label, weight in zip(classes, class_weights_array)
        }
        print(f"BiLSTM class weights: {class_weight}")

    print(
        f"Starting BiLSTM training for up to {args.epochs} epochs "
        f"with early stopping patience={args.patience}..."
    )
    if X_val_win is not None and y_val_win is not None:
        history = bilstm.fit(
            X_train_win,
            y_train_win,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_data=(X_val_win, y_val_win),
            callbacks=[early_stopping],
            verbose=2,
            class_weight=class_weight,
            shuffle=False,
        )
    else:
        history = bilstm.fit(
            X_train_win,
            y_train_win,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=args.val_size,
            callbacks=[early_stopping],
            verbose=2,
            class_weight=class_weight,
        )

    bilstm_train_pred = bilstm.predict(X_train_win, verbose=0)
    bilstm_pred = bilstm.predict(X_test_win, verbose=0)
    if args.task == "classification":
        if num_classes > 2:
            bilstm_train_pred = bilstm_train_pred.argmax(axis=1)
            bilstm_pred = bilstm_pred.argmax(axis=1)
        else:
            bilstm_train_pred = (bilstm_train_pred > 0.5).astype(int).ravel()
            bilstm_pred = (bilstm_pred > 0.5).astype(int).ravel()
        bilstm_train_metrics = classification_metrics(y_train_win, bilstm_train_pred)
        bilstm_metrics = classification_metrics(y_test_win, bilstm_pred)
        print(f"BiLSTM train metrics: {format_metrics(bilstm_train_metrics)}")
        print(f"BiLSTM test metrics:  {format_metrics(bilstm_metrics)}")
        print_overfitting_check("BiLSTM", bilstm_train_metrics["f1"], bilstm_metrics["f1"], "F1")
    else:
        bilstm_pred = bilstm_pred.ravel()
        bilstm_metrics = regression_metrics(y_test_win, bilstm_pred)
        print("BiLSTM metrics:", bilstm_metrics)

    stopped_epoch = int(getattr(early_stopping, "stopped_epoch", 0))
    if stopped_epoch > 0:
        print(f"Early stopping triggered at epoch {stopped_epoch + 1}.")
    else:
        print("Early stopping did not trigger in this run.")

    train_loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    if train_loss and val_loss:
        final_train_loss = train_loss[-1]
        final_val_loss = val_loss[-1]
        print(f"BiLSTM final train loss: {final_train_loss:.4f}")
        print(f"BiLSTM final val loss:   {final_val_loss:.4f}")
        if final_val_loss > final_train_loss * 1.15:
            print("⚠️ Overfitting warning: BiLSTM validation loss is noticeably higher than training loss.")
        else:
            print("✅ BiLSTM train/validation loss look reasonably close.")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(train_loss, label="Train Loss")
        ax.plot(val_loss, label="Validation Loss")
        ax.set_title("BiLSTM Loss Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.tight_layout()
        loss_curve_path = os.path.join(args.output_dir, "bilstm_loss_curve.png")
        fig.savefig(loss_curve_path, dpi=150)
        plt.close(fig)
        print(f"Saved BiLSTM loss curve to {loss_curve_path}")

    # Save models
    xgb_path = os.path.join(args.output_dir, "xgb_model.json")
    xgb.save_model(xgb_path)

    xgb_metadata = {
        "feature_columns": X_fit.columns.tolist(),
        "task": args.task,
        "threshold": xgb_threshold,
        "max_false_positive_rate": float(args.max_fp_rate),
        "scale_pos_weight": float(cast(float, xgb_kwargs.get("scale_pos_weight", 1.0))),
    }
    if xgb_threshold_metrics is not None:
        xgb_metadata["threshold_metrics"] = {
            key: float(value)
            for key, value in xgb_threshold_metrics.items()
        }
    metadata_path = os.path.join(args.output_dir, "xgb_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
        json.dump(xgb_metadata, metadata_file, indent=2)

    bilstm_path = os.path.join(args.output_dir, "bilstm.h5")
    bilstm.save(bilstm_path)

    print(f"Saved: {xgb_path}, {bilstm_path}, {metadata_path}")


if __name__ == "__main__":
    main()
