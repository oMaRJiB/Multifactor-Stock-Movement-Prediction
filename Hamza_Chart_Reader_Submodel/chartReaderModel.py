from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

try:
    from xgboost import XGBClassifier
except Exception as exc:
    XGBClassifier = None
    XGB_IMPORT_ERROR = str(exc)
else:
    XGB_IMPORT_ERROR = None


INPUT = Path("data/processed/chart_reader_v2_features.csv")
RESULTS = Path("results_chart_reader")

BASE_FEATURES = [
    "return_1d","return_5d","return_10d","return_20d",
    "close_vs_sma_10","close_vs_sma_20","close_vs_sma_50","close_vs_sma_100","close_vs_sma_200",
    "trend_slope_10","trend_strength_10_20","trend_strength_20_50",
    "trend_up","trend_down","volatility_10d","volatility_20d",
    "consolidation_range_10","intraday_return","daily_range_pct",
    "volume_ratio_20","volume_confirmation",
    "distance_from_resistance_20","distance_from_support_20",
    "breakout_up_20","breakdown_20",
    "higher_high","higher_low","lower_high","lower_low",
    "bullish_reversal","bearish_reversal",
]

V2_FEATURES = [
    "swing_high_event","swing_low_event",
    "v2_higher_high","v2_higher_low","v2_lower_high","v2_lower_low",
    "distance_to_swing_high","distance_to_swing_low",
    "bullish_bos","bearish_bos",
    "candle_body_pct","upper_wick_pct","lower_wick_pct","close_position_in_range",
    "breakout_volume_confirmation","breakdown_volume_confirmation",
]

FEATURES = BASE_FEATURES + V2_FEATURES


def chronological_split(df, fraction=0.80):
    dates = np.array(sorted(df["Date"].unique()))
    cutoff_idx = min(max(int(len(dates) * fraction), 1), len(dates) - 1)
    cutoff = pd.Timestamp(dates[cutoff_idx])

    # Detect the next actual trading date for each ticker before resetting anything.
    next_date = df.groupby("Ticker")["Date"].shift(-1)

    train_mask = df["Date"] < cutoff
    test_mask = df["Date"] >= cutoff

    # Purge boundary rows whose target would be determined by a test-period date.
    purge = train_mask & next_date.notna() & (next_date >= cutoff)

    train = df[train_mask & ~purge].copy()
    test = df[test_mask].copy()

    if train.empty or test.empty:
        raise RuntimeError("Chronological split produced an empty train/test set.")
    if train["Date"].max() >= test["Date"].min():
        raise RuntimeError("Chronological separation failed.")

    return train, test, cutoff, int(purge.sum())


def metric_row(name, y_true, pred, prob):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
    }


def save_confusion(name, y_true, pred):
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot(
        ax=ax, values_format=",", colorbar=False
    )
    ax.set_title(f"{name} confusion matrix")
    fig.tight_layout()
    fn = "confusion_matrix_" + name.lower().replace(" ", "_") + ".png"
    fig.savefig(RESULTS / fn, dpi=160)
    plt.close(fig)


def main():
    started = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if not INPUT.exists():
        raise FileNotFoundError(f"{INPUT} not found. Run chartReaderV2.py first.")

    usecols = ["Date","Ticker"] + FEATURES + ["target_up"]
    df = pd.read_csv(INPUT, usecols=usecols)
    df["Date"] = pd.to_datetime(df["Date"])

    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded tickers: {df['Ticker'].nunique()}")

    df = df[df["target_up"].notna()].copy()
    df[FEATURES + ["target_up"]] = df[FEATURES + ["target_up"]].replace(
        [np.inf, -np.inf], np.nan
    )

    before = len(df)
    df = df.dropna(subset=FEATURES + ["target_up"]).copy()
    print(f"Removed unavailable feature rows: {before - len(df):,}")

    df["target_up"] = df["target_up"].astype("int8")
    df = df.sort_values(["Ticker","Date"]).reset_index(drop=True)

    train, test, cutoff, purged = chronological_split(df)

    print(f"Cutoff: {cutoff.date()}")
    print(f"Train: {train['Date'].min().date()} to {train['Date'].max().date()} | {len(train):,}")
    print(f"Test: {test['Date'].min().date()} to {test['Date'].max().date()} | {len(test):,}")
    print(f"Purged boundary-label rows: {purged:,}")

    X_train = train[FEATURES]
    y_train = train["target_up"]
    X_test = test[FEATURES]
    y_test = test["target_up"]

    models = {}

    print("\nTraining Random Forest...")
    t = time.time()
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf
    print(f"Random Forest fit: {time.time() - t:.1f}s")

    if XGBClassifier is None:
        print("XGBoost unavailable:", XGB_IMPORT_ERROR)
    else:
        print("Training XGBoost...")
        t = time.time()
        xgb = XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(X_train, y_train)
        models["XGBoost"] = xgb
        print(f"XGBoost fit: {time.time() - t:.1f}s")

    if not models:
        raise RuntimeError("No models trained.")

    rows = []
    outputs = {}

    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.50).astype("int8")
        row = metric_row(name, y_test, pred, prob)
        rows.append(row)
        outputs[name] = (prob, pred)

        save_confusion(name, y_test, pred)

        print(
            f"{name}: accuracy={row['accuracy']:.6f}, "
            f"balanced_accuracy={row['balanced_accuracy']:.6f}, "
            f"precision={row['precision']:.6f}, recall={row['recall']:.6f}, "
            f"F1={row['f1']:.6f}, MCC={row['mcc']:.6f}, "
            f"ROC-AUC={row['roc_auc']:.6f}"
        )

    metrics = pd.DataFrame(rows).sort_values(
        ["roc_auc","mcc"], ascending=[False, False]
    ).reset_index(drop=True)

    metrics.to_csv(RESULTS / "model_metrics.csv", index=False)

    winner = metrics.loc[0, "model"]
    winner_prob, winner_pred = outputs[winner]

    export = test[["Date","Ticker","target_up"]].copy()
    export["chart_probability_up"] = winner_prob
    export["chart_prediction"] = winner_pred
    export = export.rename(columns={"target_up":"actual_target"})
    export = export[
        ["Date","Ticker","chart_probability_up","chart_prediction","actual_target"]
    ].sort_values(["Date","Ticker"])

    pred_path = RESULTS / "chart_submodel_predictions.csv"
    export.to_csv(pred_path, index=False)

    winning_model = models[winner]
    if hasattr(winning_model, "feature_importances_"):
        fi = pd.DataFrame({
            "feature": FEATURES,
            "importance": winning_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        fi.to_csv(RESULTS / "winning_model_feature_importance.csv", index=False)

        top = fi.head(25).sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 10))
        ax.barh(top["feature"], top["importance"])
        ax.set_title(f"Top chart-reader features — {winner}")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(RESULTS / "winning_model_feature_importance.png", dpi=160)
        plt.close(fig)

    info = {
        "winning_model": winner,
        "feature_count": len(FEATURES),
        "train_start": str(train["Date"].min().date()),
        "train_end": str(train["Date"].max().date()),
        "test_start": str(test["Date"].min().date()),
        "test_end": str(test["Date"].max().date()),
        "cutoff_date": str(cutoff.date()),
        "prediction_rows": int(len(export)),
        "probability_column": "chart_probability_up",
        "prediction_column": "chart_prediction",
        "target_column": "actual_target",
        "target_definition": "1 if next trading day's Close > current Close; otherwise 0",
        "selection_rule": "Highest ROC-AUC; MCC tie-breaker",
        "features": FEATURES,
    }

    with open(RESULTS / "integration_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print("\nFinal comparison:")
    print(metrics.to_string(index=False))
    print(f"\nWinning model: {winner}")
    print(f"Prediction rows: {len(export):,}")
    print(f"Prediction file: {pred_path}")
    print(f"Total runtime: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
