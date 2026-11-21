"""Compare stock-direction submodels on shared security/date keys. Run with python -B."""
import argparse
import gc
import importlib.metadata
import json
import sys
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
HAMZA = ROOT / "Hamza_Chart_Reader_Submodel"
sys.dont_write_bytecode = True
from Hamza_Chart_Reader_Submodel.chartReaderV2 import BASE_FEATURES, add_v2
from build_gpr_features import SNAPSHOT, build_features

KEY = ["Ticker", "Date"]
CAT = ["sectorKey", "industryKey"]
OHLC = ["Open", "High", "Low", "Close"]
NORM = [c + "_rel" for c in OHLC] + ["Log_Volume"]
GPR = "GPR_weekly_mean_lagged"
LEVELS = ([f"SMA_{w}" for w in (10, 20, 50, 100, 200)]
          + [f"EMA_{w}" for w in (9, 12, 20, 26, 50, 100, 200)]
          + ["MACD_line", "MACD_signal", "MACD_hist"])
OTHER = ["Daily Return", "Days Between", "Previous Close", "ADX_14", "Plus_DI_14", "Minus_DI_14"]
SEED = 42
BATCH = 24000


def market_features():
    fred = pd.read_csv(DATA / "fred_macro_features.csv", parse_dates=["date"], index_col="date")
    gpr = pd.read_csv(DATA / "gpr_features.csv", parse_dates=["Date"]).set_index("Date", verify_integrity=True)
    if not fred.index.is_unique or not fred.index.is_monotonic_increasing:
        raise ValueError("Invalid FRED calendar")
    # Verify the processed panel against the project's archived daily and weekly observations.
    catalog_path = ROOT / "data/raw/fred_catalog/catalog.json"
    checked = 0
    if catalog_path.exists():
        catalog = json.loads(catalog_path.read_bytes())
        frequencies = {k: v["frequency_short"] for group in catalog["children"]
                       for k, v in group["series"].items() if k in fred}
        for col in fred:
            raw = ROOT / "data/raw/fred_series" / f"{col}.json"
            if not raw.is_file():
                continue
            records = pd.DataFrame(json.loads(raw.read_bytes()))
            obs = pd.Series(pd.to_numeric(records["value"], errors="coerce").to_numpy(),
                            index=pd.to_datetime(records["date"]))
            if frequencies[col] == "D":
                expected = obs.reindex(fred.index).ffill().shift(1)
            elif frequencies[col] == "W":
                obs.index += pd.offsets.BDay(1)
                obs = obs.groupby(level=0).last()
                expected = obs.reindex(obs.index.union(fred.index)).sort_index().ffill().reindex(fred.index)
            else:
                raise ValueError(f"Unexpected frequency for {col}")
            np.testing.assert_allclose(expected, fred[col], equal_nan=True, err_msg=col)
            checked += 1
    if SNAPSHOT.exists():
        expected = build_features(SNAPSHOT).set_index("Date")
        pd.testing.assert_index_equal(gpr.index, expected.index, exact=False)
        np.testing.assert_allclose(expected[GPR], gpr[GPR], equal_nan=True)
    return fred.join(gpr, how="outer", validate="one_to_one").astype("float32"), list(fred), checked


def read_chart(stock, supplied, manifest):
    candidates = ([supplied] if supplied else
                  [DATA / "chart_reader_v2_features.csv", DATA / "stock_features.csv"])
    for path in candidates:
        if not path.is_file():
            if supplied:
                raise FileNotFoundError(path)
            continue
        header = pd.read_csv(path, nrows=0).columns
        columns = list(manifest)
        if set(columns).issubset(header):
            chart = pd.read_csv(path, usecols=KEY + columns + ["target_up"], parse_dates=["Date"])
        else:
            chart = pd.read_csv(path, usecols=KEY + OHLC + ["Volume", "target_up"] + BASE_FEATURES,
                                parse_dates=["Date"])
            chart = add_v2(chart)
        return chart[KEY + columns + ["target_up"]], columns, str(path.name)

    # The base producer is absent. Only use V2 outputs independent of the two base breakout flags.
    columns = [c for c in manifest if c not in BASE_FEATURES and c not in
               {"breakout_volume_confirmation", "breakdown_volume_confirmation"}]
    raw = stock[KEY + OHLC + ["Volume"]].copy()
    future = raw.groupby("Ticker", sort=False)["Close"].shift(-1)
    raw["target_up"] = (future > raw["Close"]).where(future.notna())
    # These interface placeholders affect only the two excluded confirmation columns.
    raw["breakout_up_20"] = raw["breakdown_20"] = 0
    chart = add_v2(raw)
    ticker = raw["Ticker"].iloc[0]
    prefix = raw.loc[raw["Ticker"].eq(ticker)].iloc[:400]
    truncated = add_v2(prefix).set_index(KEY)[columns]
    full = chart.loc[chart["Ticker"].eq(ticker)].set_index(KEY)[columns]
    pd.testing.assert_frame_equal(truncated, full.loc[truncated.index])
    return chart[KEY + columns + ["target_up"]], columns, None


def prepare(chart_path):
    info = json.loads((HAMZA / "results/integration_info.json").read_bytes())
    manifest = info["features"]
    stock = pd.read_csv(DATA / "stock_prices_semicleaned.csv",
                        usecols=KEY + OHLC + ["Adj Close", "Volume"] + LEVELS + OTHER, parse_dates=["Date"])
    stock = stock.sort_values(KEY).reset_index(drop=True)
    if stock.duplicated(KEY).any():
        raise ValueError("Duplicate price key")
    grouped = stock.groupby("Ticker", sort=False)
    prior = grouped["Close"].shift(1)
    future = grouped["Close"].shift(-1)
    stock["Next_Date"] = grouped["Date"].shift(-1)
    stock["target"] = (future > stock["Close"]).where(future.notna())
    for col in OHLC:
        stock[col + "_rel"] = stock[col] / prior - 1
    stock["Log_Volume"] = np.log1p(stock["Volume"])
    dates = np.sort(stock.loc[stock["target"].notna(), "Date"].unique())
    val_start, test_start = (pd.Timestamp(dates[int(len(dates) * f)]) for f in (0.70, 0.85))
    chart, chart_cols, source = read_chart(stock, chart_path, manifest)
    chart[chart_cols] = chart[chart_cols].replace([np.inf, -np.inf], np.nan)
    chart = chart.dropna(subset=chart_cols + ["target_up"]).set_index(KEY, verify_integrity=True)
    if not chart["target_up"].isin([0, 1]).all():
        raise ValueError("Unexpected chart target encoding")

    # Divide adjusted-price indicator levels by same-day adjusted close to remove their price scale.
    for c in LEVELS:
        stock[c + "_scaled"] = stock[c] / stock["Adj Close"]
    extra = OHLC + ["Volume"] + OTHER + [c + "_scaled" for c in LEVELS]
    meta = pd.read_csv(DATA / "stock_metadata_cleaned.csv", usecols=["symbol"] + CAT).drop_duplicates("symbol")
    stock = stock.merge(meta, how="left", left_on="Ticker", right_on="symbol", validate="many_to_one")
    stock = stock.loc[stock["target"].notna(), KEY + NORM + CAT + extra + ["target", "Next_Date"]]
    panel = stock.set_index(KEY, verify_integrity=True).join(chart, how="inner", validate="one_to_one")
    disagreements = int(panel["target"].ne(panel["target_up"]).sum())
    panel = panel.loc[panel["target"].eq(panel["target_up"])].copy()
    panel["target"] = panel["target"].astype("int8")
    panel[extra + NORM + chart_cols] = panel[extra + NORM + chart_cols].replace([np.inf, -np.inf], np.nan).astype("float32")
    market, fred, audited = market_features()
    own = NORM + fred + [GPR] + CAT
    combined = list(dict.fromkeys(own + extra + chart_cols))
    if len(combined) != len(own) + len(extra) + len(chart_cols):
        raise ValueError("Unexpected feature name collision")
    d = panel.index.get_level_values("Date")
    train = panel.index[(d < val_start) & (panel["Next_Date"] < val_start)]
    val = panel.index[(d >= val_start) & (d < test_start) & (panel["Next_Date"] < test_start)]
    test = panel.index[d >= test_start]
    details = dict(source=source, manifest=manifest, chart=chart_cols, extra=extra, fred=fred,
                   audited=audited, disagreements=disagreements, val_start=val_start, test_start=test_start,
                   purged=len(panel)-len(train)-len(val)-len(test), aligned=len(panel))
    return panel, market, own, combined, (train, val, test), details


def inputs(panel, market, keys, columns):
    stock_cols = [c for c in columns if c in panel]
    macro_cols = [c for c in columns if c in market]
    x = panel.loc[keys, stock_cols]
    if macro_cols:
        x = x.join(market[macro_cols], on="Date", how="left", validate="many_to_one")
    return x[columns]


def logistic_model(columns):
    numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    category = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                             OneHotEncoder(handle_unknown="ignore", dtype=np.float32))
    pre = ColumnTransformer([("numeric", numeric, [c for c in columns if c not in CAT]),
                             ("categorical", category, CAT)])
    return make_pipeline(pre, LogisticRegression(max_iter=1000))


def encode_categories(frame, dtypes):
    for column, dtype in dtypes.items():
        frame[column] = frame[column].where(frame[column].isin(dtype.categories)).astype(dtype)
    return frame


def train_model(kind, cols, panel, market, train, val):
    train_x = inputs(panel, market, train, cols)
    y = panel.loc[train, "target"]
    dtypes = {}
    if kind == "logistic":
        model = logistic_model(cols)
        model.fit(train_x, y)
    else:
        dtypes = {c: pd.CategoricalDtype(train_x[c].dropna().unique()) for c in CAT if c in cols}
        model = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                              eval_metric="logloss", random_state=SEED, n_jobs=6,
                              enable_categorical=bool(dtypes),
                              early_stopping_rounds=15 if kind=="combined_xgb" else None)
        kwargs = {}
        if kind == "combined_xgb":
            valid_x = encode_categories(inputs(panel, market, val, cols), dtypes)
            kwargs["eval_set"] = [(valid_x, panel.loc[val, "target"])]
        model.fit(train_x.astype(dtypes), y, verbose=False, **kwargs)
    return model, cols, dtypes


def probabilities(fitted, panel, market, keys):
    model, cols, types = fitted
    pieces = []
    for i in range(0, len(keys), BATCH):
        x = inputs(panel, market, keys[i:i+BATCH], cols)
        encode_categories(x, types)
        prob = model.predict_proba(x)[:, list(model.classes_).index(1)]
        pieces.append(pd.Series(prob, index=x.index))
    return pd.concat(pieces, verify_integrity=True)


def vote(left, right, weight):
    if not left.index.is_unique or len(left.index.symmetric_difference(right.index)):
        raise ValueError("Different prediction keys in ensemble")
    return weight * left + (1 - weight) * right.reindex(left.index)


def metrics(name, feature_set, y, probability, n_train, scope="shared validation"):
    if not y.index.is_unique or len(y.index.symmetric_difference(probability.index)):
        raise ValueError(f"Target and probability keys differ for {name}")
    p = probability.reindex(y.index)
    if not p.between(0, 1).all():
        raise ValueError(f"Invalid probabilities for {name}")
    pred = (p >= 0.5).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(model=name, feature_set=feature_set, evaluation=scope, train_n=n_train, eval_n=len(y),
                accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                precision_up=precision_score(y, pred, zero_division=0), recall_up=recall_score(y,pred,zero_division=0),
                f1_up=f1_score(y,pred,zero_division=0), predicted_up_pct=100*pred.mean(),
                tn=tn, fp=fp, fn=fn, tp=tp)


def output_directory():
    base = ROOT / "results/fusion"
    for n in count(1):
        path = base if n == 1 else base / f"run_{n}"
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue


def load_handoff():
    folder = HAMZA / "results"
    info = json.loads((folder / "integration_info.json").read_bytes())
    frame = pd.read_csv(folder / "chart_submodel_handoff.csv.gz",
                        usecols=KEY + ["chart_probability_up"], parse_dates=["Date"])
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Hamza's handoff requires a unique nonmissing ticker/date key.")
    scores = frame.set_index(KEY)["chart_probability_up"]
    if scores.empty or not scores.between(0, 1).all():
        raise ValueError("Missing or invalid UP probabilities in Hamza's handoff.")
    if frame["Date"].min() <= pd.Timestamp(info["train_end"]):
        raise ValueError("The handoff includes dates within Hamza's training period.")
    return scores, info


def experiment(args):
    handoff, handoff_info = load_handoff()
    panel, market, own, combined, splits, info = prepare(args.chart_features)
    train, full_val, full_test = splits
    # No handoff predictions exist during the local training window. Use them for voting at inference.
    val = full_val.intersection(handoff.index, sort=False)
    test = full_test.intersection(handoff.index, sort=False)
    if val.empty or test.empty:
        raise ValueError("The saved handoff has no overlap with a required evaluation split.")
    train_available = len(train)
    if args.max_train and len(train) > args.max_train:
        positions = np.random.default_rng(SEED).choice(len(train), args.max_train, replace=False)
        train = train[np.sort(positions)]
    train_y, val_y = (panel.loc[keys, "target"] for keys in (train, val))
    chart_name = "Hamza XGBoost (saved handoff)"
    specs = {
        "Combined Logistic Regression": ("logistic", combined, "Combined"),
        "Combined XGBoost": ("combined_xgb", combined, "Combined"),
        "My Logistic Regression": ("logistic", own, "Normalized OHLCV + FRED + GPR + metadata"),
    }
    print(f"Loaded {len(handoff):,} saved probabilities. Common validation {len(val):,}; test {len(test):,}.", flush=True)
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train),1), dtype=np.int8), train_y)
    def baseline(keys):
        values = dummy.predict_proba(np.zeros((len(keys),1), dtype=np.int8))[:,list(dummy.classes_).index(1)]
        return pd.Series(values, index=keys)
    rows = [metrics("Dummy baseline", "Training majority class", val_y, baseline(val), len(train))]
    fitted, probs = {}, {chart_name: handoff.loc[val]}
    for name, (kind, columns, description) in specs.items():
        print(f"Fitting {name} on {len(columns)} inputs", flush=True)
        fitted[name] = train_model(kind, columns, panel, market, train, val)
        probs[name] = probabilities(fitted[name], panel, market, val)
        rows.append(metrics(name, description, val_y, probs[name], len(train)))
        gc.collect()
    rows.append(metrics(chart_name, "Saved probabilities from 47-feature chart model",
                        val_y, probs[chart_name], None))
    blends = {
        f"Separate-model vote {int(100*w)}/{100-int(100*w)}":
            ("My Logistic Regression", chart_name, w) for w in (0.5, 0.25, 0.75)
    }
    blends["Combined-feature vote 50/50"] = ("Combined Logistic Regression", "Combined XGBoost", 0.5)
    for name, (left, right, weight) in blends.items():
        prob = vote(probs[left], probs[right], weight)
        rows.append(metrics(name, f"{left} + {right}", val_y, prob, len(train)))

    # Lock selection on the common validation keys before scoring the winner on test.
    best = max(rows, key=lambda r: (r["balanced_accuracy"], r["accuracy"]))["model"]
    accuracy_winner = max(rows, key=lambda r: (r["accuracy"], r["balanced_accuracy"]))["model"]
    def test_probability(name):
        if name == chart_name:
            return handoff.loc[test]
        if name == "Dummy baseline":
            return baseline(test)
        return probabilities(fitted[name], panel, market, test)

    if best in blends:
        left, right, weight = blends[best]
        final_prob = vote(test_probability(left), test_probability(right), weight)
    else:
        final_prob = test_probability(best)
    final = metrics(best, "Validation-selected configuration", panel.loc[test, "target"],
                    final_prob, None if best == chart_name else len(train), "locked test")

    out = output_directory()
    table = pd.DataFrame(rows)
    table["train_n"] = table["train_n"].astype("Int64")
    table.to_csv(out/"model_comparison.csv", index=False, mode="x")
    summary = [
        "# Next-day stock direction fusion experiments", "",
        f"Validation selected **{best}** on balanced accuracy, with accuracy as the tie-breaker. "
        f"**{accuracy_winner}** ranked first on accuracy (balanced accuracy breaks accuracy ties).",
        "", "| Model | Accuracy | Balanced accuracy | UP F1 |", "|---|---:|---:|---:|",
    ]
    for r in rows:
        summary.append(f"| {r['model']} | {r['accuracy']:.2%} | {r['balanced_accuracy']:.2%} | {r['f1_up']:.2%} |")
    winner = next(r for r in rows if r["model"] == best)
    summary += ["", f"The selected model predicted UP on {winner['predicted_up_pct']:.2f}% of validation rows. "
                f"The actual UP share was {val_y.mean():.2%}. Its DOWN recall was "
                f"{winner['tn'] / (winner['tn'] + winner['fp']):.2%}."]
    summary += ["", "## Panel and features", "",
        f"The common panel has {len(panel):,} unique (Ticker, Date) observations after complete-case filtering "
        f"on the chart fields and excluding {info['disagreements']:,} chart/price target disagreements. "
        "UP means the next observed trading close for that ticker strictly exceeds today's close. "
        "Ties and declines are DOWN. The script uses 1 and 0 internally for UP and DOWN. "
        "Next dates are computed on full ticker histories before filtering.",
        "",
        f"The original 70/15/15 unique-date boundaries are {info['val_start'].date()} and {info['test_start'].date()}. "
        f"{info['purged']:,} boundary-crossing labels were purged. Eligible train/validation/test counts are "
        f"{train_available:,}/{len(full_val):,}/{len(full_test):,}. All local models used {len(train):,} training keys. "
        f"The handoff has {len(handoff):,} keys. Restricting evaluation to its coverage gives {len(val):,} shared "
        f"validation and {len(test):,} shared test keys. Validation coverage is "
        f"{val.get_level_values('Date').min().date()} through {val.get_level_values('Date').max().date()}. "
        "A binding training cap samples keys without replacement, independently of labels (seed 42).",
        "",
        f"- B1 uses the requested separate specification ({len(own)} inputs): four OHLC returns relative to the prior "
        f"close, log1p volume, {len(info['fred'])} FRED columns, weekly lagged GPR, sector and industry. "
        "The current MacroEcon Model - GPR notebook also has a broader feature configuration.",
        "- B2 and the separate-model votes read chart_probability_up directly from "
        "Hamza_Chart_Reader_Submodel/results/chart_submodel_handoff.csv.gz. His saved XGBoost used 47 inputs. "
        "The handoff contains ticker, date and probability; training count and per-row labels are unavailable. "
        "The reported train_n for a vote is the local training count.",
        f"- A1 and A2 share all {len(combined)} columns. Besides B1 and the chart inputs, the additional price/technical "
        "variables are " + ", ".join(info["extra"]) + ". SMA, EMA and MACD levels are divided by same-date adjusted close. "
        "The saved EDA computations use trailing ticker windows, backward shifts and exponentially weighted histories. "
        "Raw adjusted-price levels, ticker/date identifiers, targets and forward prices/returns are excluded from model inputs.",
        "- Logistic fits use the notebook's training medians (empty columns retained), StandardScaler, constant categorical "
        "imputation, one-hot encoding with unknown levels ignored, and LogisticRegression(max_iter=1000). "
        "XGBoost uses Hamza's 150 histogram trees, depth 5, learning rate .05, row/column subsampling .8 and seed 42, "
        "with six CPU threads. A2 uses training category levels, native categorical and missing-value handling, "
        f"and validation log-loss early stopping (patience 15, best round {fitted['Combined XGBoost'][0].best_iteration+1}). "
        "Hamza's B2 probabilities are used as supplied.",
        "- B3/B4 combine B1 and B2 UP probabilities at fixed logistic/XGBoost weights of 50/50, 25/75 and 75/25. "
        "C1 combines the two A models 50/50. Voting aligns both probability series and target labels by ticker/date. "
        "All predictions use a 0.5 decision threshold. Probability calibration was not evaluated.",
        "", "## Timing and limitations", "",
        f"- Verified {info['audited']} of {len(info['fred'])} FRED columns against cached observations using the notebook's "
        "daily one-panel-weekday lag or weekly one-business-day lag and forward fill. These are assumed availability dates. "
        "Actual releases can be later and the cached series can include historical revisions.",
        "- GPR averages seven daily values Monday–Sunday and is first available the next Wednesday. "
        + ("All saved trading-date values were checked against the archived original daily Stata snapshot. " if SNAPSHOT.exists()
           else "The raw snapshot was unavailable for a fresh verification. ")
        + "Point-in-time vintages are needed to eliminate historical revisions. The stock universe, adjusted price history "
        "and static company metadata also reflect the supplied snapshot. Signals assume prediction after the closing bar.",
    ]
    summary += ["", "## Handoff and feature coverage", "",
                f"Hamza's model trained through {handoff_info['train_end']}; its first saved forecast is dated "
                f"{handoff_info['test_start']}. All models are compared on identical post-training ticker/date keys. "
                "Local training ends earlier, at the original split boundary. Outcomes come from local next-trading-day "
                "close changes. The handoff documents the same target but has no per-row outcomes to independently verify. "
                "Hamza's model was originally selected on a later period that includes overlap dates. "
                "The previously reported ~51.03% local validation accuracy used a different sample.",
                "", "A1/A2 use the available technical input columns: " + ", ".join(info["chart"]) + ". "
                + (f"The raw chart table was {info['source']}." if info["source"] else
                   "The handoff exports probabilities only. Of Hamza's 47 features, 14 can be reconstructed from "
                   "the available V2 code independently of missing base features. These enter A1/A2 alongside the "
                   "local technical indicators. The saved probabilities enter B2/B3/B4 directly, without retraining Hamza's model.")]
    summary += ["", "## Locked test evaluation", "",
                f"Only **{best}** was evaluated after validation selection. On {final['eval_n']:,} held-out rows, "
                f"accuracy was {final['accuracy']:.2%}, balanced accuracy {final['balanced_accuracy']:.2%}, UP precision "
                f"{final['precision_up']:.2%}, recall {final['recall_up']:.2%}, F1 {final['f1_up']:.2%}, "
                f"and predicted UP {final['predicted_up_pct']:.2f}%. Confusion matrix (TN, FP, FN, TP): "
                f"({final['tn']}, {final['fp']}, {final['fn']}, {final['tp']}). Original notebook test scores were "
                "previously inspected, so this is a reused historical holdout. Small score differences have no "
                "statistical significance assessment.",
                "", "## Reproduction", "",
                "From the repository root with the project environment:", "",
                "```sh", f'.venv/bin/python -B run_fusion_experiments.py --max-train {args.max_train}'
                + (f' --chart-features "{args.chart_features}"' if args.chart_features else ""), "```", "",
                "Versions: " + ", ".join(f"{p} {importlib.metadata.version(p)}" for p in
                                          ("pandas","numpy","scikit-learn","xgboost")) + ".",
                "The CSV contains validation counts, metrics and confusion cells (rows actual DOWN/UP, columns predicted DOWN/UP). "
                "Reruns use a fresh numbered directory under results/fusion when earlier outputs exist."]
    with (out / "experiment_summary.md").open("x") as handle:
        handle.write("\n".join(summary) + "\n")
    print(out,flush=True)
    print(table[["model","evaluation","accuracy","balanced_accuracy"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train",type=int,default=150000,
                        help="Shared seed-42 training cap for a quick local run; 0 uses all training rows.")
    parser.add_argument("--chart-features",type=Path, help="Original chart_reader_v2_features.csv or stock_features.csv")
    args = parser.parse_args()
    if args.max_train < 0:
        parser.error("--max-train must be nonnegative")
    with threadpool_limits(limits=6):
        experiment(args)
