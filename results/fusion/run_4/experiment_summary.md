# Next-day stock direction fusion experiments

Validation selected **Separate-model vote 25/75** on balanced accuracy, with accuracy as the tie-breaker. **Separate-model vote 25/75** ranked first on accuracy (balanced accuracy breaks accuracy ties).

| Model | Accuracy | Balanced accuracy | UP F1 |
|---|---:|---:|---:|
| Dummy baseline | 48.48% | 50.00% | 0.00% |
| Combined Logistic Regression | 51.52% | 50.00% | 68.00% |
| Combined XGBoost | 49.19% | 50.27% | 22.70% |
| My Logistic Regression | 51.52% | 50.00% | 68.00% |
| Hamza XGBoost (saved handoff) | 50.17% | 50.20% | 50.44% |
| Separate-model vote 50/50 | 51.52% | 50.00% | 68.00% |
| Separate-model vote 25/75 | 51.84% | 50.33% | 68.12% |
| Separate-model vote 75/25 | 51.52% | 50.00% | 68.00% |
| Combined-feature vote 50/50 | 51.52% | 50.00% | 68.00% |

The selected model predicted UP on 99.56% of validation rows. The actual UP share was 51.52%. Its DOWN recall was 0.79%.

## Panel and features

The common panel has 1,854,819 unique (Ticker, Date) observations after complete-case filtering on the chart fields and excluding 0 chart/price target disagreements. UP means the next observed trading close for that ticker strictly exceeds today's close. Ties and declines are DOWN. The script uses 1 and 0 internally for UP and DOWN. Next dates are computed on full ticker histories before filtering.

The original 70/15/15 unique-date boundaries are 2007-05-15 and 2017-02-01. 373 boundary-crossing labels were purged. Eligible train/validation/test counts are 890,777/458,427/505,242. All local models used 150,000 training keys. The handoff has 652,911 keys. Restricting evaluation to its coverage gives 147,905 shared validation and 501,205 shared test keys. Validation coverage is 2014-01-22 through 2017-01-30. A binding training cap samples keys without replacement, independently of labels (seed 42).

- B1 uses the requested separate specification (448 inputs): four OHLC returns relative to the prior close, log1p volume, 440 FRED columns, weekly lagged GPR, sector and industry. The current MacroEcon Model - GPR notebook also has a broader feature configuration.
- B2 and the separate-model votes read chart_probability_up directly from Hamza_Chart_Reader_Submodel/results/chart_submodel_handoff.csv.gz. His saved XGBoost used 47 inputs. The handoff contains ticker, date and probability; training count and per-row labels are unavailable. The reported train_n for a vote is the local training count.
- A1 and A2 share all 488 columns. Besides B1 and the chart inputs, the additional price/technical variables are Open, High, Low, Close, Volume, Daily Return, Days Between, Previous Close, ADX_14, Plus_DI_14, Minus_DI_14, SMA_10_scaled, SMA_20_scaled, SMA_50_scaled, SMA_100_scaled, SMA_200_scaled, EMA_9_scaled, EMA_12_scaled, EMA_20_scaled, EMA_26_scaled, EMA_50_scaled, EMA_100_scaled, EMA_200_scaled, MACD_line_scaled, MACD_signal_scaled, MACD_hist_scaled. SMA, EMA and MACD levels are divided by same-date adjusted close. The saved EDA computations use trailing ticker windows, backward shifts and exponentially weighted histories. Raw adjusted-price levels, ticker/date identifiers, targets and forward prices/returns are excluded from model inputs.
- Logistic fits use the notebook's training medians (empty columns retained), StandardScaler, constant categorical imputation, one-hot encoding with unknown levels ignored, and LogisticRegression(max_iter=1000). XGBoost uses Hamza's 150 histogram trees, depth 5, learning rate .05, row/column subsampling .8 and seed 42, with six CPU threads. A2 uses training category levels, native categorical and missing-value handling, and validation log-loss early stopping (patience 15, best round 19). Hamza's B2 probabilities are used as supplied.
- B3/B4 combine B1 and B2 UP probabilities at fixed logistic/XGBoost weights of 50/50, 25/75 and 75/25. C1 combines the two A models 50/50. Voting aligns both probability series and target labels by ticker/date. All predictions use a 0.5 decision threshold. Probability calibration was not evaluated.

## Timing and limitations

- Verified 440 of 440 FRED columns against cached observations using the notebook's daily one-panel-weekday lag or weekly one-business-day lag and forward fill. These are assumed availability dates. Actual releases can be later and the cached series can include historical revisions.
- GPR averages seven daily values Monday–Sunday and is first available the next Wednesday. All saved trading-date values were checked against the archived original daily Stata snapshot. Point-in-time vintages are needed to eliminate historical revisions. The stock universe, adjusted price history and static company metadata also reflect the supplied snapshot. Signals assume prediction after the closing bar.

## Handoff and feature coverage

Hamza's model trained through 2014-01-17; its first saved forecast is dated 2014-01-22. All models are compared on identical post-training ticker/date keys. Local training ends earlier, at the original split boundary. Outcomes come from local next-trading-day close changes. The handoff documents the same target but has no per-row outcomes to independently verify. Hamza's model was originally selected on a later period that includes overlap dates. The previously reported ~51.03% local validation accuracy used a different sample.

A1/A2 use the available technical input columns: swing_high_event, swing_low_event, v2_higher_high, v2_higher_low, v2_lower_high, v2_lower_low, distance_to_swing_high, distance_to_swing_low, bullish_bos, bearish_bos, candle_body_pct, upper_wick_pct, lower_wick_pct, close_position_in_range. The handoff exports probabilities only. Of Hamza's 47 features, 14 can be reconstructed from the available V2 code independently of missing base features. These enter A1/A2 alongside the local technical indicators. The saved probabilities enter B2/B3/B4 directly, without retraining Hamza's model.

## Locked test evaluation

Only **Separate-model vote 25/75** was evaluated after validation selection. On 501,205 held-out rows, accuracy was 49.83%, balanced accuracy 49.46%, UP precision 51.78%, recall 57.72%, F1 54.59%, and predicted UP 58.24%. Confusion matrix (TN, FP, FN, TP): (98595, 140755, 110701, 151154). Original notebook test scores were previously inspected, so this is a reused historical holdout. Small score differences have no statistical significance assessment.

## Reproduction

From the repository root with the project environment:

```sh
.venv/bin/python -B run_fusion_experiments.py --max-train 150000
```

Versions: pandas 3.1.0, numpy 2.5.4, scikit-learn 1.9.1, xgboost 3.4.1.
The CSV contains validation counts, metrics and confusion cells (rows actual DOWN/UP, columns predicted DOWN/UP). Reruns use a fresh numbered directory under results/fusion when earlier outputs exist.
