# Next-day stock direction fusion experiments

Validation selected **Separate-model vote 25/75** on balanced accuracy, with accuracy as the tie-breaker. **Separate-model vote 25/75** ranked first on accuracy (balanced accuracy breaks accuracy ties).

| Model | Accuracy | Balanced accuracy | UP F1 |
|---|---:|---:|---:|
| Dummy baseline | 48.98% | 50.00% | 0.00% |
| Combined Logistic Regression | 51.15% | 50.16% | 67.32% |
| Combined XGBoost | 49.33% | 50.02% | 24.50% |
| My Logistic Regression | 51.07% | 50.08% | 67.30% |
| Chart XGBoost (V2 subset) | 49.93% | 50.35% | 37.69% |
| Separate-model vote 50/50 | 51.09% | 50.10% | 67.30% |
| Separate-model vote 25/75 | 51.37% | 50.39% | 67.40% |
| Separate-model vote 75/25 | 51.08% | 50.09% | 67.30% |
| Combined-feature vote 50/50 | 51.15% | 50.16% | 67.30% |

The selected model predicted UP on 98.14% of validation rows. The actual UP share was 51.02%. Its DOWN recall was 2.26%.

## Panel and features

The common panel has 1,854,819 unique (Ticker, Date) observations after complete-case filtering on the chart fields and excluding 0 chart/price target disagreements. UP means the next observed trading close for that ticker strictly exceeds today's close. Ties and declines are DOWN. The script uses 1 and 0 internally for UP and DOWN. Next dates are computed on full ticker histories before filtering.

The original 70/15/15 unique-date boundaries are 2007-05-15 and 2017-02-01. 373 boundary-crossing labels were purged. Eligible train/validation/test counts are 890,777/458,427/505,242. Every primary fit used the same 150,000 training keys and every primary validation score used all 458,427 validation keys. A binding training cap samples keys without replacement, independently of labels (seed 42).

- B1 uses the requested separate specification (448 inputs): four OHLC returns relative to the prior close, log1p volume, 440 FRED columns, weekly lagged GPR, sector and industry. The current MacroEcon Model - GPR notebook also has a broader feature configuration.
- B2 uses 14 verified V2 features (proxy). Chart columns: swing_high_event, swing_low_event, v2_higher_high, v2_higher_low, v2_lower_high, v2_lower_low, distance_to_swing_high, distance_to_swing_low, bullish_bos, bearish_bos, candle_body_pct, upper_wick_pct, lower_wick_pct, close_position_in_range.
- A1 and A2 share all 488 columns. Besides B1 and the chart inputs, the additional price/technical variables are Open, High, Low, Close, Volume, Daily Return, Days Between, Previous Close, ADX_14, Plus_DI_14, Minus_DI_14, SMA_10_scaled, SMA_20_scaled, SMA_50_scaled, SMA_100_scaled, SMA_200_scaled, EMA_9_scaled, EMA_12_scaled, EMA_20_scaled, EMA_26_scaled, EMA_50_scaled, EMA_100_scaled, EMA_200_scaled, MACD_line_scaled, MACD_signal_scaled, MACD_hist_scaled. SMA, EMA and MACD levels are divided by same-date adjusted close. The saved EDA computations use trailing ticker windows, backward shifts and exponentially weighted histories. Raw adjusted-price levels, ticker/date identifiers, targets and forward prices/returns are excluded from model inputs.
- Logistic fits use the notebook's training medians (empty columns retained), StandardScaler, constant categorical imputation, one-hot encoding with unknown levels ignored, and LogisticRegression(max_iter=1000). XGBoost uses Hamza's 150 histogram trees, depth 5, learning rate .05, row/column subsampling .8 and seed 42, with six CPU threads. A2 uses training category levels, native categorical and missing-value handling, and validation log-loss early stopping (patience 15, best round 19). B2 follows Hamza's complete-case chart filtering and fixed round count.
- B3/B4 combine B1 and B2 UP probabilities at fixed logistic/XGBoost weights of 50/50, 25/75 and 75/25. C1 combines the two A models 50/50. Voting aligns both probability series and target labels by ticker/date. All predictions use a 0.5 decision threshold. Probability calibration was not evaluated.

## Timing and limitations

- Verified 440 of 440 FRED columns against cached observations using the notebook's daily one-panel-weekday lag or weekly one-business-day lag and forward fill. These are assumed availability dates. Actual releases can be later and the cached series can include historical revisions.
- GPR averages seven daily values Monday–Sunday and is first available the next Wednesday. All saved trading-date values were checked against the archived original daily Stata snapshot. Point-in-time vintages are needed to eliminate historical revisions. The stock universe, adjusted price history and static company metadata also reflect the supplied snapshot. Signals assume prediction after the closing bar.

**Exact chart replication was blocked.** The repository includes Hamza's 47-feature manifest and chartReaderV2.add_v2, but lacks both stock_features.csv and chart_reader_v2_features.csv and the generator for the 31 base variables. The primary proxy uses the 14 independently reproducible winning-model features from add_v2. The two additional V2 confirmations require base breakout flags. Neither those flags nor the missing base formulas were inferred. The V2 source uses backward shifts, trailing windows and forward fill, with a truncation check on a ticker. The primary B2 and separate votes therefore measure a reduced model. Supply an original chart feature table with --chart-features to run the full model. Review the upstream base generator for historical availability when it is supplied.

## Saved-model overlap

Hamza's published model used an 80/20 date split and trained through 2014-01-17. The published handoff starts on 2014-01-22 and intersects 147,905 validation keys. The CSV's handoff-overlap rows are a separate diagnostic with different training windows. The supplied handoff contains keys and probabilities only. Its documented target matches the project definition, but its per-row labels and exact training count cannot be checked from that file. The overlap uses locally reconstructed labels. The published winner was selected using ROC-AUC on its later period, which includes these overlap dates. Historical notebook scores, the reported ~51.03% accuracy and Hamza's original report are not matched validation baselines.
- My Logistic Regression: accuracy 51.52%, balanced accuracy 50.00%.
- Saved Hamza XGBoost: accuracy 50.17%, balanced accuracy 50.20%.
- Actual handoff vote 50/50: accuracy 51.52%, balanced accuracy 50.00%.

## Locked test evaluation

Only **Separate-model vote 25/75** was evaluated after validation selection. On 505,242 held-out rows, accuracy was 49.83%, balanced accuracy 49.46%, UP precision 51.77%, recall 57.70%, F1 54.58%, and predicted UP 58.22%. Confusion matrix (TN, FP, FN, TP): (99486, 141851, 111624, 152281). Original notebook test scores were previously inspected, so this is a reused historical holdout. Small score differences have no statistical significance assessment.

## Reproduction

From the repository root with the project environment:

```sh
.venv/bin/python -B scripts/run_fusion_experiments.py --max-train 150000
```

Versions: pandas 3.1.0, numpy 2.5.4, scikit-learn 1.9.1, xgboost 3.4.1.
The CSV contains validation counts, metrics and confusion cells (rows actual DOWN/UP, columns predicted DOWN/UP). Reruns use a fresh numbered directory under results/fusion when earlier outputs exist.
