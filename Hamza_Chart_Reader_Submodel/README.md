# Hamza Chart Reader Submodel

This is the chart-reading / trader-style submodel for the Multifactor Stock Movement Prediction project.

The model numerically represents technical chart behavior including:

- trend and momentum
- higher highs / higher lows
- lower highs / lower lows
- swing highs / swing lows
- break of structure
- breakouts / breakdowns
- candlestick geometry
- volatility / consolidation
- volume confirmation

## Final Model

Winning model: XGBoost

ROC-AUC: 0.510960
MCC: 0.013988
F1: 0.503700

## File for Main-Model Integration

Use:

results/chart_submodel_handoff.csv.gz

After extracting, it contains:

Date
Ticker
chart_probability_up

`chart_probability_up` is the probability from this submodel that the next trading day's closing price will be higher than the current day's closing price.

Merge this output with the other submodel using:

Date + Ticker

Target definition:

1 = next trading day's Close > current Close
0 = next trading day's Close <= current Close
