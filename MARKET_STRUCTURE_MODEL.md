# Market-Structure and Geopolitical Stock Prediction Model

## Overview

This part of the project focuses on predicting **next-day stock price direction** by combining two main sources of information:

1. The **structure and behavior of the stock’s recent price chart**
2. **External market, economic, news, and geopolitical conditions**

The purpose is to model the way traders often analyze stocks. Instead of relying only on raw numerical values or traditional indicators, this approach attempts to identify the underlying patterns that create the shape of the chart, such as trends, peaks, troughs, breakouts, reversals, and support or resistance behavior.

The model will then combine those chart-based signals with information about what is happening in the broader market and world.

## Main Idea

Traders often make decisions by examining how a stock is moving over time rather than looking at one price value by itself.

For example, they may observe:

- Higher highs and higher lows
- Lower highs and lower lows
- Recent peaks and troughs
- Strong upward or downward trends
- Support and resistance areas
- Breakouts
- Reversals
- Consolidation periods
- Momentum changes
- Volatility changes
- Volume confirmation

The model will attempt to learn these same types of price-action relationships directly from historical market data.

The chart itself will **not** be converted into screenshots or images. Instead, the numerical time-series data will be processed so that the model can understand the same structural relationships that a trader would visually recognize on a chart.

## Market-Structure Features

The model may use features that describe the recent structure of the stock, including:

- Recent peaks
- Recent troughs
- Higher-high patterns
- Higher-low patterns
- Lower-high patterns
- Lower-low patterns
- Trend direction
- Trend slope
- Trend strength
- Distance from recent highs
- Distance from recent lows
- Support levels
- Resistance levels
- Breakout signals
- Breakdown signals
- Reversal signals
- Consolidation behavior
- Price momentum
- Volatility expansion or contraction
- Volume changes
- Volume confirmation of price movement

These features will allow the model to interpret the behavior of the price over a recent time window rather than treating each day as an isolated value.

## External Market and Geopolitical Information

The second part of the approach will analyze information outside of the individual stock.

Possible inputs include:

- Overall market movement
- Major market indexes
- Sector performance
- Interest-rate changes
- Inflation and economic reports
- Market volatility
- Company-related news
- Industry-related news
- Market sentiment
- International conflicts
- Government decisions
- Regulations
- Trade policies
- Major geopolitical events
- Other events that could affect investor behavior

These variables are intended to provide context for why a price pattern may or may not continue.

For example, a stock could show a strong upward trend, but major negative company news or a large market decline could change the probability of that trend continuing.

## Model Structure

The general prediction process will be:

**Recent Stock Price History**  
↓  
**Market-Structure / Price-Action Analysis**  
↓  
**Trend, Peak, Trough, Breakout, Momentum, and Volatility Features**

+

**Market Conditions, News, Economic Data, and Geopolitical Events**

↓

**Machine Learning Model**

↓

**Probability of Next-Day UP or DOWN Movement**

## Prediction Target

The model will use a binary classification target.

**yₜ = 1** if the next trading day's closing price is greater than the current day's closing price.

**yₜ = 0** if the next trading day's closing price is equal to or lower than the current day's closing price.

In simpler form:

**UP:** Cₜ₊₁ > Cₜ

**DOWN:** Cₜ₊₁ ≤ Cₜ

## Relationship to the Other Project Models

This approach will be developed alongside the other models used in the overall project.

Other models may focus more directly on numerical variables such as:

- Historical returns
- Technical indicators
- Financial variables
- Economic indicators
- Standard machine-learning features

Those models may use algorithms such as:

- Logistic Regression
- Decision Trees
- Random Forest
- Gradient Boosting
- Support Vector Machines
- Other classification models

This model will instead place additional emphasis on **how the recent price movement is structured**, similar to the way a trader interprets a chart.

The different models can then be compared or combined.

For example:

**Traditional Numerical Model**

+

**Market-Structure / Price-Action Model**

+

**News / Geopolitical / Market Context**

↓

**Combined Prediction**

↓

**Next-Day Stock Direction**

## Experimental Goal

The goal is to test whether representing stock price behavior through trader-style market-structure patterns provides additional predictive information beyond traditional numerical features.

The project will also test whether combining those patterns with broader market and geopolitical information improves prediction performance.

The model will not assume that chart patterns always predict future movement. Instead, the effectiveness of these features will be measured experimentally.

All training and testing should follow chronological order so that information from the future is never used to predict the past.

## Evaluation

The model may be evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC-AUC

The results can then be compared with the other prediction models used in the project.

The final objective is to determine whether a model that combines **price-action structure, broader market behavior, and geopolitical context** can provide more reliable next-day stock movement predictions than models that rely mainly on traditional numerical inputs.
