# Optimizing AI Trading Algorithms

A binary classifier that predicts the direction of XLV's (Health Care Select Sector SPDR
Fund) 5-day forward price movement, using price/volume technicals, VIX, and Google Trends
search interest in "recession" as features. Built around a full data-prep -> feature
engineering -> multicollinearity-reduction -> cross-validated hyperparameter tuning ->
evaluation -> feature-importance pruning pipeline with `RandomForestClassifier`.

## Data

- `xlv_data.csv`, `vix_data.csv` -- daily OHLCV bars, 2004-01-02 to 2024-03-28, pulled via `yfinance`.
- `google_trends_data.csv` -- monthly US search interest in "recession", pulled via `pytrends`.
  Google Trends data is only available from January 2004 onward (not Jan 2003, despite the
  notebook's framing), which is a real limitation of the source, not a gap in this dataset.

## Notebook

`ai_trading_optimization.ipynb` covers:

1. **Data prep** -- load/inspect all three sources, clean, engineer cyclical month + one-hot
   weekday features, historical returns (1/5/10/20-day), log volume, IBS, Bollinger Bands/RSI,
   and the binary target (positive vs. negative 5-day forward return)
2. **Multicollinearity** -- correlation heatmap, drop `bb_bbh`/`bb_bbl` (collinear with
   `bb_bbm`) and `bb_bbp` (collinear with `rsi`)
3. **Baseline** -- naive majority-class baseline: **55.42%** test accuracy
4. **Tuning** -- manual `max_depth` learning curves (overfitting clearly emerges by
   `max_depth=15`: ~99.8% train vs. ~45.2% CV accuracy) followed by `GridSearchCV` over
   `max_depth`/`min_samples_leaf`/`n_estimators`
5. **Evaluation** -- best full-feature model (`max_depth=2`) collapses to predicting the
   majority class almost everywhere (55.33% test accuracy, indistinguishable from baseline);
   after dropping low-importance features (weekday dummies, BB high/low indicators) and
   re-tuning, the reduced model reaches 55.72% test accuracy -- still only marginally above
   baseline

## Key finding

Across both the full and reduced feature sets, the tuned Random Forest fails to
meaningfully beat the naive "always predict the majority class" baseline. This matches the
course's framing: short-horizon direction prediction in liquid, efficient markets from this
kind of data is structurally hard, and the exercise is about the optimization/evaluation
pipeline itself rather than producing a profitable strategy.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn plotly yfinance ta scikit-learn pytrends jupyter
jupyter notebook ai_trading_optimization.ipynb
```
