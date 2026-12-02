# Backtest results

Out-of-sample period: **2022-11-10 → 2026-11-19** · 5 stocks · 5-fold purged walk-forward · 5-day horizon, non-overlapping rebalances · long/flat threshold P(up) > 0.55 · costs 10 bps per unit turnover.

## Classification vs baselines (all OOS rows)

| model                       | accuracy   |   auc |
|:----------------------------|:-----------|------:|
| Always UP (baseline)        | 55.1%      | 0.5   |
| Momentum: sign of 5d return | 50.7%      | 0.497 |
| Logistic regression         | 49.2%      | 0.499 |
| XGBoost (tuned)             | 48.2%      | 0.487 |

## Strategy performance (net of costs unless noted)

| strategy                              |   sharpe_gross | cagr   | ann_vol   |   sharpe | max_drawdown   | hit_rate   |   avg_turnover |   avg_exposure |   n_periods |
|:--------------------------------------|---------------:|:-------|:----------|---------:|:---------------|:-----------|---------------:|---------------:|------------:|
| Buy & hold (equal weight)             |           1.08 | 27.1%  | 25.2%     |     1.08 | -27.8%         | 55.4%      |           0    |           1    |         202 |
| Momentum long/flat                    |           0.87 | 10.5%  | 15.7%     |     0.71 | -13.8%         | 50.0%      |           0.49 |           0.54 |         202 |
| LogReg long/flat                      |           0.68 | 5.7%   | 11.1%     |     0.55 | -21.2%         | 30.2%      |           0.29 |           0.31 |         202 |
| XGBoost long/flat                     |           0.69 | 3.6%   | 5.8%      |     0.63 | -4.6%          | 10.4%      |           0.08 |           0.08 |         202 |
| XGBoost long/short rank (mkt-neutral) |          -0.24 | -8.3%  | 15.0%     |    -0.51 | -42.7%         | 44.6%      |           0.79 |           1    |         202 |

![Equity curve](equity_curve.png)

## Cost sensitivity — XGBoost long/flat

|   cost_bps | cagr   |   sharpe |
|-----------:|:-------|---------:|
|          0 | 4.0%   |     0.69 |
|          5 | 3.8%   |     0.66 |
|         10 | 3.6%   |     0.63 |
|         20 | 3.1%   |     0.56 |

## Is the edge real?

- **Overall skill: permutation test on AUC (1010 non-overlapping obs):** AUC = 0.489 vs null 0.499, **p = 0.721**
- **Stock-picking skill: mean weekly rank IC (202 dates, returns shuffled within each date):** IC = +0.023 vs null +0.000, **p = 0.266**
- **Block bootstrap, Sharpe(XGBoost long/flat) − Sharpe(buy & hold):** -0.45, 95% CI [-1.77, +0.62]

## By volatility regime (XGBoost)

| regime   |    n | base_rate_up   | accuracy   |   auc |
|:---------|-----:|:---------------|:-----------|------:|
| low VIX  | 1690 | 53.8%          | 48.9%      | 0.504 |
| mid VIX  | 1685 | 53.4%          | 47.0%      | 0.457 |
| high VIX | 1675 | 58.2%          | 48.7%      | 0.507 |
