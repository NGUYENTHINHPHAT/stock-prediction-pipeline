# Backtest results

Out-of-sample period: **2022-11-10 → 2026-11-19** · 5 stocks · 5-fold purged walk-forward · 5-day horizon, non-overlapping rebalances · long/flat threshold P(up) > 0.55 · costs 10 bps per unit turnover.

## Classification vs baselines (all OOS rows)

| model                       | accuracy   |   auc |
|:----------------------------|:-----------|------:|
| Always UP (baseline)        | 55.1%      | 0.5   |
| Momentum: sign of 5d return | 50.7%      | 0.497 |
| Logistic regression         | 49.2%      | 0.499 |
| XGBoost (tuned)             | 51.4%      | 0.512 |

## Strategy performance (net of costs unless noted)

| strategy                              |   sharpe_gross | cagr   | ann_vol   |   sharpe | max_drawdown   | hit_rate   |   avg_turnover |   avg_exposure |   n_periods |
|:--------------------------------------|---------------:|:-------|:----------|---------:|:---------------|:-----------|---------------:|---------------:|------------:|
| Buy & hold (equal weight)             |           1.08 | 27.1%  | 25.2%     |     1.08 | -27.8%         | 55.4%      |           0    |           1    |         202 |
| Momentum long/flat                    |           0.87 | 10.5%  | 15.7%     |     0.71 | -13.8%         | 50.0%      |           0.49 |           0.54 |         202 |
| LogReg long/flat                      |           0.68 | 5.7%   | 11.1%     |     0.55 | -21.2%         | 30.2%      |           0.29 |           0.31 |         202 |
| XGBoost long/flat                     |           0.84 | 4.9%   | 6.8%      |     0.73 | -7.2%          | 20.3%      |           0.16 |           0.16 |         202 |
| XGBoost long/short rank (mkt-neutral) |          -0.22 | -6.8%  | 13.5%     |    -0.45 | -40.0%         | 46.5%      |           0.61 |           1    |         202 |

![Equity curve](equity_curve.png)

## Cost sensitivity — XGBoost long/flat

|   cost_bps | cagr   |   sharpe |
|-----------:|:-------|---------:|
|          0 | 5.7%   |     0.84 |
|          5 | 5.3%   |     0.78 |
|         10 | 4.9%   |     0.73 |
|         20 | 4.0%   |     0.61 |

## Is the edge real?

- **Overall skill: permutation test on AUC (1010 non-overlapping obs):** AUC = 0.519 vs null 0.499, **p = 0.149**
- **Stock-picking skill: mean weekly rank IC (202 dates, returns shuffled within each date):** IC = -0.017 vs null -0.002, **p = 0.646**
- **Block bootstrap, Sharpe(XGBoost long/flat) − Sharpe(buy & hold):** -0.35, 95% CI [-1.63, +0.56]

## By volatility regime (XGBoost)

| regime   |    n | base_rate_up   | accuracy   |   auc |
|:---------|-----:|:---------------|:-----------|------:|
| low VIX  | 1690 | 53.8%          | 50.8%      | 0.519 |
| mid VIX  | 1685 | 53.4%          | 50.8%      | 0.499 |
| high VIX | 1675 | 58.2%          | 52.5%      | 0.528 |
