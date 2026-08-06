# Baseline Experiments — Classical MVO

Classical solver baseline results used for benchmarking comparison against QAOA.

## Results

| Experiment | Assets | Sharpe | Return | Volatility | Runtime |
|---|---|---|---|---|---|
| 5-asset MVO | AAPL, MSFT, NVDA, GOOGL, JPM | 0.8105 | 31.2% | 33.5% | 0.012s |
| 10-asset MVO | All 10 assets | 1.0615 | 29.1% | 23.6% | 0.075s |

## How to Reproduce

```bash
python src/main.py --mode classical --assets AAPL MSFT NVDA GOOGL JPM --output results/classical/5asset_run.json
python src/main.py --mode classical --assets AAPL MSFT NVDA GOOGL JPM SPY GLD TLT VNQ USO --output results/classical/10asset_run.json
```

## Key Observations

- Classical MVO is extremely fast (< 0.1s) and globally optimal for the convex relaxation
- Cannot enforce discrete cardinality constraints natively (requires mixed-integer programming)
- Serves as the upper-bound benchmark for quantum solver comparison
