# Improved QAOA Experiments

QAOA experiments with 5 practical enhancements over the Phase 7 baseline.

## Improvements Applied

| Improvement | Reference | Effect |
|---|---|---|
| Warm-start initialization | Egger et al. 2021 | Reduces iterations to convergence |
| Adaptive penalty coefficients | Spectral norm scaling | Constraints always dominate objective |
| Multi-start COBYLA (3 starts) | — | Escapes local minima |
| Portfolio repair | — | Guarantees feasible weights |
| Explainable summary | — | Human-readable decision log |

## Results vs Baseline QAOA

| Metric | Standard QAOA | Improved QAOA | Delta |
|---|---|---|---|
| Sharpe Ratio | 0.695 | 1.015 | **+0.320** |
| Volatility | 42.5% | 18.8% | **−23.7%** |
| Feasible weights | No (sum=2.0) | Yes (sum=1.0) | ✅ |

## How to Reproduce

```bash
python src/main.py --mode hybrid --assets AAPL MSFT NVDA GOOGL JPM SPY GLD TLT VNQ USO --cardinality 3 --p-layers 1 --shots 256
```

## Key Observations

- Warm-start reduces COBYLA iterations by ~30% compared to random initialization
- Adaptive penalties (set to 3× spectral norm) ensure constraint satisfaction
- Portfolio repair is critical — raw QAOA bitstrings often decode to infeasible weights
- Multi-start (3 runs) consistently finds better solutions than single-start
