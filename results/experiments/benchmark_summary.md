# Honest Portfolio Optimization Benchmark Summary

## Baselines (10 Assets, K=3, max_weight=40%, lambda=2.0)

| Method | Status / Scope | Expected Return | Volatility | Sharpe Ratio | Utility |
|---|---|---|---|---|---|
| Classical Markowitz | continuous relaxation, no cardinality limit (4 assets) | 0.2908 | 0.2363 | 1.0615 | 0.179155 |
| Brute-Force Best K=3 | Exact optimum over C(10,3)=120 (AAPL, NVDA, GLD) | 0.2912 | 0.2382 | 1.0547 | 0.177760 |
| Random Feasible K=3 | Mean over 20 seeds (exact CVXPY weights) | — | — | 0.5648 ± 0.3381 | 0.082896 ± 0.052004 |

## Legacy 20-Qubit Weight-Bits Audit (Raw Pre-Repair)

| Legacy Solver | Raw Status (Before Repair) | Notes |
|---|---|---|
| Standard QAOA (20 qubits) | **infeasible: weights sum to 2.0000** | Excluded from ranking because raw output violates constraints |
| Improved QAOA (20 qubits) | raw infeasible (sum=1.7500, n=3); repaired_delta=0.416667 | Post-repair Sharpe=0.5000 comes from classical repair |

## Select-K QAOA Results (1 Qubit per Asset, CVaR alpha=0.25, mean ± std)

| Variant | Depth | Feasible Fraction | P(Best Subset) | Approx. Ratio | Utility Gap | Winner Sharpe |
|---|---|---|---|---|---|---|
| SelectKQAOA (penalty_x) | p=1 | 0.395 ± 0.087 | 0.0034 ± 0.0024 | -41.418 ± 17.974 | 0.01931 ± 0.01479 | 0.9781 ± 0.0643 |
| SelectKQAOA (penalty_x) | p=2 | 0.430 ± 0.109 | 0.0052 ± 0.0039 | -45.434 ± 19.455 | 0.01217 ± 0.01132 | 1.0107 ± 0.0443 |
| SelectKQAOA (penalty_x) | p=3 | 0.418 ± 0.067 | 0.0057 ± 0.0026 | -57.459 ± 20.020 | 0.01467 ± 0.01370 | 0.9984 ± 0.0561 |
| SelectKQAOA (penalty_x) | p=4 | 0.504 ± 0.099 | 0.0049 ± 0.0032 | -46.862 ± 14.010 | 0.01513 ± 0.01079 | 1.0002 ± 0.0417 |
| SelectKQAOA (xy) | p=1 | 1.000 ± 0.000 | 0.0141 ± 0.0063 | +0.054 ± 0.027 | 0.01194 ± 0.01932 | 1.0070 ± 0.0888 |
| SelectKQAOA (xy) | p=2 | 1.000 ± 0.000 | 0.0186 ± 0.0055 | +0.043 ± 0.041 | 0.01202 ± 0.01229 | 1.0102 ± 0.0474 |
| SelectKQAOA (xy) | p=3 | 1.000 ± 0.000 | 0.0249 ± 0.0100 | +0.047 ± 0.046 | 0.01012 ± 0.01500 | 1.0143 ± 0.0637 |
| SelectKQAOA (xy) | p=4 | 1.000 ± 0.000 | 0.0178 ± 0.0095 | +0.042 ± 0.048 | 0.01268 ± 0.00990 | 1.0077 ± 0.0380 |
