# Synthetic Data

This directory contains programmatically generated market scenario datasets used for
stress testing, controlled experiments, and quantum circuit benchmarking.

Synthetic data serves a different purpose from the processed real-market data in `../processed/`.
While processed data reflects actual historical market behavior, synthetic scenarios are
designed to test the optimizer under controlled, reproducible conditions — including
extreme market regimes that may not appear in the historical window.

---

## Directory Structure

```
synthetic/
├── scenarios/          Individual scenario datasets — one file per scenario
│   └── .gitkeep        Placeholder until scenarios are generated
└── README.md           (this file)
```

---

## Why Synthetic Data

The WISER program requires that no confidential or proprietary data be used.
Synthetic data satisfies this requirement while also providing:

1. **Controlled experiments** — test the optimizer with known ground-truth properties
   (e.g., a universe where asset 3 is always optimal)
2. **Stress testing** — simulate market conditions that are rare in historical data
   (e.g., 2008-style crisis, COVID crash, high-inflation regime)
3. **Scalability benchmarking** — generate universes of arbitrary size (N = 4, 8, 12, 16, 20)
   to measure how QAOA performance scales with problem size
4. **NISQ compatibility** — small synthetic universes (N ≤ 8) are used for quantum circuit
   experiments where qubit count is the binding constraint

---

## Scenario Catalogue

Each scenario is a self-contained dataset with the same schema as `../processed/`
(expected returns, covariance matrix, volatility, transaction costs) but with
parameters tuned to represent a specific market regime.

| Scenario File | Regime | Description |
|---|---|---|
| `scenario_bull_market.csv` | Bull market | High returns, low volatility, low correlations |
| `scenario_bear_market.csv` | Bear market | Negative returns, elevated volatility, high correlations |
| `scenario_high_volatility.csv` | Volatility spike | Normal returns, 2× historical volatility |
| `scenario_crisis.csv` | Market crisis | Severe drawdown, near-1 correlations, high transaction costs |
| `scenario_low_correlation.csv` | Diversification ideal | Uncorrelated assets — tests diversification benefit |
| `scenario_high_correlation.csv` | Concentration risk | Highly correlated assets — tests constraint enforcement |
| `scenario_n4.csv` | Small universe | N=4 assets — used for QAOA circuit validation |
| `scenario_n8.csv` | Medium universe | N=8 assets — primary QAOA benchmark |
| `scenario_n12.csv` | Large universe | N=12 assets — scalability test |
| `scenario_n20.csv` | Maximum universe | N=20 assets — NISQ upper bound |

---

## Scenario File Schema

Each scenario file in `scenarios/` follows this structure:

```
# Scenario metadata header
# scenario_name: bull_market
# n_assets: 10
# seed: 42
# generation_method: correlated_gbm
# regime: bull

# Section 1: Asset parameters
Asset_ID, Ticker, Expected_Return, Annualized_Volatility, Transaction_Cost, Sector

# Section 2: Covariance matrix (N×N labeled)
Ticker, ASSET_01, ASSET_02, ...
ASSET_01, ...
ASSET_02, ...
```

---

## Generation Method

Synthetic price series are generated using **Correlated Geometric Brownian Motion (GBM)**:

```
dSᵢ = μᵢ Sᵢ dt + σᵢ Sᵢ dWᵢ
```

Where the Wiener processes `dWᵢ` are correlated via a Cholesky decomposition of a
target correlation matrix `ρ_target`:

```
L = cholesky(ρ_target)
dW = L × dZ,   dZ ~ N(0, I)
```

This ensures the generated returns have the exact correlation structure specified
for each scenario.

**Implementation:** `src/data/loader.py → generate_synthetic_data()`

**Parameters per scenario:**

| Parameter | Description |
|---|---|
| `n_assets` | Number of assets in the universe |
| `n_days` | Number of simulated trading days |
| `mu_range` | Range for sampling expected returns `[μ_min, μ_max]` |
| `sigma_range` | Range for sampling volatilities `[σ_min, σ_max]` |
| `rho_target` | Target correlation structure (block diagonal, uniform, random) |
| `cost_range` | Range for sampling transaction costs `[c_min, c_max]` |
| `seed` | Random seed for full reproducibility |

---

## How Scenarios Are Used

```
synthetic/scenarios/scenario_n8.csv
        │
        ├──► experiments/scenario_analysis/        (saved experiment results)
        └──► src/optimization/benchmark.py         (scalability benchmarking)
```

---

## Generating Scenarios

Once `src/data/loader.py` is implemented:

```bash
# Generate all standard scenarios
python src/data/loader.py --mode synthetic --all-scenarios

# Generate a specific scenario
python src/data/loader.py --mode synthetic --scenario bull_market --n-assets 10 --seed 42
```

All generated files are saved to `scenarios/` and committed to git
(they are small, fully reproducible, and contain no real market data).

---

## Relationship to Real Market Data

Synthetic scenarios are calibrated to be statistically plausible by grounding
their parameter ranges in the real-market statistics from `../processed/`:

- `mu_range` is centered on the mean of `processed/expected_returns.csv`
- `sigma_range` is centered on the mean of `processed/volatility.csv`
- `rho_target` for the base scenario mirrors the structure of `processed/correlation_matrix.csv`

This ensures synthetic experiments are representative of real-world portfolio problems
while remaining fully reproducible and free of proprietary data.
