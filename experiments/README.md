# Experiments

Reproducible experiment runs comparing classical and quantum portfolio optimization.

## Structure

| Folder | Description |
|---|---|
| `baseline/` | Classical solver results (mean-variance, max-Sharpe) |
| `improved_qaoa/` | QAOA with warm-starting and adaptive penalties |
| `scenario_analysis/` | Performance under different market regimes |
| `comparison/` | Head-to-head classical vs. quantum comparison |
| `results/` | Aggregated JSON/CSV results from all experiments |

## Running Experiments

```bash
# Run baseline classical experiment
python src/main.py --mode classical --assets AAPL MSFT NVDA GOOGL JPM

# Run QAOA experiment
python src/main.py --mode qaoa --assets AAPL MSFT NVDA GOOGL JPM --cardinality 3 --p-layers 2

# Run improved QAOA
python src/main.py --mode hybrid --assets AAPL MSFT NVDA GOOGL JPM --cardinality 3
```

## Reproducibility

All experiments use `RANDOM_SEED = 42` (set in `src/config/settings.py`).
Results are saved to `results/experiments/` as JSON and CSV files.
