# Summary of Changes (Plain-English Guide)

This document explains every improvement made to the repository in simple terms so you can walk through and defend every line of code.

---

## Why We Redesigned the Quantum Pipeline

In the original 20-qubit setup, each asset used 2 binary bits to represent weights (`0%, 25%, 50%, 75%`). That caused two major problems:
1. **Brittle penalties**: Trying to force `sum(w) = 1` and `w_i <= 0.40` inside a QUBO required squaring `(w_i - 0.40)^2`, which pulled *every* asset toward 40% weight instead of capping it.
2. **Infeasible raw outputs**: Standard QAOA returned weights summing to `2.00`, and Improved QAOA returned raw weights summing to `1.75` — it only looked good because classical post-processing (`repair_weights`) fixed the numbers afterward.

Our new design splits the problem cleanly:
- **Quantum part (1 qubit per asset = 10 qubits)**: Decide **which $K=3$ assets** to hold ($z_i \in \{0, 1\}$).
- **Classical part (CVXPY)**: Given the chosen $K$ assets, compute the **exact optimal weights** in milliseconds (`sum = 1`, `0 <= w <= 0.40`).

---

## Task-by-Task Changes

### 1. New 1-Qubit-per-Asset Selection QUBO — `src/quantum/selection_qubo.py`
- **`build_selection_qubo(problem, K, risk_aversion, penalty_mult=2.0)`**: Builds a symmetric $n \times n$ QUBO matrix where bit $z_i = 1$ means "include asset $i$". It minimizes the equal-weight Markowitz score $\lambda z^T \Sigma z / K^2 - \mu^T z / K$ plus the cardinality penalty $P(\sum z_i - K)^2$.
- **`compute_selection_penalty(...)`**: Computes $P = \text{penalty\_mult} \cdot (\max|\mu|/K + \lambda \max_i \sum_j |\Sigma_{ij}| / K^2)$. In plain words, $P$ is an upper bound on how much adding or dropping one single asset can improve the portfolio score, so breaking the $K=3$ rule can never pay off.
- **`verify_selection_energy_table(...)`**: For $n \le 12$, checks all $2^n$ bitstrings and proves two things: (1) the Ising energy from `qubo_to_ising` matches the QUBO energy up to a constant for every bitstring, and (2) the lowest-energy state always has exactly $K$ ones.

### 2. Exact Subset Allocation & Brute-Force Baseline — `src/optimization/classical_optimizer.py`
- **`allocate_subset(problem, subset, max_weight)`**: Takes a chosen subset of $K$ assets, runs CVXPY (`CLARABEL`) restricted only to those $K$ assets with $\sum w_i = 1$ and $0 \le w_i \le w_{\max}$, and returns a full-length weight vector (zeros for unselected assets).
- **`brute_force_best_subset(problem, K, max_weight)`**: Loops over all $\binom{n}{K}$ subsets ($\binom{10}{3} = 120$ for our dataset), solves `allocate_subset` for each, and ranks them by Markowitz utility $\mu^T w - \lambda w^T \Sigma w$. This gives the **true exact $K$-asset optimum** (`['AAPL', 'NVDA', 'GLD']`, Sharpe `1.0547`).

### 3. New Select-K QAOA Solver — `src/quantum/selection_qaoa.py`
- **`SelectKQAOASolver`**: Supports two quantum circuit variants:
  - `variant="penalty_x"`: Starts in uniform superposition $|+\rangle^n$ and uses standard `RX` mixers (relies on penalty $P$ to enforce $K$).
  - `variant="xy"`: Starts in the **Dicke state** $|D_K^n\rangle$ (an equal superposition of only the $\binom{n}{K}$ valid weight-$K$ bitstrings — built via `StatePreparation` for $n \le 8$ and Aer `set_statevector` for ideal larger runs) and uses an **XY ring mixer** (`RXX + RYY` on even pairs, odd pairs, and wrap-around `(n-1, 0)`). Because `RXX + RYY` swaps `01 <-> 10` without changing the number of ones, an ideal `xy` circuit keeps **100% of samples at exactly $K$ assets**.
- **`cvar_energy(counts, model, alpha)`**: Supports both `"mean"` and `"cvar"` objectives. CVaR averages only the best $\alpha$-fraction (e.g., lowest 25%) of sampled energies so COBYLA focuses on boosting top candidates rather than getting distracted by bad high-energy shots.
- **Shortlist + exact allocation**: After multi-start COBYLA finishes, we take the top-$N$ most frequent feasible subsets, run `allocate_subset()` on each, and return the best one by utility along with the full shortlist.

### 4. Fixing Known Flaws in the Legacy 20-Qubit Pipeline — `src/quantum/qubo.py`, `src/quantum/improved_qaoa.py`, `src/quantum/qaoa.py`
- **Deprecated flawed penalties in `qubo.py`**: Kept `_max_weight_penalty_matrix` and `_cardinality_penalty_matrix` for backwards compatibility, marked them `DEPRECATED` (with `DeprecationWarning`), and documented why they fail:
  - `_max_weight_penalty_matrix` penalizes $\sum (w_i - w_{\max})^2$, which pulls *all* weights (even $0$) toward $w_{\max}$.
  - `_cardinality_penalty_matrix` only inspects the most significant bit (MSB) of each asset, missing weights like `0.25` (`bits = [0, 1]`).
- **Fixed `adaptive_penalties` in `improved_qaoa.py`**: Replaced `max(3 * ||Q_risk||_2, 1.0)` (which always hit the hard-coded `1.0` floor) with the objective-improvement bound from `compute_selection_penalty`.
- **Honest starting-angle docs**: Updated `warm_start_params` (and `qaoa.py`'s `warm_start`) to clarify it only sets heuristic initial COBYLA angles and is **not** Egger et al. (2021) state-rotation warm-starting.
- **Pre-repair audit metadata**: `ImprovedQAOASolver` now records `raw_feasible` (before repair), `repaired` (bool), and `repair_max_delta` in `PortfolioSolution.metadata`.

### 5. Honest Benchmark — `run_benchmark.py`
- Compares against three transparent baselines:
  1. Continuous Markowitz (`"continuous relaxation, no cardinality limit"`, not `"ceiling"`).
  2. Exact Brute-Force Best $K=3$ (`Sharpe = 1.0547`).
  3. Random Feasible $K=3$ averaged over 20 seeds (`Sharpe = 0.5648 ± 0.3381`).
- Sweeps `SelectKQAOASolver` over $p \in \{1, 2, 3, 4\}$, `penalty_x` and `xy`, across 20 seeds (`42..61`), reporting `mean ± std` for: feasible shot fraction, probability of sampling the best subset `P(best)`, approximation ratio `(E_mean_feasible - E_sampled) / (E_mean_feasible - E_min)`, utility gap, and winner Sharpe ratio.
- Flags legacy Standard QAOA honestly (`infeasible: weights sum to 2.0000`) instead of ranking it, and reports legacy Improved QAOA's raw pre-repair state (`raw infeasible (sum=1.7500)`).
- Saves `results/experiments/selection_benchmark.csv`, `experiments/results/selection_benchmark_results.json`, `results/experiments/comparison_plot.png`, and `results/experiments/benchmark_summary.md`.
- Adds `--noisy` flag using `AerSimulator.from_backend(FakeSherbrooke())` with `transpile(optimization_level=3)` and reduced iterations.

### 6. Data Hygiene — `copilot/backend/generate_demo_data.py`, `datasets/README.md`
- Renamed `copilot/backend/generate_sample_data.py` to `copilot/backend/generate_demo_data.py` and changed its output directory to `datasets/demo/` so it never overwrites the real preprocessed Yahoo Finance files in `datasets/processed/`.
- Updated `README.md` Step 2, `src/main.py`, and `copilot/backend/app.py` (which now reads price history from `datasets/raw/yahoo_finance/` or `datasets/demo/`).
- Investigated why NVDA's expected return prints as `+0.5000` in `datasets/processed/preprocessing_report.md`: verified from `datasets/raw/yahoo_finance/NVDA.csv` (2014–2026) that the unrounded annualized mean log return is `0.49999380`, which simply rounds to `+0.5000` at 4 decimal places — there is **no artificial cap**.

### 7. Documentation Honesty — `README.md`, `docs/`
- Removed misleading `"strictly enforces K"` / `"95.3% of the optimality gap"` claims for post-repair legacy 20-qubit QAOA, recomputed gaps against the fair $K=3$ baselines, and added an explicit **Limitations** section (simulator-only, single dataset, shallow depth $p \in \{1..4\}$, raw QAOA near random at small $p$).
- Updated `docs/Research_Gaps.md` so Gap 1 matches the objective-bound penalty in code.
- Corrected `docs/Literature_Review.md` (Farhi et al. 2015 is about fully connected spin glasses / SK model, not "QUBO on quantum hardware").
- Aligned test counts in `README.md` to match the actual `pytest` suite.

### 8. Tests — `tests/`
- Added `tests/test_selection_qubo.py` (Ising round trip, full $2^n$ energy table check, min-energy feasibility, no `1.0` floor).
- Added `tests/test_selection_qaoa.py` (XY ring mixer Hamming-weight conservation via ideal `Statevector`, exact hand-checked `cvar_energy`, end-to-end `xy` and `penalty_x` solves).
- Updated `tests/test_classical.py` (`allocate_subset` cap/sum/zeros, `brute_force_best_subset` verified against an independent CVXPY loop).
- Updated `tests/test_improved_qaoa.py` (removed the old `1.0` penalty floor assertion and added checks for `raw_feasible`, `repaired`, and `repair_max_delta`).
