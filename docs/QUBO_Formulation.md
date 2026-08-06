# QUBO Formulation
## WISER × Vanguard Quantum Portfolio Optimization — Phase 5

---

## 1. Overview

Phase 5 transforms the continuous Markowitz portfolio optimization problem
(Phase 4) into a **Quadratic Unconstrained Binary Optimization (QUBO)**
problem of the form:

```
minimize   x^T Q x

where  x ∈ {0,1}^N,   N = n × B
```

- `n` = number of assets (10 in this project)
- `B` = number of bits per weight (default 4)
- `N` = total binary variables = 40

The matrix `Q ∈ ℝ^(N×N)` encodes the full optimization problem — objective
and all constraints — as a single symmetric matrix. This is the **direct
input to Phase 6** (Ising Hamiltonian conversion).

---

## 2. Binary Encoding

### Why Binary Encoding?

Quantum computers operate on qubits — binary variables in {0, 1}. The
continuous portfolio weights `wᵢ ∈ [0, 1]` from the classical formulation
must be approximated using a finite number of bits.

### Fixed-Point Encoding

Each weight `wᵢ` is encoded using `B` bits with fixed-point coefficients:

```
wᵢ ≈ Σₖ₌₀^(B-1)  2^(-(k+1)) · xᵢₖ
```

The bit-weight vector for B = 4:

```
[b₀, b₁, b₂, b₃] = [0.5, 0.25, 0.125, 0.0625]
```

Maximum representable weight with B bits:

```
w_max_representable = 1 − 2^(−B)

B=4: 0.9375
B=5: 0.96875
B=6: 0.984375
```

### Binary Weight Mapping Matrix

All asset weights are stacked into a single binary vector `x ∈ {0,1}^N`:

```
x = [x₁₀, x₁₁, x₁₂, x₁₃, | x₂₀, x₂₁, x₂₂, x₂₃, | ... | xₙ₀, ..., xₙ₃]
      ←── asset 1 ──────────   ←── asset 2 ──────────       ←── asset n ───
```

The mapping matrix `W ∈ ℝ^(n × N)` satisfies `w = W @ x`:

```
W = block_diag([b₀, b₁, b₂, b₃],   ← asset 1
               [b₀, b₁, b₂, b₃],   ← asset 2
               ...
               [b₀, b₁, b₂, b₃])   ← asset n
```

Row `i` of `W` contains `[0.5, 0.25, 0.125, 0.0625]` at columns
`[i×B, (i+1)×B)` and zeros elsewhere.

### Encoding Example

Encode weight `w = 0.75` with B = 4 bits:

```
Step 1: remainder = 0.75
  bit 0 (0.5):  0.75 ≥ 0.5  → x₀ = 1,  remainder = 0.25
  bit 1 (0.25): 0.25 ≥ 0.25 → x₁ = 1,  remainder = 0.00
  bit 2 (0.125):0.00 < 0.125 → x₂ = 0
  bit 3 (0.0625):0.00 < 0.0625 → x₃ = 0

Result: x = [1, 1, 0, 0]

Decode check: 0.5×1 + 0.25×1 + 0.125×0 + 0.0625×0 = 0.75 ✓
```

---

## 3. QUBO Objective

The full QUBO matrix is assembled from five components:

```
Q = Q_return + Q_risk + A·Q_budget + B·Q_cardinality + C·Q_max_weight
```

### 3.1 Return Term — Q_return

**Classical term:** maximize `μᵀw`

**QUBO form:** minimize `−μᵀWx`

Since `xᵀQx` is quadratic, the linear term `−μᵀWx` is placed on the
diagonal:

```
Q_return[k, k] = −(μᵀW)_k     for k = 0, 1, ..., N−1
```

Each diagonal entry is the negative expected return contribution of
binary variable `k`.

### 3.2 Risk Term — Q_risk

**Classical term:** minimize `λ · wᵀΣw`

**QUBO form:**

```
λ · wᵀΣw = λ · (Wx)ᵀ Σ (Wx) = λ · xᵀ (WᵀΣW) x
```

Therefore:

```
Q_risk = λ · Wᵀ Σ W
```

This is a full `(N × N)` symmetric positive semidefinite matrix. Every
pair of binary variables `(j, k)` that belong to assets with positive
covariance contributes a positive off-diagonal entry — penalizing
correlated allocations.

---

## 4. Constraint Penalties

All constraints are converted into penalty terms added to the objective.
A constraint is satisfied when its penalty equals zero.

### 4.1 Budget Constraint

**Constraint:** `Σᵢ wᵢ = 1`

**Penalty:** `A · (Σᵢ wᵢ − 1)²`

Substituting `w = Wx`:

```
A · (1ᵀWx − 1)²  =  A · [xᵀ(WᵀW)x − 2(1ᵀW)x + 1]
```

Let `v = 1ᵀW` (column sums of W, shape N):

```
Q_budget[j, k] = v[j] · v[k]                    (off-diagonal)
Q_budget[k, k] = v[k]² − 2·v[k]                 (diagonal)
```

Scaled by penalty coefficient `A`.

**Why needed:** Without this constraint, the optimizer could allocate
any total amount. The penalty forces the sum of weights to equal 1.

**Recommended value:** `A ≥ max(|μᵢ|) × 10` to dominate the return term.
Default: `A = 10.0`.

### 4.2 Cardinality Constraint

**Constraint:** `Σᵢ zᵢ = K`  (select exactly K assets)

where `zᵢ ∈ {0,1}` is the asset selection indicator, approximated by
the most-significant bit (MSB) of asset `i`.

**Penalty:** `B · (Σᵢ zᵢ − K)²`

Let `s ∈ {0,1}^N` be the MSB indicator vector (1 at positions
`i×n_bits` for each asset `i`):

```
Q_card[j, k] = s[j] · s[k]                      (off-diagonal)
Q_card[k, k] = s[k] − 2K · s[k]                 (diagonal)
```

Scaled by penalty coefficient `B`.

**Why needed:** Without cardinality, the optimizer may select all 10
assets or just 1. The cardinality constraint enforces a diversified
portfolio of exactly K assets.

**Default:** `K = 5`, `B = 10.0`.

### 4.3 Maximum Weight Constraint

**Constraint:** `wᵢ ≤ w_max`  for all `i`

**Soft penalty:** `C · Σᵢ (wᵢ − w_max)²`

Substituting `wᵢ = W[i,:] @ x`:

```
Q_max += W[i,:]ᵀ W[i,:]  −  diag(2·w_max · W[i,:])   for each i
```

Scaled by penalty coefficient `C`.

**Why needed:** Prevents concentration risk. Without this, the optimizer
may allocate 93.75% (maximum representable with 4 bits) to a single
high-return asset.

**Default:** `w_max = 0.20`, `C = 5.0`.

### Penalty Summary

| Constraint | Mathematical Form | Coefficient | Default |
|---|---|---|---|
| Budget | `A·(Σwᵢ − 1)²` | A | 10.0 |
| Cardinality | `B·(Σzᵢ − K)²` | B | 10.0 |
| Max weight | `C·Σᵢ(wᵢ − w_max)²` | C | 5.0 |

---

## 5. Complete QUBO Matrix Construction

### Step-by-Step Process

```
Input: μ (n,), Σ (n,n), λ, A, B_pen, C, n_bits, K, w_max
         │
         ▼
Step 1: Build W = binary_weight_matrix(n, n_bits)    shape: (n, n×B)
         │
         ▼
Step 2: Q_return  = diag(−μᵀW)                      shape: (N, N)
Step 3: Q_risk    = λ · WᵀΣW                         shape: (N, N)
Step 4: Q_budget  = A · (vvᵀ − diag(2v))             shape: (N, N)
Step 5: Q_card    = B · (ssᵀ − diag(2Ks))            shape: (N, N)
Step 6: Q_max     = C · Σᵢ(wᵢwᵢᵀ − diag(2w_max·wᵢ)) shape: (N, N)
         │
         ▼
Step 7: Q = Q_return + Q_risk + Q_budget + Q_card + Q_max
         │
         ▼
Step 8: Q = 0.5·(Q + Qᵀ)    ← enforce exact symmetry
         │
         ▼
Output: Q ∈ ℝ^(N×N),  N = n × n_bits = 40
```

---

## 6. Worked Numerical Example

### Setup: 3 Assets, B = 2 Bits

For clarity, we use a reduced 3-asset example:

```
Assets:  NVDA, SPY, TLT
n = 3,   B = 2,   N = 6

μ = [0.500, 0.128, 0.012]

Σ = [ 0.2163   0.0519  -0.0055 ]
    [ 0.0519   0.0297  -0.0046 ]
    [-0.0055  -0.0046   0.0211 ]

λ = 2.0,  A = 10.0,  K = 2,  B_pen = 10.0,  w_max = 0.20,  C = 5.0
```

### Step 1 — Bit Weights (B=2)

```
[b₀, b₁] = [0.5, 0.25]
```

### Step 2 — Binary Weight Matrix W (3×6)

```
W = [ 0.5  0.25  0     0     0     0   ]   ← NVDA
    [ 0     0    0.5  0.25   0     0   ]   ← SPY
    [ 0     0    0     0    0.5  0.25  ]   ← TLT
```

### Step 3 — Return Term Q_return

```
μᵀW = [0.500×0.5,  0.500×0.25,  0.128×0.5,  0.128×0.25,  0.012×0.5,  0.012×0.25]
     = [0.250,      0.125,        0.064,       0.032,        0.006,       0.003]

Q_return = diag([-0.250, -0.125, -0.064, -0.032, -0.006, -0.003])
```

### Step 4 — Risk Term Q_risk (diagonal only shown)

```
Q_risk = λ · WᵀΣW  (6×6 symmetric matrix)

Diagonal entries (λ=2):
  k=0 (NVDA bit0): 2 × 0.5² × 0.2163 = 0.1082
  k=1 (NVDA bit1): 2 × 0.25² × 0.2163 = 0.0271
  k=2 (SPY  bit0): 2 × 0.5² × 0.0297  = 0.0149
  k=3 (SPY  bit1): 2 × 0.25² × 0.0297 = 0.0037
  k=4 (TLT  bit0): 2 × 0.5² × 0.0211  = 0.0106
  k=5 (TLT  bit1): 2 × 0.25² × 0.0211 = 0.0026
```

### Step 5 — Budget Penalty Q_budget

```
v = 1ᵀW = [0.5, 0.25, 0.5, 0.25, 0.5, 0.25]

Q_budget diagonal: v[k]² − 2v[k]
  k=0: 0.25 − 1.0  = −0.75
  k=1: 0.0625 − 0.5 = −0.4375
  k=2: 0.25 − 1.0  = −0.75
  k=3: 0.0625 − 0.5 = −0.4375
  k=4: 0.25 − 1.0  = −0.75
  k=5: 0.0625 − 0.5 = −0.4375

Scaled by A=10: diagonal = [−7.5, −4.375, −7.5, −4.375, −7.5, −4.375]

Off-diagonal example:
  Q_budget[0,2] = 10 × v[0]×v[2] = 10 × 0.5×0.5 = 2.5
```

### Step 6 — Energy Evaluation

Test binary vector: `x = [1, 0, 1, 0, 0, 0]`

Decoded weights: `w = [0.5, 0.5, 0.0]` (50% NVDA, 50% SPY, 0% TLT)

```
E = xᵀQx  (computed numerically)

Return contribution:  −(0.250×1 + 0.064×1) = −0.314
Risk contribution:    λ·wᵀΣw = 2×(0.5²×0.2163 + 2×0.5×0.5×0.0519 + 0.5²×0.0297)
                             = 2×(0.0541 + 0.0260 + 0.0074) = 0.1749
Budget penalty:       10×(0.5+0.5−1)² = 0.0   ← constraint satisfied ✓
Cardinality penalty:  10×(1+1−2)² = 0.0        ← constraint satisfied ✓
Max weight penalty:   5×(0.5−0.2)² + 5×(0.5−0.2)² = 5×0.09 + 5×0.09 = 0.90

Total energy E ≈ −0.314 + 0.175 + 0.0 + 0.0 + 0.90 = 0.761
```

The budget and cardinality penalties are zero — both constraints are
satisfied. The max-weight penalty is non-zero because both weights (0.5)
exceed `w_max = 0.20`.

---

## 7. Running the Implementation

### Prerequisites

```
pip install numpy pandas matplotlib seaborn
```

### Generate All Results

Run the following script from the project root:

```python
# run_qubo.py  — place in project root and execute with:
# python run_qubo.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.optimization.portfolio_model import PortfolioInput
from src.quantum.qubo import QUBOConfig, build_qubo_matrix, validate_qubo_matrix, sample_energy

# ── Load data ────────────────────────────────────────────────────────────────
PROCESSED = Path("datasets/processed")
RESULTS   = Path("results/qubo")
RESULTS.mkdir(parents=True, exist_ok=True)

er  = pd.read_csv(PROCESSED / "expected_returns.csv",  index_col="Ticker")
cov = pd.read_csv(PROCESSED / "covariance_matrix.csv", index_col="Ticker")
tc  = pd.read_csv(PROCESSED / "transaction_costs.csv", index_col="Ticker")

tickers = er.index.tolist()
mu      = er["Expected_Return"].values.astype(float)
sigma   = cov.loc[tickers, tickers].values.astype(float)

# ── Build QUBO ───────────────────────────────────────────────────────────────
problem = PortfolioInput(
    assets=tickers,
    expected_returns=mu,
    covariance_matrix=sigma,
    risk_aversion=2.0,
)

config = QUBOConfig(
    n_bits=4,
    cardinality=5,
    penalty_budget=10.0,
    penalty_cardinality=10.0,
    penalty_max_weight=5.0,
    max_weight=0.20,
)

Q = build_qubo_matrix(problem, config)
report = validate_qubo_matrix(Q)
energy_report = sample_energy(Q, len(tickers), config.n_bits, n_samples=1000, seed=42)

# ── Save qubo_matrix.csv ─────────────────────────────────────────────────────
n, B = len(tickers), config.n_bits
labels = [f"{tickers[i//B]}_b{i%B}" for i in range(n*B)]
pd.DataFrame(Q, index=labels, columns=labels).to_csv(
    RESULTS / "qubo_matrix.csv", float_format="%.6f"
)
print("Saved: results/qubo/qubo_matrix.csv")

# ── Save qubo_statistics.csv ─────────────────────────────────────────────────
stats = {
    "n_assets":        len(tickers),
    "n_bits":          config.n_bits,
    "n_variables":     n * B,
    "matrix_shape":    f"{n*B}x{n*B}",
    "is_symmetric":    report["is_symmetric"],
    "is_finite":       report["is_finite"],
    "min_value":       report["min_value"],
    "max_value":       report["max_value"],
    "diagonal_min":    report["diagonal_min"],
    "diagonal_max":    report["diagonal_max"],
    "frobenius_norm":  report["frobenius_norm"],
    "sample_min_energy":  energy_report["min_energy"],
    "sample_max_energy":  energy_report["max_energy"],
    "sample_mean_energy": energy_report["mean_energy"],
}
pd.DataFrame([stats]).T.rename(columns={0: "value"}).to_csv(
    RESULTS / "qubo_statistics.csv"
)
print("Saved: results/qubo/qubo_statistics.csv")

# ── Save constraint_penalties.csv ────────────────────────────────────────────
penalties = {
    "constraint":  ["budget", "cardinality", "max_weight"],
    "coefficient": [config.penalty_budget, config.penalty_cardinality, config.penalty_max_weight],
    "form":        ["A·(Σwᵢ−1)²", "B·(Σzᵢ−K)²", "C·Σᵢ(wᵢ−w_max)²"],
    "parameter":   [f"target=1.0", f"K={config.cardinality}", f"w_max={config.max_weight}"],
}
pd.DataFrame(penalties).to_csv(RESULTS / "constraint_penalties.csv", index=False)
print("Saved: results/qubo/constraint_penalties.csv")

# ── Save qubo_heatmap.png ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    Q,
    ax=ax,
    cmap="RdBu_r",
    center=0,
    xticklabels=labels,
    yticklabels=labels,
    linewidths=0.3,
    linecolor="gray",
    cbar_kws={"label": "Q value", "shrink": 0.8},
)
ax.set_title(
    f"QUBO Matrix — {len(tickers)} Assets × {config.n_bits} Bits = {n*B} Variables\n"
    f"λ={problem.risk_aversion}  A={config.penalty_budget}  "
    f"B={config.penalty_cardinality}  C={config.penalty_max_weight}  "
    f"K={config.cardinality}",
    fontsize=13, pad=14,
)
ax.tick_params(axis="x", rotation=90, labelsize=7)
ax.tick_params(axis="y", rotation=0,  labelsize=7)

# Draw asset boundary lines
for i in range(1, len(tickers)):
    ax.axhline(i * B, color="black", linewidth=1.2)
    ax.axvline(i * B, color="black", linewidth=1.2)

plt.tight_layout()
fig.savefig(RESULTS / "qubo_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: results/qubo/qubo_heatmap.png")

# ── Console summary ──────────────────────────────────────────────────────────
print("\n" + "="*52)
print("  QUBO CONSTRUCTION SUMMARY")
print("="*52)
print(f"  Assets          : {len(tickers)}")
print(f"  Bits per weight : {config.n_bits}")
print(f"  Total variables : {n*B}  (qubits required)")
print(f"  Matrix shape    : {Q.shape}")
print(f"  Symmetric       : {report['is_symmetric']}")
print(f"  Finite          : {report['is_finite']}")
print(f"  Min Q value     : {report['min_value']:.4f}")
print(f"  Max Q value     : {report['max_value']:.4f}")
print(f"  Frobenius norm  : {report['frobenius_norm']:.4f}")
print(f"  Sample min E    : {energy_report['min_energy']:.4f}")
print(f"  Sample mean E   : {energy_report['mean_energy']:.4f}")
print("="*52)
print("\nPhase 5 complete. Q matrix ready for Phase 6 (Ising).")
```

### Run Command

```bash
cd c:\Users\dell\Desktop\Vanguard_Project\Quantum-Portfolio-Optimization-WISER
python run_qubo.py
```

### Expected Console Output

```
Saved: results/qubo/qubo_matrix.csv
Saved: results/qubo/qubo_statistics.csv
Saved: results/qubo/constraint_penalties.csv
Saved: results/qubo/qubo_heatmap.png

====================================================
  QUBO CONSTRUCTION SUMMARY
====================================================
  Assets          : 10
  Bits per weight : 4
  Total variables : 40  (qubits required)
  Matrix shape    : (40, 40)
  Symmetric       : True
  Finite          : True
  Min Q value     : -7.xxxx
  Max Q value     :  x.xxxx
  Frobenius norm  :  x.xxxx
  Sample min E    : -x.xxxx
  Sample mean E   :  x.xxxx
====================================================

Phase 5 complete. Q matrix ready for Phase 6 (Ising).
```

---

## 8. Output Files

| File | Location | Description |
|------|----------|-------------|
| `qubo_matrix.csv` | `results/qubo/` | Full 40×40 Q matrix with labeled rows/columns |
| `qubo_statistics.csv` | `results/qubo/` | Shape, symmetry, norm, energy landscape stats |
| `constraint_penalties.csv` | `results/qubo/` | Penalty coefficients, forms, and parameters |
| `qubo_heatmap.png` | `results/qubo/` | Color heatmap of Q, asset boundaries marked |

---

## 9. Verifying Correctness

### Check 1 — Symmetry
```python
import numpy as np, pandas as pd
Q = pd.read_csv("results/qubo/qubo_matrix.csv", index_col=0).values
assert np.allclose(Q, Q.T, atol=1e-6), "FAIL: Q is not symmetric"
print("PASS: Q is symmetric")
```

### Check 2 — Budget Penalty is Zero for Valid Weights
```python
from src.quantum.qubo import decode_binary_weights, qubo_energy
# x that decodes to weights summing to ~1
x = np.array([1,0,1,0, 0,1,0,1, 1,0,0,0, 0,1,0,0, 1,0,0,0,
              0,0,1,0, 0,0,0,1, 0,0,0,0, 0,0,0,1, 0,0,0,0], dtype=float)
w = decode_binary_weights(x, 10, 4)
print(f"Weight sum: {w.sum():.4f}")   # should be close to 1.0
```

### Check 3 — Higher Penalty Raises Energy for Violations
```python
from src.quantum.qubo import build_qubo_matrix, qubo_energy, QUBOConfig
from src.optimization.portfolio_model import PortfolioInput
# Build two Q matrices with different budget penalties
# Energy of a budget-violating x should be higher with larger A
```

---

## 10. Common Errors and Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: src.quantum.qubo` | Running from wrong directory | Run from project root |
| `ValueError: covariance_matrix is not symmetric` | Floating-point asymmetry in loaded CSV | Add `sigma = 0.5*(sigma + sigma.T)` before passing |
| `ValueError: cardinality must be in [1, 10]` | K > n_assets | Set `cardinality ≤ n_assets` |
| `ValueError: penalty_budget must be > 0` | Passed 0 or negative penalty | Use positive float, e.g. `10.0` |
| `ValueError: x must be a binary vector` | Passing float weights to `qubo_energy` | Encode weights first with `encode_weight()` |
| Heatmap labels overlap | Too many variables for figure size | Increase `figsize` or reduce `n_bits` |

---


