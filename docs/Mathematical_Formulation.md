# Mathematical Formulation
## WISER × Vanguard Quantum Portfolio Optimization Challenge
### Phase 4 — Classical Mathematical Foundation

---

## 1. Problem Definition

### Finance Perspective

A portfolio manager must allocate a fixed amount of capital across a set of assets. The goal is to earn the highest possible return while keeping risk at an acceptable level. Every dollar invested must go somewhere — no cash is left idle — and no asset can receive a negative allocation (no short selling).

This is not a single-objective problem. Return and risk pull in opposite directions. A portfolio concentrated in high-return assets earns more on average but suffers larger losses during downturns. A portfolio spread across low-volatility assets is stable but grows slowly. The optimizer must find the best trade-off.

### Optimization Perspective

Formally, portfolio construction is a **constrained continuous quadratic optimization problem**. The decision variables are real-valued portfolio weights. The objective function is quadratic (because variance involves products of weights). The constraints are linear equalities and inequalities.

Because the objective is quadratic and the feasible region is a convex polytope, the problem has a unique global optimum that classical solvers (such as CVXPY) can find efficiently in polynomial time.

### The Vanguard Problem

In this project, we optimize over **n = 10 assets**:

| # | Ticker | Name | Class |
|---|--------|------|-------|
| 1 | AAPL | Apple Inc. | Equity |
| 2 | MSFT | Microsoft Corp. | Equity |
| 3 | NVDA | NVIDIA Corp. | Equity |
| 4 | GOOGL | Alphabet Inc. | Equity |
| 5 | JPM | JPMorgan Chase | Equity |
| 6 | SPY | S&P 500 ETF | ETF |
| 7 | GLD | Gold ETF | ETF |
| 8 | TLT | 20+ Year Treasury ETF | Bond ETF |
| 9 | VNQ | Vanguard Real Estate ETF | REIT ETF |
| 10 | USO | US Oil Fund | ETF |

The data covers **2014-01-02 to 2026-07-27** — 3,158 trading days of log returns, preprocessed in Phase 2B.

---

## 2. Mathematical Notation

The following symbols are used consistently throughout this document and all subsequent phases.

| Symbol | Type | Meaning |
|--------|------|---------|
| n | Scalar, integer | Number of assets in the investment universe. Here n = 10. |
| i | Index | Asset index, i = 1, 2, ..., n |
| **w** | Vector ∈ ℝⁿ | Portfolio weight vector. Each entry wᵢ is the fraction of capital allocated to asset i. |
| wᵢ | Scalar ∈ [0, 1] | Weight of asset i. |
| **μ** | Vector ∈ ℝⁿ | Expected return vector. μᵢ is the annualized expected return of asset i. |
| **Σ** | Matrix ∈ ℝⁿˣⁿ | Covariance matrix of asset returns. Σᵢⱼ is the covariance between asset i and asset j. |
| σᵢ | Scalar | Annualized volatility (standard deviation) of asset i. σᵢ = √Σᵢᵢ |
| σᵢ² | Scalar | Annualized variance of asset i. σᵢ² = Σᵢᵢ |
| Rₚ | Scalar | Expected portfolio return. A weighted average of individual asset returns. |
| σₚ² | Scalar | Portfolio variance. Measures total portfolio risk. |
| σₚ | Scalar | Portfolio volatility. σₚ = √σₚ². Expressed in the same units as returns. |
| λ | Scalar ≥ 0 | Risk-aversion parameter. Controls the trade-off between return and risk. |
| **c** | Vector ∈ ℝⁿ | Transaction cost vector. cᵢ is the round-trip cost of trading asset i. |
| **w₀** | Vector ∈ ℝⁿ | Reference (current) portfolio weights before rebalancing. |
| T | Scalar | Portfolio turnover. Total absolute change in weights during rebalancing. |
| wₘₐₓ | Scalar | Maximum allowed weight for any single asset. Here wₘₐₓ = 0.20. |
| r_f | Scalar | Risk-free rate. Used in Sharpe ratio calculation. Here r_f = 0.04. |
| r* | Scalar | Target minimum portfolio return (optional constraint). |

---

## 3. Decision Variables

### Definition

The decision variable is the **portfolio weight vector**:

```
w = [w₁, w₂, ..., wₙ]ᵀ  ∈  ℝⁿ
```

Each component wᵢ represents the **fraction of total capital** allocated to asset i.

For example, if w₃ = 0.20, then 20% of the total portfolio value is invested in asset 3 (NVDA).

### Domain

Each weight must satisfy:

```
0 ≤ wᵢ ≤ 1    for all i = 1, 2, ..., n
```

**Why the lower bound wᵢ ≥ 0?**
This is the long-only constraint. A negative weight would mean short-selling — borrowing an asset and selling it, hoping to buy it back cheaper later. Vanguard's retail and institutional mandates prohibit short positions. Therefore no weight can be negative.

**Why the upper bound wᵢ ≤ 1?**
A weight greater than 1 would require leverage — investing more than 100% of capital by borrowing. This is also prohibited under the standard investment mandate.

**Why must weights sum to 1?**
The budget constraint requires that all capital is deployed:

```
Σᵢ wᵢ = w₁ + w₂ + ... + wₙ = 1
```

This means the portfolio is **fully invested**. No cash is held idle. Every unit of capital is allocated to some asset.

### Continuous Allocation

In this classical formulation, wᵢ can take any real value in [0, 1]. For example, w₁ = 0.1732 is perfectly valid. This continuous nature makes the problem tractable for classical solvers but incompatible with quantum computers, which require binary (0 or 1) variables. This limitation is addressed in Section 9.

---

## 4. Expected Portfolio Return

### Intuition

If you invest 60% in an asset returning 10% and 40% in an asset returning 5%, your portfolio return is:

```
0.60 × 10% + 0.40 × 5% = 8%
```

This is simply a weighted average. The same idea extends to n assets.

### Derivation

Let μᵢ be the expected annualized return of asset i. The expected portfolio return is:

```
Rₚ = w₁μ₁ + w₂μ₂ + ... + wₙμₙ
```

Written compactly using the dot product:

```
Rₚ = μᵀw
```

where μᵀ is the transpose of the expected return vector and w is the weight vector.

**Variables:**
- μ ∈ ℝⁿ — expected return vector (known from historical data)
- w ∈ ℝⁿ — portfolio weight vector (the decision variable)
- Rₚ ∈ ℝ — scalar portfolio return (the output)

**Practical meaning:** Rₚ tells us how much the portfolio is expected to grow in one year, expressed as a fraction of invested capital.

### Worked Example

Using three assets from our dataset (annualized log returns from Phase 2B):

| Asset | μᵢ | wᵢ |
|-------|-----|-----|
| NVDA | 0.5000 | 0.20 |
| SPY | 0.1282 | 0.50 |
| TLT | 0.0118 | 0.30 |

```
Rₚ = (0.20 × 0.5000) + (0.50 × 0.1282) + (0.30 × 0.0118)
   = 0.1000 + 0.0641 + 0.0035
   = 0.1676
```

This portfolio is expected to return **16.76% per year**.

---

## 5. Portfolio Variance (Risk)

### Intuition

Risk is not just about individual asset volatility. Two assets that both go up and down at the same time provide no diversification benefit. Two assets that move in opposite directions cancel each other's risk. The covariance matrix captures these relationships.

### Covariance

The covariance between asset i and asset j is:

```
Σᵢⱼ = E[(rᵢ - μᵢ)(rⱼ - μⱼ)]
```

- If Σᵢⱼ > 0: assets i and j tend to move in the same direction.
- If Σᵢⱼ < 0: assets i and j tend to move in opposite directions (diversification benefit).
- If Σᵢⱼ = 0: assets i and j are uncorrelated.

The diagonal entries Σᵢᵢ = σᵢ² are the individual asset variances.

### Derivation

The portfolio variance is:

```
σₚ² = Σᵢ Σⱼ wᵢ wⱼ Σᵢⱼ
```

This double sum accounts for every pair of assets. Written in matrix form:

```
σₚ² = wᵀΣw
```

**Variables:**
- w ∈ ℝⁿ — portfolio weight vector
- Σ ∈ ℝⁿˣⁿ — covariance matrix (symmetric, positive semidefinite)
- σₚ² ∈ ℝ≥0 — portfolio variance (always non-negative)

**Portfolio volatility** is the square root of variance:

```
σₚ = √(wᵀΣw)
```

Volatility is expressed in the same units as returns (annualized fraction), making it easier to interpret.

**Why variance represents risk:** A high variance means portfolio returns fluctuate widely around the expected value. An investor who needs stable returns (e.g., a retiree) cannot tolerate high variance even if the expected return is attractive.

### Worked Example

Using the same three assets. Extract the relevant 3×3 sub-matrix from the Phase 2B covariance matrix:

```
Σ (3×3 sub-matrix for NVDA, SPY, TLT):

         NVDA      SPY      TLT
NVDA  [ 0.2163   0.0519  -0.0055 ]
SPY   [ 0.0519   0.0297  -0.0046 ]
TLT   [-0.0055  -0.0046   0.0211 ]
```

Weights: w = [0.20, 0.50, 0.30]ᵀ

**Step 1** — Compute Σw:

```
(Σw)₁ = 0.2163×0.20 + 0.0519×0.50 + (-0.0055)×0.30 = 0.0433 + 0.0260 - 0.0017 = 0.0676
(Σw)₂ = 0.0519×0.20 + 0.0297×0.50 + (-0.0046)×0.30 = 0.0104 + 0.0149 - 0.0014 = 0.0239
(Σw)₃ = (-0.0055)×0.20 + (-0.0046)×0.50 + 0.0211×0.30 = -0.0011 - 0.0023 + 0.0063 = 0.0029
```

**Step 2** — Compute wᵀ(Σw):

```
σₚ² = 0.20×0.0676 + 0.50×0.0239 + 0.30×0.0029
    = 0.01352 + 0.01195 + 0.00087
    = 0.02634
```

**Step 3** — Portfolio volatility:

```
σₚ = √0.02634 ≈ 0.1623  →  16.23% annualized volatility
```

The negative covariance between TLT and equities reduces overall portfolio risk — this is the diversification effect.

---

## 6. Markowitz Objective Function

### Intuition

Harry Markowitz (1952) proposed that a rational investor cares about two things only: **expected return** (more is better) and **variance** (less is better). The objective function combines both into a single scalar score using a parameter λ that reflects how much the investor dislikes risk.

### Derivation

**Maximize expected return minus a risk penalty:**

```
maximize   Rₚ - λ · σₚ²

         = μᵀw - λ · wᵀΣw
```

**Variables:**
- μᵀw — expected portfolio return (to be maximized)
- wᵀΣw — portfolio variance (to be minimized, hence subtracted)
- λ ≥ 0 — risk-aversion parameter (investor-specified)

**Role of λ:**

| λ value | Investor behavior |
|---------|-------------------|
| λ = 0 | Ignores risk entirely. Puts all capital in the highest-return asset. |
| λ = 1 | Moderate balance between return and risk. |
| λ = 2 | Risk-averse. Accepts lower return for meaningfully lower variance. (Used in this project.) |
| λ → ∞ | Minimum variance portfolio. Return is irrelevant. |

**Why subtract λ · wᵀΣw?**
Variance is a cost. The investor pays for risk with reduced utility. The parameter λ converts variance (in units of return²) into the same units as return, making the subtraction dimensionally consistent.

### Worked Example

Using the three-asset example:

```
Rₚ = 0.1676   (from Section 4)
σₚ² = 0.02634  (from Section 5)
λ = 2.0        (project default)

Objective = 0.1676 - 2.0 × 0.02634
          = 0.1676 - 0.05268
          = 0.1149
```

A different weight vector that gives Rₚ = 0.14 but σₚ² = 0.01 would score:

```
Objective = 0.14 - 2.0 × 0.01 = 0.12
```

The second portfolio scores higher (0.12 > 0.1149) despite lower return, because its risk reduction more than compensates under λ = 2.

---

## 7. Investment Constraints

### C1 — Budget Constraint

```
Σᵢ wᵢ = 1
```

**Why:** All capital must be invested. The portfolio must be fully deployed. This is a hard equality constraint.

---

### C2 — Long-Only Constraint

```
wᵢ ≥ 0    for all i = 1, ..., n
```

**Why:** Short selling is prohibited under Vanguard's standard investment mandate. Negative weights would imply borrowing shares and selling them — a strategy not permitted for the fund types in this challenge.

---

### C3 — Maximum Allocation Constraint

```
wᵢ ≤ wₘₐₓ = 0.20    for all i = 1, ..., n
```

**Why:** Concentration risk. If a single asset receives too large an allocation, the portfolio becomes overly dependent on that asset's performance. Regulatory guidelines and internal risk policies typically cap single-asset exposure at 20% for diversified funds.

**Example:** Without this constraint, the optimizer might allocate 80% to NVDA (highest return at 50%) and ignore diversification entirely.

---

### C4 — Transaction Cost Constraint

When rebalancing from a current portfolio w₀ to a new portfolio w, each trade incurs a cost. The total transaction cost is:

```
TC(w) = cᵀ |w - w₀| = Σᵢ cᵢ |wᵢ - w₀ᵢ|
```

**Variables:**
- c ∈ ℝⁿ — cost vector (equities: 10 bps = 0.0010, ETFs: 5 bps = 0.0005)
- w₀ ∈ ℝⁿ — current portfolio weights
- |wᵢ - w₀ᵢ| — absolute change in weight for asset i

This term is added to the objective as a penalty:

```
maximize   μᵀw - λ · wᵀΣw - cᵀ|w - w₀|
```

**Why:** Transaction costs erode realized returns. A theoretically optimal rebalance that requires trading 80% of the portfolio may not be worth executing if costs consume the gain.

---

### C5 — Turnover Constraint

```
T(w) = Σᵢ |wᵢ - w₀ᵢ| ≤ T_max
```

**Why:** Even if transaction costs are small per unit, excessive trading is operationally expensive and may signal instability. Turnover limits enforce portfolio stability and reduce market impact.

**Example:** T_max = 0.50 means no more than 50% of the portfolio can be repositioned in a single rebalancing event.

---

### C6 — Liquidity Constraint

```
wᵢ ≤ Lᵢ    for all i = 1, ..., n
```

where Lᵢ is the maximum weight that can be traded in asset i without significant market impact.

**Why:** Illiquid assets cannot absorb large trades without moving the market price against the investor. For large funds, even a 5% allocation to a small-cap stock may represent several days of average trading volume.

---

### C7 — Target Return Constraint (Optional)

```
μᵀw ≥ r*
```

**Why:** Some mandates require a minimum expected return. For example, a pension fund may need at least 7% annual return to meet future obligations. This constraint forces the optimizer to accept some risk in exchange for meeting the return floor.

---

## 8. Complete Optimization Problem

Combining all components, the full Markowitz portfolio optimization problem is:

```
maximize    μᵀw  −  λ · wᵀΣw  −  cᵀ|w − w₀|

subject to:

  C1:  Σᵢ wᵢ = 1                     (budget — fully invested)
  C2:  wᵢ ≥ 0          ∀ i           (long-only — no short selling)
  C3:  wᵢ ≤ 0.20        ∀ i           (maximum allocation — concentration limit)
  C4:  Σᵢ |wᵢ − w₀ᵢ| ≤ T_max         (turnover limit)
  C5:  μᵀw ≥ r*                       (optional target return)

where:

  w  ∈ ℝⁿ        — portfolio weight vector (decision variable)
  μ  ∈ ℝⁿ        — expected return vector
  Σ  ∈ ℝⁿˣⁿ      — covariance matrix
  c  ∈ ℝⁿ        — transaction cost vector
  w₀ ∈ ℝⁿ        — current portfolio weights
  λ  ∈ ℝ≥0       — risk-aversion parameter
  n  = 10         — number of assets
```

### Problem Properties

- **Objective:** Quadratic and concave in w (because −λ · wᵀΣw is concave when Σ is positive semidefinite). Maximizing a concave function over a convex feasible set guarantees a unique global optimum.
- **Constraints C1–C3:** Linear equalities and inequalities — define a convex polytope.
- **Constraint C4:** Convex (sum of absolute values is convex).
- **Solver used:** CVXPY with CLARABEL backend (Phase 3).
- **Complexity:** Polynomial time — O(n³) for interior-point methods.

### Efficient Frontier

By sweeping λ from 0 to ∞ and solving the problem at each value, we trace the **efficient frontier** — the set of portfolios that offer the maximum return for each level of risk. Every portfolio on the efficient frontier is Pareto-optimal: you cannot improve return without increasing risk, and you cannot reduce risk without sacrificing return.

```
High Return │  *
            │    *
            │      *   ← Efficient Frontier
            │        *
            │          *
Low Return  │            *
            └──────────────────
            Low Risk      High Risk
```

---

## 9. Why Binary Encoding is Needed

### The Core Problem

The optimization model in Section 8 works perfectly on a classical computer. CVXPY solves it in milliseconds for n = 10 assets. However, **this formulation cannot run on a quantum computer** in its current form.

Here is why.

### Continuous Variables

The weights wᵢ are real-valued continuous variables. They can take any value in [0, 1] — for example, w₁ = 0.1732849... Quantum computers do not operate on continuous real numbers. They operate on **qubits**, which are quantum bits that exist in superpositions of 0 and 1.

To run on a quantum computer, every decision variable must be expressed as a **binary variable** xᵢ ∈ {0, 1}.

### Infinite Solution Space

The continuous problem has infinitely many candidate solutions — every point in the n-dimensional unit simplex is a valid candidate. Quantum algorithms such as QAOA are designed to search over a **finite discrete set** of binary strings. They cannot directly search over a continuous space.

### The Cardinality-Constrained Variant

The version of the problem that is naturally suited to quantum optimization is the **cardinality-constrained** variant: select exactly K assets from n candidates, with equal or discretized weights. This introduces binary selection variables:

```
zᵢ ∈ {0, 1}    where zᵢ = 1 means asset i is selected
```

This binary structure is what makes the problem NP-hard classically (combinatorial explosion) and potentially advantageous for quantum solvers.

### Why Continuous Weights Must Be Discretized

To encode a continuous weight wᵢ ∈ [0, 1] in binary, we use a fixed-point binary expansion with B bits:

```
wᵢ ≈ Σₖ₌₀^(B-1)  2⁻⁽ᵏ⁺¹⁾ · xᵢₖ
```

where xᵢₖ ∈ {0, 1} are binary variables. This converts each continuous weight into B binary variables, increasing the total problem size from n to n × B binary variables.

**Example:** With n = 10 assets and B = 4 bits per weight, the quantum problem has 40 binary variables (qubits).

### Summary of the Gap

| Property | Classical Formulation | Quantum Requirement |
|----------|----------------------|---------------------|
| Variable type | Continuous: wᵢ ∈ [0, 1] | Binary: xᵢ ∈ {0, 1} |
| Solution space | Infinite (continuous) | Finite (2ⁿ binary strings) |
| Constraints | Linear equalities/inequalities | Penalty terms in objective |
| Objective | Quadratic (concave) | Quadratic unconstrained (QUBO) |
| Solver | CVXPY / interior-point | QAOA / quantum annealer |

---

## 10. Bridge to QUBO

### What is QUBO?

**Quadratic Unconstrained Binary Optimization (QUBO)** is the standard form required by quantum optimization algorithms. It has the form:

```
minimize    xᵀ Q x

where  x ∈ {0, 1}ⁿ  and  Q ∈ ℝⁿˣⁿ
```

There are no explicit constraints. All constraints from the original problem are absorbed into the objective function as **penalty terms**.

### How the Classical Problem Maps to QUBO

The transformation from the classical formulation to QUBO requires three steps:

**Step 1 — Discretize weights.**
Replace continuous weights wᵢ with binary-encoded approximations using B bits per asset.

**Step 2 — Encode constraints as penalties.**
Each constraint is converted into a penalty term that is zero when the constraint is satisfied and positive when it is violated. For example, the budget constraint Σwᵢ = 1 becomes:

```
Penalty_budget = A · (Σᵢ xᵢ − 1)²
```

where A is a large positive penalty coefficient. When the constraint is satisfied, this term equals zero and does not affect the objective. When violated, it adds a large positive value, discouraging the optimizer from choosing that solution.

**Step 3 — Combine into a single Q matrix.**
The objective terms and all penalty terms are combined into a single symmetric matrix Q:

```
Q = Q_objective + A · Q_budget + B · Q_cardinality + ...
```

The full QUBO derivation — including the explicit construction of Q from μ, Σ, and the constraint penalties — is the subject of **Phase 5**.

### Pipeline from Classical to Quantum

```
Classical Problem (Section 8)
         │
         │  Step 1: Discretize continuous weights into binary variables
         ▼
Cardinality-Constrained Binary Problem
         │
         │  Step 2: Absorb constraints into objective as penalty terms
         ▼
QUBO:  minimize  xᵀQx,   x ∈ {0,1}ⁿ        ← Phase 5
         │
         │  Step 3: Variable substitution  xᵢ = (1 − sᵢ)/2
         ▼
Ising Hamiltonian:  H = Σ Jᵢⱼ sᵢsⱼ + Σ hᵢsᵢ  ← Phase 6
         │
         │  Step 4: Encode H into quantum circuit
         ▼
QAOA Circuit with variational parameters (γ, β)  ← Phase 7
         │
         ▼
Optimal binary string  →  Decode to portfolio weights
```

### Why This Matters for Phase 5

The mathematical formulation in this document provides the exact terms that Phase 5 must encode into the Q matrix:

| Term in Classical Objective | QUBO Encoding |
|-----------------------------|---------------|
| −μᵀw (return, to maximize) | Negative diagonal entries of Q |
| λ · wᵀΣw (risk, to minimize) | Off-diagonal entries of Q from Σ |
| Budget constraint Σwᵢ = 1 | Quadratic penalty A·(Σxᵢ − 1)² |
| Cardinality constraint Σzᵢ = K | Quadratic penalty B·(Σzᵢ − K)² |
| Max weight wᵢ ≤ 0.20 | Slack variable penalty |

Phase 5 will derive the explicit Q matrix entries from these mappings using the asset data from Phase 2B.

---

## References

- Markowitz, H. (1952). *Portfolio Selection*. The Journal of Finance, 7(1), 77–91.
- Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Farhi, E., Goldstone, J., & Gutmann, S. (2014). *A Quantum Approximate Optimization Algorithm*. arXiv:1411.4028.
- Egger, D. J., et al. (2020). *Quantum Computing for Finance: State-of-the-Art and Future Prospects*. IEEE Transactions on Quantum Engineering.
- Mugel, S., et al. (2022). *Dynamic Portfolio Optimization with Real Datasets Using Quantum Processors*. Physical Review Research, 4(1).
- Lucas, A. (2014). *Ising formulations of many NP problems*. Frontiers in Physics, 2, 5.

---

