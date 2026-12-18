# Research Gaps

This document identifies open problems in quantum portfolio optimization that this project aims to address.

## Identified Gaps

### Gap 1 — Penalty Coefficient Sensitivity
Most QUBO formulations use hand-tuned penalty coefficients `A` and `B`. There is no systematic method for selecting these values to guarantee constraint satisfaction without degrading solution quality.

**Our approach:** Objective-bound penalty sizing (`penalty_mult * (max|mu|/K + lam * max_i sum_j |Sigma_ij| / K^2)`) in `selection_qubo.py` and `improved_qaoa.py`, ensuring constraint violations cost more than any single-asset improvement without hard-coded floors. Additionally, the `xy` mixer variant eliminates the cardinality penalty inside the ideal subspace.

---

### Gap 2 — Warm-Starting QAOA
Standard QAOA initializes parameters randomly, leading to slow convergence. Classical solutions can provide better initial points.

**Our approach:** Use classical mean-variance solution to warm-start QAOA variational parameters.

---

### Gap 3 — Explainability
Quantum optimization outputs are binary bitstrings with no human-readable justification. Investors cannot act on unexplained recommendations.

**Our approach:** The Explainability Engine translates quantum solutions into natural language portfolio rationale.

---

### Gap 4 — Realistic Constraint Encoding
Most academic QUBO formulations only handle budget equality. Real portfolios require sector caps, turnover limits, and ESG constraints.

**Our approach:** Modular constraint encoder in `src/quantum/qubo.py` supporting pluggable constraint types.

---

### Gap 5 — Benchmarking Methodology
Existing comparisons between quantum and classical solvers lack standardized metrics and reproducible experimental setups.

**Our approach:** Reproducible benchmarking framework in `src/optimization/benchmark.py` with fixed random seeds and standardized metrics.

---

