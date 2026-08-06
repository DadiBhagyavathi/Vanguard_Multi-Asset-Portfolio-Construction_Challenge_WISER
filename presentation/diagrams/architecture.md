# Architecture Diagrams

System architecture diagrams for the Portfolio Co-Pilot presentation.

## Pipeline Architecture

```
Raw Data (Yahoo Finance / Synthetic GBM)
        │
        ▼
  Data Preprocessor
  (returns, covariance, expected returns)
        │
        ├──────────────────────────────────────────┐
        ▼                                          ▼
Classical MVO (CVXPY)              QUBO Encoding (src/quantum/qubo.py)
        │                                          │
        │                                          ▼
        │                              Ising Hamiltonian (src/quantum/ising.py)
        │                                          │
        │                          ┌───────────────┴──────────────────┐
        │                          ▼                                   ▼
        │                   Standard QAOA                    Improved QAOA
        │                 (p=1, random init)          (warm-start + adaptive penalties
        │                                              + multi-start + repair)
        │                          │                                   │
        └──────────────────────────┴───────────────────────────────────┘
                                   │
                                   ▼
                          Portfolio Solution
                    (weights, return, volatility, Sharpe)
                                   │
                                   ▼
                     FastAPI Backend (copilot/backend/app.py)
                                   │
                                   ▼
                     React Frontend (copilot/frontend/)
                     Dashboard | Builder | Compare | Charts | Explain
```

## QAOA Circuit (p=1, N=20 qubits)

```
|0⟩ ─H─ RZZ(γ) ─ RX(2β) ─ Measure
|0⟩ ─H─ RZZ(γ) ─ RX(2β) ─ Measure
 ⋮       ⋮           ⋮        ⋮
|0⟩ ─H─ RZZ(γ) ─ RX(2β) ─ Measure
```

## Improvement Stack (Phase 8)

```
Baseline QAOA (Phase 7)
    + Warm-start (Egger 2021)
    + Adaptive penalties (3× spectral norm)
    + Multi-start COBYLA (3 starts)
    + Portfolio repair (clip + normalize)
    + Explainable summary
= Improved QAOA (Phase 8)
```
