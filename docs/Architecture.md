# System Architecture

## High-Level Pipeline

```
Raw Data
   │
   ▼
[Data Layer]  ──  src/data/loader.py + preprocessor.py
   │
   ▼
[Classical Optimization]  ──  src/optimization/
   │  Mean-Variance, Sharpe, Constraints
   │
   ▼
[QUBO Formulation]  ──  src/quantum/qubo.py
   │  Encode objective + constraints as Q matrix
   │
   ▼
[Ising Conversion]  ──  src/quantum/ising.py
   │  Map QUBO → Ising Hamiltonian (J, h)
   │
   ▼
[QAOA Solver]  ──  src/quantum/qaoa.py
   │  Variational quantum circuit (Qiskit / PennyLane)
   │
   ▼
[Evaluation]  ──  src/optimization/evaluation.py
   │  Sharpe ratio, returns, constraint satisfaction
   │
   ▼
[Explainability]  ──  src/explainability/
   │  Natural language rationale generation
   │
   ▼
[Visualization]  ──  src/visualization/
   │  Efficient frontier, circuit diagrams, comparison plots
   │
   ▼
[Portfolio Co-Pilot]  ──  copilot/
      Web application serving results to end users
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/config/` | Global settings, constants, environment variables |
| `src/data/` | Data ingestion, cleaning, feature engineering |
| `src/optimization/` | Classical solvers, constraints, benchmarking |
| `src/quantum/` | QUBO, Ising, QAOA — all quantum-specific logic |
| `src/explainability/` | Solution interpretation and recommendation text |
| `src/visualization/` | All plotting and chart generation |
| `src/utils/` | Logging, file I/O, shared helpers |
| `copilot/backend/` | FastAPI REST API |
| `copilot/frontend/` | React web interface |

## Design Principles

- **Separation of concerns** — classical and quantum logic are in separate packages
- **Pluggable solvers** — new solvers implement a common `BaseSolver` interface
- **Reproducibility** — all experiments use seeded random states and logged configs
- **Modularity** — each constraint type is an independent class


