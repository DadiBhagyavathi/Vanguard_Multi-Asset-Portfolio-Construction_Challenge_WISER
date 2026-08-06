"""
Domain constants for the Quantum Portfolio Optimization system.
These values are fixed by convention or mathematical definition — not configurable.
"""

# ── Trading Calendar ──────────────────────────────────────────────────────────
TRADING_DAYS_PER_YEAR: int = 252

# ── Optimization Modes ────────────────────────────────────────────────────────
MODE_CLASSICAL: str = "classical"
MODE_QAOA: str = "qaoa"
MODE_HYBRID: str = "hybrid"
VALID_MODES: tuple[str, ...] = (MODE_CLASSICAL, MODE_QAOA, MODE_HYBRID)

# ── QUBO Encoding ─────────────────────────────────────────────────────────────
QUBO_BINARY_ZERO: int = 0
QUBO_BINARY_ONE: int = 1

# ── Ising Spin Values ─────────────────────────────────────────────────────────
ISING_SPIN_UP: int = 1
ISING_SPIN_DOWN: int = -1

# ── Evaluation Metrics ────────────────────────────────────────────────────────
METRIC_SHARPE: str = "sharpe_ratio"
METRIC_RETURN: str = "expected_return"
METRIC_VOLATILITY: str = "volatility"
METRIC_MAX_DRAWDOWN: str = "max_drawdown"
