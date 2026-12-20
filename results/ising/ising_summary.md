# Ising Hamiltonian Summary

## Model Dimensions

| Parameter | Value |
|-----------|-------|
| Number of spins (N) | 40 |
| Number of assets | 10 |
| Bits per asset | 4 |
| Non-zero couplings | 780 |
| Energy offset | -84.398709 |

## Local Fields h

| Statistic | Value |
|-----------|-------|
| Minimum | -19.255152 |
| Maximum | -2.387212 |
| Mean | -8.997288 |
| Std Dev | 6.432410 |
| L2 norm | 69.950580 |

## Coupling Matrix J

| Statistic | Value |
|-----------|-------|
| Minimum | +0.000000 |
| Maximum | +6.267999 |
| Frobenius norm | 60.454588 |
| Symmetric | True |
| Diagonal zero | True |
| All finite | True |

## Validation

| Check | Result |
|-------|--------|
| h finite | True |
| J finite | True |
| J symmetric | True |
| J diagonal zero | True |
| Dimensions consistent | True |
| **Overall passed** | **True** |

## Round-Trip Verification

| Check | Value |
|-------|-------|
| Max reconstruction error (QUBO→Ising→QUBO) | 2.84e-14 |
| Tolerance | 1e-08 |
| Passed | True |

## Energy Landscape (2000 random samples)

| Statistic | Value |
|-----------|-------|
| Minimum energy | -207.903653 |
| Mean energy | -83.805793 |
| Maximum energy | +427.947231 |

## QUBO Configuration

| Parameter | Value |
|-----------|-------|
| Risk aversion λ | 2.0 |
| Cardinality K | 5 |
| Max weight | 0.2 |
| Penalty budget A | 10.0 |
| Penalty cardinality B | 10.0 |
| Penalty max weight C | 5.0 |

## Files Generated

- `ising_coefficients.csv` — h vector for all 40 spins
- `coupling_matrix.csv` — J matrix (40×40)
- `energy_examples.csv` — energy for named spin configurations
- `ising_heatmap.png` — coupling matrix heatmap
- `interaction_graph.png` — NetworkX spin interaction graph
- `coefficient_distribution.png` — h and J distributions
