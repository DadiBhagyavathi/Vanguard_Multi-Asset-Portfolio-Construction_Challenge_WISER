# 💻 Code Explanation Guide: Bridging the Analogies to Python

This guide connects the **everyday analogies** directly to your **actual Python files, functions, and code logic**. Use this to explain to judges exactly *how* your code performs these operations.

---

## 🗂️ 1. Project Directory Structure
Here are the key directories and files where all the work happens:
*   `src/quantum/`: Contains all quantum compiler and solver logic.
    *   [`qubo.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/qubo.py): Compiles objectives and constraints into the QUBO matrix.
    *   [`ising.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/ising.py): Converts the QUBO matrix to the Ising Spin Hamiltonian.
    *   [`qaoa.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/qaoa.py): The standard, unoptimized QAOA circuit.
    *   [`improved_qaoa.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/improved_qaoa.py): Our optimized solver containing the 5 upgrades.
*   `optimization/`: Contains classical mathematical models.
    *   [`classical_optimizer.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/optimization/classical_optimizer.py): Solves the continuous baseline using CVXPY.
*   `copilot/backend/`: Serves the FastAPI REST API.
    *   [`app.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/copilot/backend/app.py): Manages comparisons and handles the winner ranking.

---

## 📝 2. Code Walkthrough: How the Math is Written

### Component A: Creating the Penalty System (QUBO Compiler)
*   **File**: [`src/quantum/qubo.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/qubo.py)
*   **Key Function**: `build_qubo_matrix()`
*   **Analogy**: The school teacher defining penalty rules.
*   **Code Explanation**:
    *   We stack all binary variables (our light switches) into a vector.
    *   We build matrices for returns, covariance risk, and constraints.
    *   For the budget constraint (spending exactly 100%), we write:
        ```python
        Q_budget = penalty_coefficient * (W.T @ W)
        ```
        This penalizes the system if the sum of selected switch values deviates from $1.0$.
    *   We assemble the final matrix:
        ```python
        Q = Q_return + Q_risk + A * Q_budget + B * Q_cardinality + C * Q_max_weight
        ```
*   **Why we did this**: A quantum computer cannot natively understand "don't spend more than $100$". By encoding these rules as math penalties, we make constraint compliance the lowest-energy state.

---

### Component B: Mapping Rules to Magnetism (Ising Converter)
*   **File**: [`src/quantum/ising.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/ising.py)
*   **Key Function**: `convert_qubo_to_ising()`
*   **Analogy**: Translating classroom rules into magnetic attraction/repulsion forces.
*   **Code Explanation**:
    *   We convert the binary variables $x_i \in \{0, 1\}$ into spins $s_i \in \{-1, +1\}$.
    *   The coupling force ($J$) between any two qubits $i$ and $j$ is calculated as:
        ```python
        J[i, j] = Q[i, j] / 4.0
        ```
    *   The linear magnetic field ($h$) acting on a single qubit $i$ is:
        ```python
        h[i] = (row_sum[i] + Q[i, i]) / 4.0
        ```
*   **Why we did this**: Qiskit quantum circuits only execute operations on quantum spins using Pauli-Z rotation gates. This math translates our financial scoring matrix directly into physical spin rotation commands.

---

### Component C: Tuning the Radio Dials (Standard QAOA)
*   **File**: [`src/quantum/qaoa.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/qaoa.py)
*   **Key Function**: `solve()`
*   **Analogy**: Listening to the static noise and turning the dials.
*   **Code Explanation**:
    *   We build a parameterized circuit using alternating unitaries:
        *   `cost_operator`: encodes the Ising Hamiltonian.
        *   `mixer_operator`: allows quantum transitions.
    *   We measure the circuit expectation value, which acts as the "static noise volume".
    *   We use a classical optimizer (`COBYLA`) to evaluate the measurement, compute the next step, and update the dials ($\beta, \gamma$).

---

### Component D: Pointing the Antenna (Warm-Start QAOA)
*   **File**: [`src/quantum/improved_qaoa.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/improved_qaoa.py)
*   **Key Function**: `_get_warm_start_states()`
*   **Analogy**: Looking at a map and pointing your antenna toward the radio tower first, instead of searching randomly.
*   **Code Explanation**:
    *   We run the continuous classical solver first to find the optimal continuous weights.
    *   We map these weights to initialization rotation angles:
        ```python
        theta = 2.0 * np.arcsin(np.sqrt(classical_weights))
        ```
    *   We apply $R_y(\theta)$ gates to initialize our qubits.
*   **Why we did this**: By starting the quantum search near the classical continuous optimum, we avoid starting in random states, speeding up convergence and avoiding barren plateaus.

---

### Component E: The Parent Check (Active-Set Portfolio Repair)
*   **File**: [`src/quantum/improved_qaoa.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/src/quantum/improved_qaoa.py#L207-L247)
*   **Key Function**: `repair_weights()`
*   **Analogy**: A parent removing extra blocks from a child's tower to make it exactly 3 blocks high and perfectly straight.
*   **Code Explanation**:
    ```python
    def repair_weights(raw_weights, max_weight=0.40, cardinality=3):
        w = raw_weights.copy()
        if cardinality is not None:
            # Sort the weights and keep only the top K assets
            indices = np.argsort(w)[::-1]
            w[indices[cardinality:]] = 0.0
            
        # Clip individual weights to the maximum allowed concentration (e.g., 40%)
        w = np.clip(w, 0.0, max_weight)
        
        # Divide by the sum to force them to add up to exactly 100%
        total = w.sum()
        return w / total
    ```
*   **Why we did this**: Because quantum measurements in the legacy 20-qubit QUBO often violate budget and cardinality constraints, `repair_weights()` projects the decoded weights onto the feasible simplex post-hoc (while `raw_feasible` in metadata records whether the raw bitstring was actually feasible before repair).

---

### Component F: Disqualifying Cheaters (Winner Ranking)
*   **File**: [`copilot/backend/app.py`](file:///c:/Users/dell/Desktop/Vanguard_Project/Quantum-Portfolio-Optimization-WISER/copilot/backend/app.py)
*   **Key Endpoint**: `/api/v1/compare`
*   **Analogy**: Disqualifying a runner who cheated by jumping into a car to reach the finish line.
*   **Code Explanation**:
    *   We fetch results from Classical MVO, Standard QAOA, and Improved QAOA.
    *   We verify budget constraint feasibility:
        ```python
        # Check if the sum of weights is close to 1.0 (within 2% tolerance)
        is_feasible = abs(np.sum(weights) - 1.0) <= 0.02
        ```
    *   If a solver is infeasible (Standard QAOA), we set its comparison rank score to `-999.0`.
*   **Why we did this**: In standard benchmarks, Standard QAOA looks "better" because it claims a high Sharpe ratio. However, it only does this by allocating 150% or 200% of the budget. By tracking feasibility, we ensure only valid portfolios can win the "Best Solver" banner on the dashboard.
