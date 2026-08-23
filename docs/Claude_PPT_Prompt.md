# 🤖 Master Prompt for Claude: Deconstructing the Vanguard Quantum Portfolio Presentation

Copy and paste the following prompt directly into Claude to generate your complete 15-slide PowerPoint deck presentation.

***

```text
Act as an expert Quantum Computing Educator and Presentation Designer. I need you to write a complete 15-slide presentation deck outline and slide script for my project: "Portfolio Co-Pilot", which was built for the WISER × Vanguard Quantum Portfolio Challenge. 

The presentation will be given to Vanguard corporate officials and academic judges. Because my teammate and I need to defend this project confidently, you must write the slide content and presenter scripts in basic, easy-to-understand English using clear analogies (no complicated jargon!).

Use these five main analogies throughout the slides:
1. The Grocery Store Analogy (for NP-hard constraints: budget, cardinality, weight caps).
2. The Sand vs. Eggs Analogy (for continuous continuous weights vs. discrete qubits).
3. The Classroom Penalty Points Analogy (for QUBO constraints).
4. The Qubits-as-Magnets Analogy (for the Ising Spin Hamiltonian).
5. The Radio Tuning Analogy (for the QAOA classical-quantum hybrid loop).

For each of the 15 slides, provide:
- Slide Title
- Visual Suggestions (Which charts to show, layout style)
- Slide Text (Clear, simple bullet points)
- Speaker Script (Exactly what I should say in first-person plural: "My teammate Vasu and I...")

Here is the 15-Slide Structure:

Slide 1: Title & Welcome
- Title: Portfolio Co-Pilot: Hybrid Classical-Quantum Portfolio Optimization
- Team: DBQI (Dadi Bhagyavathi & Vasu Desik Kota)
- Context: WISER Program 2026, Industry Partner: Vanguard

Slide 2: The Core Problem: Why Portfolio Optimization is Hard
- Concept: Explain Markowitz Mean-Variance Optimization and why adding rules makes it non-convex and NP-hard.
- Analogy: Use the "Grocery Store" comparison (spending exactly $100, buying exactly 3 items, spending max $40 on any single item). Explain why checking millions of combinations makes standard computers freeze.

Slide 3: Vanguard's Real-World Constraints
- Concept: Explain why we set cardinality K=3 and Max Weight = 40% in our model to simulate Vanguard's index fund transaction cost controls.

Slide 4: High-Level Solution: Portfolio Co-Pilot
- Concept: Introduce the 8-phase pipeline workspace (ingesting data, mapping math, solving with quantum-classical loop, projecting repair, and generating AI insights).

Slide 5: Qubits as Switches (Sand vs. Eggs)
- Concept: Qubits are ON/OFF switches (0/1). Explain how we approximate continuous "sand" weights (MVO) using discrete "egg" increments (qubits).
- Math (Simple): B=4 bits per weight: Switch 1=50%, Switch 2=25%, Switch 3=12.5%, Switch 4=6.25%.

Slide 6: QUBO Matrix (The Classroom Penalty Points)
- Concept: Explain how we compile the return objective, risk covariance, and constraint penalties into a single matrix Q.
- Analogy: The teacher subtracting points from your grade if you break the rules (e.g. spending 150% instead of 100%).

Slide 7: Ising Spin Hamiltonian (Qubits as Magnets)
- Concept: Map QUBO binary variables to spin operators (+1/-1, UP/DOWN).
- Analogy: needle magnets pushing and pulling until they settle into the lowest energy state. When they settle, the UP/DOWN states tell us what to buy.

Slide 8: QAOA: The Radio Tuning Loop
- Concept: Parameterized circuit using cost and mixer unitaries.
- Analogy: Tuning dials A (beta) and B (gamma) back and forth. The quantum simulator measures the static noise (expectation), and the classical computer (COBYLA) decides which way to turn the dials next.

Slide 9: Why Standard QAOA Fails
- Concept: Explain why standard, random-start QAOA achieves a 0.00% feasibility rate.
- Detail: It gets stuck in the static, violating the budget constraint by holding 150-200% leverage (allocating 50% each to multiple assets).

Slide 10: Our 5 Upgrades: Bridging the Quantum Gap
- Concept: List the 5 improvements: Warm-start, Adaptive penalties, Multi-start COBYLA, Active-set repair, and Explainability.

Slide 11: Warm-Start (Pointing the Antenna)
- Concept: Instead of tuning the dials randomly, we look at the continuous classical solution (our map) and point the antenna directly toward the radio tower.

Slide 12: Active-Set Simplex Repair (The Parent Check)
- Concept: How we guarantee 100% feasibility.
- Analogy: A child builds a tower of 5 blocks instead of 3. A parent walks over, removes the extra blocks, and stacks the remaining 3 blocks perfectly. Show the Python function logic (`repair_weights` sorting, clipping at 40%, and dividing by total sum to normalize).

Slide 13: Performance Benchmarks (The Results)
- Visual: Point to "paper/figures/fig1_solver_comparison.png".
- Data: Classical MVO Sharpe (1.0615), Standard QAOA (0.6953), Improved QAOA (1.0442). Show that our Improved solver closes 95.3% of the classical-quantum performance gap.

Slide 14: Portfolio Allocations & Weights
- Visual: Point to "paper/figures/fig2_allocation_comparison.png".
- Detail: Improved QAOA selects exactly 3 assets (Gold, US Bonds, Real Estate) and caps individual allocations at 40%, obeying all constraints.

Slide 15: Future Path & Deployed Prototype
- Visual: Sequence of the 5 pages of the web app (Dashboard, Builder, Comparison, Charts, AI Explain).
- Conclusion: Future testing on physical QPUs (IBM Heron), XY-Mixers to restrict search space, and multi-period dynamic optimization.
```
