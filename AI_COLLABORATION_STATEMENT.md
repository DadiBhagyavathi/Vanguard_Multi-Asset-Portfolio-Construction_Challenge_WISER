# Student AI Collaboration & Learning Statement

This project was built as part of our research and learning journey for the **WISER Global Quantum + AI Program 2026**. As undergraduate students exploring the intersection of quantum computing and quantitative finance, we did not have direct access to domain mentors or local guides. Therefore, we took a self-driven, hands-on learning approach to design, implement, and validate this hybrid classical-quantum portfolio optimization prototype.

To accelerate our learning and solve complex mathematical and software engineering bottlenecks, we utilized Generative AI tools as an interactive research assistant and co-programmer. 

Here is how we responsibly integrated AI into our workflow:

### 1. Conceptual Summarization & Research Paper Synthesis
We began by reading key scientific literature, including Harry Markowitz’s seminal *Portfolio Selection* (1952), Farhi et al.’s *Quantum Approximate Optimization Algorithm* (2014), and Egger et al.’s *Warm-starting quantum optimization* (2021). 
*   We used AI to summarize mathematical concepts, break down complex notations, and explain quantum mechanics theory (such as variational circuits and mixer unitaries) in simpler terms.
*   This enabled us to grasp the connection between continuous optimization, Quadratic Unconstrained Binary Optimization (QUBO) matrices, and Ising spin Hamiltonians much faster.

### 2. Software Architecture & Boilerplate Generation
Translating mathematical equations into working code is highly challenging, especially when managing strict financial constraints.
*   We designed the system's modular architecture (separating classical MVO, Ising compilers, and QAOA solvers).
*   We used AI to generate starter boilerplate code for Qiskit circuit templates and the FastAPI server endpoints.
*   AI helped us quickly implement standard algorithms like the budget simplex projection, saving us days of writing raw mathematical projection loops.

### 3. Debugging & Version Compatibility
Quantum computing software packages evolve rapidly, and package version conflicts are common.
*   We encountered severe API compatibility issues when upgrading from Qiskit 0.x/1.x syntax to Qiskit 2.0.
*   We used AI to debug deprecation warnings, handle type annotation bugs, and guide us through resolving networkx conflicts in our Python virtual environment.
*   This allowed us to maintain a clean codebase with 265 passing unit tests.

### 4. Interactive Learning & Peer Coding
Whenever we faced code exceptions or logic gaps, we used the AI as an interactive debugger. Instead of copying code blindly, we asked the AI to explain *why* errors occurred, helping us learn debugging methodologies for quantum state simulation.

### Summary
Every design decision, data range evaluation, and system parameter (such as our choice of tickers, risk aversion factors, and cardinality constraints) was guided by our research goals. AI served as a valuable virtual guide, empowering us as students to build a sophisticated, competition-grade quantum software prototype from scratch.

*WISER Global Quantum + AI Program 2026 × Vanguard*
