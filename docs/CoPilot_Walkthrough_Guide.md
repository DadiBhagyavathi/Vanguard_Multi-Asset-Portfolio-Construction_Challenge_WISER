# 🖥️ Portfolio Co-Pilot: Technical Architecture & Live Demo Walkthrough Guide

This guide describes the **technical architecture** of the web application and provides a **step-by-step walkthrough script** for presenting the Co-Pilot dashboard to the judges.

---

## ⚙️ SECTION 1: Technical Architecture (How it Works Under the Hood)

If a judge asks: *"What is the technical stack of the Co-Pilot and how does the frontend communicate with the backend?"*

```
┌─────────────────────────────────┐           HTTP POST (JSON)          ┌─────────────────────────────────┐
│       REACT FRONTEND            │  ───────────────────────────────►   │        FASTAPI BACKEND          │
│   (Vite + TypeScript + Plotly)  │  ◄───────────────────────────────   │  (Uvicorn + NumPy + Qiskit Aer) │
│                                 │      Response Data (JSON)           │                                 │
│  - Displays charts & sliders    │                                     │  - Runs optimization solvers    │
│  - Interactive analytics        │                                     │  - Enforces active-set repair   │
│  - Deploys chatbot interface    │                                     │  - Runs Explanation Engine      │
└─────────────────────────────────┘                                     └─────────────────────────────────┘
```

1.  **The Frontend (React + Vite + TypeScript)**:
    *   Designed as a single-page application using **React** and **TypeScript** for safety and speed.
    *   Styled with **TailwindCSS** for a responsive dark-theme design.
    *   Uses **Plotly.js** (`react-plotly.js`) to render the interactive charts, including the daily price charts, portfolio allocation pie charts, correlation heatmaps, and the Efficient Frontier scatter plots.
2.  **The Backend (FastAPI + Uvicorn)**:
    *   Built using **FastAPI**, a high-performance Python web framework, and run on a **Uvicorn** server.
    *   Handles optimization requests using core mathematical packages (`NumPy`, `SciPy`, `CVXPY`) and quantum simulation packages (`Qiskit`, `Qiskit Aer`).
3.  **Communication & Data Flow**:
    *   When you click **Optimize** or **Compare All**, the React frontend sends an HTTP `POST` request with a JSON payload containing the selected assets, risk aversion, budget, and cardinality parameters.
    *   The FastAPI backend processes the request, routes it to the corresponding solver (`ClassicalOptimizer` or `ImprovedQAOASolver`), runs the math, generates a natural language summary via the `ExplanationEngine`, and returns a structured JSON response containing the metrics, allocation weights, and text summaries.

---

## 🧭 SECTION 2: Live Demo Walkthrough Script (Step-by-Step)

Follow this script step-by-step while projecting your screen to the judges:

---

### Step 1: Landing on the Dashboard (`/`)
*   **What to do**: Show the landing page with the main statistics cards and charts.
*   **What to say**:
    > *"Welcome to the **Portfolio Co-Pilot**. This dashboard represents the market intelligence layer of our application.*
    > 
    > *Here, we connect directly to historical market data for our 10-asset universe, showing the annualized return and risk profile of each index. The interactive daily price chart at the top allows portfolio managers to track historical trends, while the asset summaries card displays individual asset volatilities, helping identify the historical risk profile of the market before running any optimization."*

---

### Step 2: The Portfolio Builder Page (`/builder`)
*   **What to do**: Click **Portfolio Builder** on the sidebar. Select **Improved QAOA**, set Risk Aversion to **2.0**, and click **Optimize**. Show the resulting pie chart and scroll down to the text block.
*   **What to say**:
    > *"Now, let's navigate to the **Portfolio Builder** page. This is our workspace for configuring and running individual solvers.*
    > 
    > *We can adjust parameters such as risk aversion, target cardinality, and maximum weight caps. I will select our **Improved QAOA** solver and run an optimization. *
    > 
    > *The system computes the allocations instantly. The pie chart displays our weights, showing that it respects the maximum weight limit. At the bottom, you can see the output from our **Explainability Engine**. Rather than displaying binary qubits, it translates the quantum probabilities into clear, natural language investment rationale, explaining that it prioritized defensive assets like Gold and Treasuries to offset the risk of high-volatility equities."*

---

### Step 3: The Comparison Dashboard (`/compare`)
*   **What to do**: Click **Comparison** on the sidebar. Keep the default assets selected, click **Compare All**, and point to the **Best Solver** banner.
*   **What to say**:
    > *"Next, let's look at the **Comparison Dashboard**—the benchmarking heart of our workspace where all three solvers run side-by-side.*
    > 
    > *When we click 'Compare All', the application runs the continuous classical model, standard QAOA, and our Improved QAOA. Notice that the green banner designates **Classical MVO** as the overall 'Best Solver' with a Sharpe ratio of **0.9837**.*
    > 
    > *This is mathematically correct: Classical MVO operates on a continuous search space and serves as our absolute theoretical limit. Standard QAOA is disqualified and ranked last. If we examine its weights, they sum to **150%**, violating our capital budget. Our **Improved QAOA** stands out as the quantum winner: it respects all budget limits and cardinality caps, achieving a Sharpe ratio of **0.9308**—within **5.2%** of the classical ceiling."*

---

### Step 4: The Charts Page (`/charts`)
*   **What to do**: Click **Charts** on the sidebar. Scroll to show the **Efficient Frontier scatter plot** and the **Asset Correlation Heatmap**.
*   **What to say**:
    > *"Moving to the **Charts** page, we get a deeper look at the portfolios.*
    > 
    > *The scatter plot maps the continuous **Efficient Frontier** (expected return versus portfolio risk). Notice that the Classical baseline and our Improved QAOA portfolios sit directly next to the optimal frontier line, proving the high quality of our optimization. Standard QAOA falls far below because of its constraint violations. Below this, the historical correlation heatmap visualizes the covariance between assets, showing the diversification benefits of our allocation."*

---

### Step 5: The AI Explanation Chat (`/explain`)
*   **What to do**: Click **AI Explanation** on the sidebar. Type the question: *"Why is Standard QAOA infeasible?"* or click one of the quick-prompt buttons.
*   **What to say**:
    > *"Finally, we visit the **AI Explanation** page. This is our interactive AI Co-Pilot chat workspace.*
    > 
    > *Users can ask natural language questions about the mathematical models, how the QUBO is compiled, or why Standard QAOA is infeasible. The AI answers immediately, explaining the underlying physics and finance theory. This bridges the gap between quantum computation and human decision-making, providing a fully explainable investment process.*
    > 
    > *This concludes our live walkthrough. Thank you, and we are ready to take your questions."*
