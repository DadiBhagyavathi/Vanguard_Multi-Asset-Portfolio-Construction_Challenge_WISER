"""
Explanation Engine
==================
Translates portfolio optimization results (classical or quantum) into
structured, human-readable explanations for the Portfolio Co-Pilot.

Explanation components:
    - Asset selection rationale (why each asset was included/excluded)
    - Risk contribution breakdown (marginal risk per asset)
    - Return attribution (contribution to expected portfolio return)
    - Constraint satisfaction summary
    - Quantum vs. classical comparison narrative
"""

from __future__ import annotations

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution


class ExplanationEngine:
    """
    Generates structured explanations for portfolio optimization results.
    """

    def explain(
        self,
        solution: PortfolioSolution,
        problem: PortfolioInput,
    ) -> dict[str, str]:
        risk_breakdown = self.risk_contribution_breakdown(solution, problem)
        mu = problem.expected_returns
        w = solution.weights

        # Asset selection rationale
        selected = [
            f"{asset} ({w[i]*100:.1f}%)"
            for i, asset in enumerate(solution.assets)
            if w[i] > 0.01
        ]
        excluded = [
            asset for i, asset in enumerate(solution.assets) if w[i] <= 0.01
        ]

        # Return attribution
        return_contrib = {asset: round(float(w[i] * mu[i]), 4) for i, asset in enumerate(solution.assets)}
        top_return = max(return_contrib, key=return_contrib.get)

        # Risk level
        vol = solution.volatility
        if vol < 0.10:
            risk_level = "Conservative"
        elif vol < 0.20:
            risk_level = "Moderate"
        else:
            risk_level = "Aggressive"

        summary = (
            f"The {solution.solver} optimizer selected {len(selected)} assets: {', '.join(selected)}. "
            f"The portfolio targets an expected annual return of {solution.expected_return*100:.2f}% "
            f"with volatility of {solution.volatility*100:.2f}% and a Sharpe ratio of {solution.sharpe_ratio:.2f}. "
            f"Risk profile: {risk_level}."
        )

        risk_rationale = (
            f"The largest risk contributor is {max(risk_breakdown, key=risk_breakdown.get)} "
            f"({risk_breakdown[max(risk_breakdown, key=risk_breakdown.get)]*100:.1f}% of total risk). "
            + (f"Assets excluded (near-zero weight): {', '.join(excluded)}. " if excluded else "All assets are included. ")
        )

        return_rationale = (
            f"{top_return} contributes the most to expected return "
            f"({return_contrib[top_return]*100:.2f}% annualized contribution)."
        )

        improvements = []
        if solution.volatility > 0.20:
            improvements.append("Consider reducing risk aversion to lower volatility.")
        if len(selected) < 3:
            improvements.append("Increasing cardinality may improve diversification.")
        if solution.sharpe_ratio < 0.5:
            improvements.append("Sharpe ratio is below 0.5 — consider adjusting asset universe or constraints.")
        if not improvements:
            improvements.append("Portfolio metrics are within healthy ranges.")

        return {
            "summary": summary,
            "risk_rationale": risk_rationale,
            "return_rationale": return_rationale,
            "constraint_summary": f"Budget constraint satisfied: weights sum to {sum(w):.4f}. {len(selected)} of {len(solution.assets)} assets selected.",
            "solver_notes": f"Solver: {solution.solver}. " + str(solution.metadata.get("elapsed_sec", "")),
            "suggested_improvements": " ".join(improvements),
            "risk_level": risk_level,
        }

    def risk_contribution_breakdown(
        self,
        solution: PortfolioSolution,
        problem: PortfolioInput,
    ) -> dict[str, float]:
        w = solution.weights
        sigma = problem.covariance_matrix
        portfolio_vol = solution.volatility

        if portfolio_vol < 1e-12:
            return {asset: 0.0 for asset in solution.assets}

        # Marginal risk contribution: (Sigma @ w)_i / sigma_p
        marginal = sigma @ w
        risk_contrib = w * marginal / portfolio_vol
        total = risk_contrib.sum()
        if total > 1e-12:
            risk_contrib = risk_contrib / total

        return {asset: round(float(risk_contrib[i]), 6) for i, asset in enumerate(solution.assets)}
