"""
Recommendation Summary
======================
Formats ExplanationEngine output into investor-facing summaries for the Co-Pilot UI.
"""

from __future__ import annotations

import numpy as np

from src.optimization.portfolio_model import PortfolioSolution


def format_summary(
    solution: PortfolioSolution,
    explanation: dict[str, str],
) -> str:
    """
    Format a portfolio solution and its explanation into a Markdown summary.

    Returns
    -------
    str — Markdown-formatted summary for display in the Co-Pilot UI.
    """
    w = solution.weights
    assets = solution.assets
    selected = [(assets[i], w[i]) for i in range(len(assets)) if w[i] > 0.01]
    selected.sort(key=lambda x: x[1], reverse=True)

    vol = solution.volatility
    risk_level = explanation.get("risk_level", "Moderate")

    lines = [
        f"## {solution.solver} Portfolio Recommendation",
        "",
        f"**{explanation.get('summary', '')}**",
        "",
        "### Key Metrics",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Expected Return | {solution.expected_return:.1%} |",
        f"| Volatility | {solution.volatility:.1%} |",
        f"| Sharpe Ratio | {solution.sharpe_ratio:.3f} |",
        f"| Risk Profile | {risk_level} |",
        "",
        "### Asset Allocation",
    ]
    for asset, weight in selected:
        bar = "█" * int(weight * 20)
        lines.append(f"- **{asset}**: {weight:.1%}  `{bar}`")

    lines += [
        "",
        "### Risk Analysis",
        explanation.get("risk_rationale", ""),
        "",
        "### Return Attribution",
        explanation.get("return_rationale", ""),
        "",
        "### Constraint Satisfaction",
        explanation.get("constraint_summary", ""),
        "",
        "### Suggested Improvements",
        explanation.get("suggested_improvements", ""),
    ]
    return "\n".join(lines)


def format_as_json(
    solution: PortfolioSolution,
    explanation: dict[str, str],
) -> dict:
    """
    Serialize solution and explanation to a JSON-compatible dict for the API.

    Returns
    -------
    dict — JSON-serializable representation of the solution and explanation.
    """
    return {
        "solver": solution.solver,
        "assets": solution.assets,
        "weights": solution.weights.tolist(),
        "metrics": {
            "expected_return": round(float(solution.expected_return), 6),
            "volatility": round(float(solution.volatility), 6),
            "sharpe_ratio": round(float(solution.sharpe_ratio), 6),
            "n_assets_selected": int(np.sum(solution.weights > 0.01)),
        },
        "explanation": explanation,
        "metadata": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in solution.metadata.items()
        },
    }
