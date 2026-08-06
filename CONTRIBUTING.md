# Contributing Guide

Thank you for your interest in contributing to the Quantum Portfolio Optimization project.

## Getting Started

1. Fork the repository and clone your fork
2. Create a virtual environment: `python -m venv .venv && source .venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Create a feature branch: `git checkout -b feature/your-feature-name`

## Code Standards

- Follow [PEP 8](https://peps.python.org/pep-0008/) style guidelines
- Use type hints on all public functions
- Write docstrings for every module, class, and public method (Google style)
- Keep functions focused — one responsibility per function
- Run `ruff check .` before committing

## Testing

- All new features must include unit tests in `tests/`
- Run tests with: `pytest`
- Maintain test coverage above 80%

## Commit Messages

Use the [Conventional Commits](https://www.conventionalcommits.org/) format:

```
feat: add QAOA circuit depth optimization
fix: correct Ising model sign convention
docs: update QUBO formulation derivation
test: add edge cases for constraint handler
```

## Pull Request Process

1. Ensure all tests pass and coverage is maintained
2. Update relevant documentation in `docs/`
3. Reference any related issues in the PR description
4. Request a review from at least one maintainer

## Research Contributions

For contributions to the research paper or experiments:
- Add new experiments under `experiments/` with a descriptive folder name
- Document methodology and results in a `README.md` inside the experiment folder
- Update `paper/paper.md` if findings affect the manuscript

## Questions

Open a GitHub Issue using the appropriate template.
