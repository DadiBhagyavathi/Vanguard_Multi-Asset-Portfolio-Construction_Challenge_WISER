# User Guide

## Prerequisites

- Python 3.10+
- Node.js 18+ (for Co-Pilot frontend)
- Git

## Installation

```bash
git clone https://github.com/DadiBhagyavathi/Vanguard_Multi-Asset-Portfolio-Construction_Challenge_WISER
cd Quantum-Portfolio-Optimization-WISER
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Classical Optimizer

```bash
python src/main.py --mode classical --assets AAPL MSFT GOOGL AMZN --risk-param 0.5
```

## Running the Quantum Optimizer (QAOA)

```bash
python src/main.py --mode qaoa --assets AAPL MSFT GOOGL AMZN --p-layers 2
```

## Running the Co-Pilot Web App

```bash
# Backend
uvicorn copilot.backend.app:app --reload

# Frontend (separate terminal)
cd copilot/frontend
npm install && npm run dev
```



## Configuration

Edit `src/config/settings.py` to change:
- Default asset universe
- Risk-free rate
- QAOA circuit depth
- Backend simulator vs. real hardware


