# API Documentation

Base URL: `http://localhost:8000/api/v1`

---

## Endpoints

### `POST /optimize/classical`

Run classical mean-variance portfolio optimization.

**Request Body:**
```json
{
  "assets": ["AAPL", "MSFT", "GOOGL"],
  "risk_param": 0.5,
  "start_date": "2022-01-01",
  "end_date": "2024-01-01"
}
```

**Response:**
```json
{
  "weights": {"AAPL": 0.4, "MSFT": 0.35, "GOOGL": 0.25},
  "expected_return": 0.142,
  "volatility": 0.187,
  "sharpe_ratio": 0.76
}
```

---

### `POST /optimize/quantum`

Run QAOA-based quantum portfolio optimization.

**Request Body:**
```json
{
  "assets": ["AAPL", "MSFT", "GOOGL"],
  "cardinality": 2,
  "p_layers": 2,
  "backend": "aer_simulator"
}
```

**Response:**
```json
{
  "selected_assets": ["AAPL", "MSFT"],
  "weights": {"AAPL": 0.55, "MSFT": 0.45},
  "energy": -3.142,
  "circuit_depth": 24
}
```

---

### `GET /explain/{optimization_id}`

Retrieve natural language explanation for a completed optimization.

**Response:**
```json
{
  "summary": "The portfolio selects AAPL and MSFT based on...",
  "risk_rationale": "...",
  "return_rationale": "..."
}
```

---


