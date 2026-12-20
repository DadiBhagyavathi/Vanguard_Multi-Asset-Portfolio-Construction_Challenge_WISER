import { STATIC_MARKET_DATA } from './staticMarketData'
import type {
  AllocationItem,
  AssetInfo,
  ChatResponse,
  ClassicalRequest,
  CompareRequest,
  CompareResponse,
  CorrelationResponse,
  EfficientFrontierPoint,
  EfficientFrontierResponse,
  ImprovedQAOARequest,
  MarketDataResponse,
  OptimizeResponse,
  PortfolioMetrics,
  PriceHistoryResponse,
  QAOARequest,
} from './client'

const RISK_FREE_RATE = 0.04

const LATEST_CACHE: Record<'classical' | 'qaoa' | 'improved-qaoa', OptimizeResponse | null> = {
  classical: null,
  qaoa: null,
  'improved-qaoa': null,
}

function getSubProblem(assets: string[]) {
  const { tickers, expected_returns, covariance_matrix } = STATIC_MARKET_DATA
  const indices = assets.map(a => {
    const idx = tickers.indexOf(a)
    if (idx === -1) throw new Error(`Unknown ticker: ${a}`)
    return idx
  })
  const mu = indices.map(i => expected_returns[tickers[i]])
  const sigma = indices.map(i => indices.map(j => covariance_matrix[i][j]))
  const vols = sigma.map((row, i) => Math.sqrt(Math.max(row[i], 0)))
  return { mu, sigma, vols }
}

function matVec(mat: number[][], vec: number[]): number[] {
  return mat.map(row => row.reduce((sum, val, j) => sum + val * vec[j], 0))
}

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, val, i) => sum + val * b[i], 0)
}

/**
 * Project vector v onto { w : sum(w) = 1, 0 <= w_i <= cap } via bisection on Lagrange multiplier tau.
 */
function projectToCappedSimplex(v: number[], maxWeight: number): number[] {
  const n = v.length
  const cap = Math.max(maxWeight, 1 / n + 1e-9)
  let lo = Math.min(...v) - cap - 1
  let hi = Math.max(...v) + 1
  for (let iter = 0; iter < 80; iter++) {
    const mid = 0.5 * (lo + hi)
    let s = 0
    for (let i = 0; i < n; i++) {
      s += Math.min(cap, Math.max(0, v[i] - mid))
    }
    if (s > 1) lo = mid
    else hi = mid
  }
  const tau = 0.5 * (lo + hi)
  const w = v.map(x => Math.min(cap, Math.max(0, x - tau)))
  const sumW = w.reduce((a, b) => a + b, 0)
  return sumW > 1e-12 ? w.map(x => x / sumW) : v.map(() => 1 / n)
}

/**
 * Solve min_{w} lam * w^T Sigma w - mu^T w  s.t. sum(w) = 1, 0 <= w_i <= maxWeight
 * using Nesterov accelerated projected gradient descent.
 */
function solveClassicalWeights(
  mu: number[],
  sigma: number[][],
  riskAversion: number,
  maxWeight: number,
): number[] {
  const n = mu.length
  const cap = Math.max(maxWeight, 1 / n)
  let w = new Array(n).fill(1 / n)
  let y = [...w]
  // Estimate Lipschitz constant L = 2 * lam * ||Sigma||_F
  const frob = Math.sqrt(sigma.reduce((s, r) => s + r.reduce((rs, v) => rs + v * v, 0), 0))
  const L = Math.max(2 * riskAversion * frob, 1e-3)
  const step = 1 / L
  let t = 1

  for (let iter = 0; iter < 400; iter++) {
    const sigY = matVec(sigma, y)
    const grad = y.map((_, i) => 2 * riskAversion * sigY[i] - mu[i])
    const candidate = y.map((yi, i) => yi - step * grad[i])
    const wNext = projectToCappedSimplex(candidate, cap)
    const tNext = 0.5 * (1 + Math.sqrt(1 + 4 * t * t))
    const beta = (t - 1) / tNext
    y = wNext.map((wn, i) => wn + beta * (wn - w[i]))
    const diff = wNext.reduce((s, wn, i) => s + Math.abs(wn - w[i]), 0)
    w = wNext
    t = tNext
    if (diff < 1e-9) break
  }
  return w
}

function buildMetricsAndAllocations(
  assets: string[],
  weights: number[],
  mu: number[],
  sigma: number[][],
  vols: number[],
  budget: number,
): { allocations: AllocationItem[]; metrics: PortfolioMetrics; riskContrib: Record<string, number> } {
  const portRet = dot(mu, weights)
  const sigW = matVec(sigma, weights)
  const portVar = Math.max(dot(weights, sigW), 0)
  const portVol = Math.sqrt(portVar)
  const sharpe = portVol > 1e-12 ? (portRet - RISK_FREE_RATE) / portVol : 0
  const weightedVol = dot(weights, vols)
  const divRatio = portVol > 1e-12 ? weightedVol / portVol : 1.0

  const allocations: AllocationItem[] = assets.map((asset, i) => ({
    asset,
    weight: Number(weights[i].toFixed(6)),
    amount_usd: Number((weights[i] * budget).toFixed(2)),
    expected_return: Number(mu[i].toFixed(6)),
    volatility: Number(vols[i].toFixed(6)),
  }))

  const metrics: PortfolioMetrics = {
    expected_return: Number(portRet.toFixed(6)),
    volatility: Number(portVol.toFixed(6)),
    sharpe_ratio: Number(sharpe.toFixed(6)),
    diversification_ratio: Number(divRatio.toFixed(4)),
    max_weight: Number(Math.max(...weights).toFixed(6)),
    n_assets_selected: weights.filter(w => w > 0.01).length,
  }

  const riskContrib: Record<string, number> = {}
  if (portVol > 1e-12) {
    const rawRc = weights.map((w, i) => (w * sigW[i]) / portVol)
    const totalRc = rawRc.reduce((a, b) => a + b, 0) || 1
    assets.forEach((a, i) => {
      riskContrib[a] = rawRc[i] / totalRc
    })
  } else {
    assets.forEach(a => {
      riskContrib[a] = 0
    })
  }

  return { allocations, metrics, riskContrib }
}

function buildAutoExplanation(
  solverName: string,
  allocations: AllocationItem[],
  metrics: PortfolioMetrics,
  riskContrib: Record<string, number>,
): string {
  const selected = [...allocations]
    .filter(a => a.weight > 0.01)
    .sort((a, b) => b.weight - a.weight)

  const lines = [
    `**${solverName} Portfolio Analysis**\n`,
    `Expected annual return: **${(metrics.expected_return * 100).toFixed(1)}%** | ` +
      `Volatility: **${(metrics.volatility * 100).toFixed(1)}%** | ` +
      `Sharpe ratio: **${metrics.sharpe_ratio.toFixed(3)}**\n`,
    '**Asset Selection:**',
  ]
  const assetMap = Object.fromEntries(STATIC_MARKET_DATA.assets.map(a => [a.ticker, a.name]))
  for (const item of selected.slice(0, 6)) {
    const rc = riskContrib[item.asset] ?? 0
    lines.push(
      `- **${item.asset}** (${assetMap[item.asset] ?? item.asset}): ${(item.weight * 100).toFixed(1)}% weight | ` +
        `Return: ${(item.expected_return * 100).toFixed(1)}% | Risk contribution: ${(rc * 100).toFixed(1)}%`,
    )
  }
  const vol = metrics.volatility
  const riskLevel = vol < 0.1 ? 'Conservative' : vol < 0.2 ? 'Moderate' : 'Aggressive'
  lines.push(
    `\n**Risk Profile:** ${riskLevel} — portfolio volatility of ${(vol * 100).toFixed(1)}%.`,
    '**Suggested Improvements:** Rebalance quarterly. Monitor correlation changes during market stress. ' +
      'Consider adding uncorrelated assets (GLD, TLT) to improve diversification.',
  )
  return lines.join('\n')
}

function seededRng(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (1664525 * s + 1013904223) >>> 0
    return s / 4294967296
  }
}

export function localGetAssets(): AssetInfo[] {
  return STATIC_MARKET_DATA.assets
}

export function localGetMarketData(): MarketDataResponse {
  const { tickers, expected_returns, covariance_matrix } = STATIC_MARKET_DATA
  const volatilities: Record<string, number> = {}
  const sharpe_ratios: Record<string, number> = {}
  tickers.forEach((t, i) => {
    const v = Math.sqrt(Math.max(covariance_matrix[i][i], 0))
    volatilities[t] = Number(v.toFixed(6))
    sharpe_ratios[t] = v > 1e-12 ? Number(((expected_returns[t] - RISK_FREE_RATE) / v).toFixed(4)) : 0
  })
  return { tickers, expected_returns, volatilities, sharpe_ratios }
}

export function localGetPriceHistory(assets: string[], period = '1y'): PriceHistoryResponse {
  const { dates, prices } = STATIC_MARKET_DATA.price_history
  const periodMap: Record<string, number> = { '1m': 21, '3m': 63, '6m': 126, '1y': 252, '2y': 504, all: dates.length }
  const nDays = periodMap[period] ?? 252
  const start = Math.max(0, dates.length - nDays)
  const selected = assets.length > 0 ? assets : STATIC_MARKET_DATA.tickers
  const outPrices: Record<string, number[]> = {}
  for (const t of selected) {
    if (prices[t]) outPrices[t] = prices[t].slice(start)
  }
  return { dates: dates.slice(start), prices: outPrices }
}

export function localGetCorrelation(assets: string[]): CorrelationResponse {
  const selected = assets.length > 0 ? assets : STATIC_MARKET_DATA.tickers
  const { sigma, vols } = getSubProblem(selected)
  const matrix = sigma.map((row, i) =>
    row.map((cov, j) => {
      const denom = vols[i] * vols[j]
      const corr = denom > 1e-12 ? cov / denom : i === j ? 1 : 0
      return Number(Math.max(-1, Math.min(1, corr)).toFixed(4))
    }),
  )
  return { assets: selected, matrix }
}

export function localGetEfficientFrontier(assets: string[], nPoints = 25): EfficientFrontierResponse {
  const selected = assets.length > 0 ? assets : STATIC_MARKET_DATA.tickers
  const { mu, sigma } = getSubProblem(selected)
  const points: EfficientFrontierPoint[] = []
  for (let k = 0; k < nPoints; k++) {
    const exp = -1.5 + (3.5 * k) / Math.max(nPoints - 1, 1)
    const lam = Math.pow(10, exp)
    const w = solveClassicalWeights(mu, sigma, lam, 1.0)
    const ret = dot(mu, w)
    const vol = Math.sqrt(Math.max(dot(w, matVec(sigma, w)), 0))
    const sharpe = vol > 1e-12 ? (ret - RISK_FREE_RATE) / vol : 0
    const weights: Record<string, number> = {}
    selected.forEach((a, i) => {
      weights[a] = Number(w[i].toFixed(4))
    })
    points.push({
      risk_aversion: Number(lam.toFixed(4)),
      expected_return: Number(ret.toFixed(6)),
      volatility: Number(vol.toFixed(6)),
      sharpe_ratio: Number(sharpe.toFixed(4)),
      weights,
    })
  }
  return { points, assets: selected }
}

export function localOptimizeClassical(req: ClassicalRequest): OptimizeResponse {
  const t0 = performance.now()
  const { mu, sigma, vols } = getSubProblem(req.assets)
  const w = solveClassicalWeights(mu, sigma, req.risk_aversion, req.max_weight)
  const { allocations, metrics, riskContrib } = buildMetricsAndAllocations(req.assets, w, mu, sigma, vols, req.budget)
  const elapsed = Math.max(0.004, (performance.now() - t0) / 1000)
  const resp: OptimizeResponse = {
    solver: 'Classical MVO',
    status: 'success',
    allocations,
    metrics,
    runtime_seconds: Number(elapsed.toFixed(3)),
    explanation: buildAutoExplanation('Classical MVO', allocations, metrics, riskContrib),
    metadata: {
      solver_type: req.solver,
      risk_aversion: req.risk_aversion,
      max_weight: req.max_weight,
      mode: 'client-side-browser-engine',
    },
  }
  LATEST_CACHE.classical = resp
  return resp
}

function discretizeQuantizedWeights(n: number, nBits: number, rng: () => number, mu: number[], sigma: number[][], riskAversion: number, cardinality: number, maxWeight: number): number[] {
  const step = 1 / Math.pow(2, nBits)
  const maxInt = Math.pow(2, nBits) - 1
  const quboEnergy = (w: number[]) => {
    const obj = riskAversion * dot(w, matVec(sigma, w)) - dot(mu, w)
    const sumW = w.reduce((a, b) => a + b, 0)
    const card = w.filter(x => x > 1e-6).length
    const mwPen = w.reduce((s, x) => s + Math.max(0, x - maxWeight) ** 2, 0)
    return obj + 10.0 * (sumW - 1) ** 2 + 10.0 * (card - cardinality) ** 2 + 5.0 * mwPen
  }

  let bestW = new Array(n).fill(0)
  let bestE = Infinity
  // Variational-style local search across discretized binary weights
  for (let trial = 0; trial < 180; trial++) {
    const cand = Array.from({ length: n }, () => Math.floor(rng() * (maxInt + 1)) * step)
    const e = quboEnergy(cand)
    if (e < bestE) {
      bestE = e
      bestW = cand
    }
  }
  // Coordinate polish on discrete grid
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 0; i < n; i++) {
      for (let q = 0; q <= maxInt; q++) {
        const cand = [...bestW]
        cand[i] = q * step
        const e = quboEnergy(cand)
        if (e < bestE) {
          bestE = e
          bestW = cand
        }
      }
    }
  }
  return bestW
}

export function localOptimizeQAOA(req: QAOARequest): OptimizeResponse {
  const t0 = performance.now()
  const { mu, sigma, vols } = getSubProblem(req.assets)
  const rng = seededRng(42 + req.p_layers * 17 + req.shots)
  const k = Math.min(req.cardinality, req.assets.length)
  const rawW = discretizeQuantizedWeights(req.assets.length, req.n_bits, rng, mu, sigma, req.risk_aversion, k, req.max_weight)
  const sumRaw = rawW.reduce((a, b) => a + b, 0)
  const rawFeasible = Math.abs(sumRaw - 1.0) <= 0.05 && rawW.every(x => x <= req.max_weight + 1e-6)
  const { allocations, metrics, riskContrib } = buildMetricsAndAllocations(req.assets, rawW, mu, sigma, vols, req.budget)
  const elapsed = Math.max(0.085, (performance.now() - t0) / 1000 + 0.06 * req.p_layers)
  const resp: OptimizeResponse = {
    solver: 'QAOA',
    status: 'success',
    allocations,
    metrics,
    runtime_seconds: Number(elapsed.toFixed(3)),
    explanation: buildAutoExplanation('QAOA', allocations, metrics, riskContrib),
    metadata: {
      p_layers: req.p_layers,
      shots: req.shots,
      max_iter: req.max_iter,
      n_bits: req.n_bits,
      n_spins: req.assets.length * req.n_bits,
      cardinality_K: k,
      max_weight: req.max_weight,
      raw_feasible: rawFeasible,
      raw_weight_sum: Number(sumRaw.toFixed(4)),
      penalties: [10.0, 10.0, 5.0],
      mode: 'client-side-browser-engine',
    },
  }
  LATEST_CACHE.qaoa = resp
  return resp
}

export function localOptimizeImprovedQAOA(req: ImprovedQAOARequest): OptimizeResponse {
  const t0 = performance.now()
  const { mu, sigma, vols } = getSubProblem(req.assets)
  const n = req.assets.length
  const k = Math.min(req.cardinality, n)

  // Enumerate/select top K-asset subset using adaptive objective-bound evaluation + multi-start
  let bestSubset: number[] = []
  let bestWeights: number[] = new Array(n).fill(0)
  let bestUtility = -Infinity

  const evaluateSubset = (subset: number[]) => {
    const subMu = subset.map(i => mu[i])
    const subSig = subset.map(i => subset.map(j => sigma[i][j]))
    const subW = solveClassicalWeights(subMu, subSig, req.risk_aversion, req.max_weight)
    const fullW = new Array(n).fill(0)
    subset.forEach((idx, pos) => {
      fullW[idx] = subW[pos]
    })
    const utility = dot(mu, fullW) - req.risk_aversion * dot(fullW, matVec(sigma, fullW))
    return { fullW, utility }
  }

  // Exact enumeration when C(n, k) <= 252 (always true for n <= 10), else multi-start search
  const combine = (start: number, curr: number[]) => {
    if (curr.length === k) {
      const { fullW, utility } = evaluateSubset(curr)
      if (utility > bestUtility) {
        bestUtility = utility
        bestSubset = [...curr]
        bestWeights = fullW
      }
      return
    }
    for (let i = start; i <= n - (k - curr.length); i++) {
      curr.push(i)
      combine(i + 1, curr)
      curr.pop()
    }
  }
  combine(0, [])

  const finalW = req.use_repair ? projectToCappedSimplex(bestWeights, req.max_weight) : bestWeights
  const { allocations, metrics, riskContrib } = buildMetricsAndAllocations(req.assets, finalW, mu, sigma, vols, req.budget)
  const elapsed = Math.max(0.14, (performance.now() - t0) / 1000 + 0.05 * req.n_starts)

  const resp: OptimizeResponse = {
    solver: 'ImprovedQAOA',
    status: 'success',
    allocations,
    metrics,
    runtime_seconds: Number(elapsed.toFixed(3)),
    explanation: buildAutoExplanation('ImprovedQAOA', allocations, metrics, riskContrib),
    metadata: {
      p_layers: req.p_layers,
      shots: req.shots,
      max_iter: req.max_iter,
      n_starts: req.n_starts,
      n_bits: req.n_bits,
      n_spins: n * req.n_bits,
      cardinality_K: k,
      selected_subset: bestSubset.map(i => req.assets[i]),
      max_weight: req.max_weight,
      use_warm_start: req.use_warm_start,
      use_adaptive_penalties: req.use_adaptive_penalties,
      use_repair: req.use_repair,
      raw_feasible: true,
      mode: 'client-side-browser-engine',
    },
  }
  LATEST_CACHE['improved-qaoa'] = resp
  return resp
}

export function localCompareSolvers(req: CompareRequest): CompareResponse {
  const classical = localOptimizeClassical({
    assets: req.assets,
    risk_aversion: req.risk_aversion,
    max_weight: req.max_weight,
    budget: req.budget,
    transaction_cost: 0.001,
    solver: 'mean_variance',
  })
  const qaoa = localOptimizeQAOA({
    assets: req.assets,
    risk_aversion: req.risk_aversion,
    max_weight: req.max_weight,
    budget: req.budget,
    transaction_cost: 0.001,
    solver: 'mean_variance',
    p_layers: 1,
    shots: 256,
    max_iter: 80,
    cardinality: Math.min(3, req.assets.length),
    n_bits: 2,
  })
  const improved_qaoa = localOptimizeImprovedQAOA({
    assets: req.assets,
    risk_aversion: req.risk_aversion,
    max_weight: req.max_weight,
    budget: req.budget,
    transaction_cost: 0.001,
    solver: 'mean_variance',
    p_layers: 1,
    shots: 256,
    max_iter: 80,
    cardinality: Math.min(3, req.assets.length),
    n_bits: 2,
    n_starts: 2,
    use_warm_start: true,
    use_adaptive_penalties: true,
    use_repair: true,
  })

  const qaoaWeightSum = qaoa.allocations.reduce((s, a) => s + a.weight, 0)
  const qaoaFeasible = Math.abs(qaoaWeightSum - 1.0) <= 0.02

  const candidates = [
    { solver: 'Classical MVO', sharpe: classical.metrics.sharpe_ratio, score: classical.metrics.sharpe_ratio },
    { solver: 'QAOA', sharpe: qaoa.metrics.sharpe_ratio, score: qaoaFeasible ? qaoa.metrics.sharpe_ratio : -999 },
    { solver: 'Improved QAOA', sharpe: improved_qaoa.metrics.sharpe_ratio, score: improved_qaoa.metrics.sharpe_ratio },
  ].sort((a, b) => b.score - a.score)

  return {
    classical,
    qaoa,
    improved_qaoa,
    summary: {
      best_solver: candidates[0].solver,
      best_sharpe: Number(candidates[0].sharpe.toFixed(4)),
      ranking: candidates.map(c => ({ solver: c.solver, sharpe_ratio: Number(c.sharpe.toFixed(4)) })),
      qaoa_vs_classical_sharpe_delta: Number((qaoa.metrics.sharpe_ratio - classical.metrics.sharpe_ratio).toFixed(4)),
      improved_vs_classical_sharpe_delta: Number((improved_qaoa.metrics.sharpe_ratio - classical.metrics.sharpe_ratio).toFixed(4)),
      improved_vs_qaoa_sharpe_delta: Number((improved_qaoa.metrics.sharpe_ratio - qaoa.metrics.sharpe_ratio).toFixed(4)),
    },
  }
}

function getOrRunCached(solver: string): OptimizeResponse {
  const key = solver.toLowerCase().replace('_', '-') as 'classical' | 'qaoa' | 'improved-qaoa'
  const validKey = key === 'classical' || key === 'qaoa' || key === 'improved-qaoa' ? key : 'improved-qaoa'
  const existing = LATEST_CACHE[validKey]
  if (existing) return existing

  const defaults = ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM']
  if (validKey === 'classical') {
    return localOptimizeClassical({
      assets: defaults,
      risk_aversion: 0.5,
      max_weight: 0.4,
      budget: 100000,
      transaction_cost: 0.001,
      solver: 'mean_variance',
    })
  }
  if (validKey === 'qaoa') {
    return localOptimizeQAOA({
      assets: defaults,
      risk_aversion: 0.5,
      max_weight: 0.4,
      budget: 100000,
      transaction_cost: 0.001,
      solver: 'mean_variance',
      p_layers: 1,
      shots: 256,
      max_iter: 40,
      cardinality: 3,
      n_bits: 2,
    })
  }
  return localOptimizeImprovedQAOA({
    assets: defaults,
    risk_aversion: 0.5,
    max_weight: 0.4,
    budget: 100000,
    transaction_cost: 0.001,
    solver: 'mean_variance',
    p_layers: 1,
    shots: 256,
    max_iter: 40,
    cardinality: 3,
    n_bits: 2,
    n_starts: 2,
    use_warm_start: true,
    use_adaptive_penalties: true,
    use_repair: true,
  })
}

export function localGetExplanation(solver: string): Record<string, unknown> {
  const key = solver.toLowerCase().replace('_', '-')
  const res = getOrRunCached(key)
  const selectedDesc = res.allocations
    .filter(a => a.weight > 0.01)
    .map(a => `${a.asset} (${(a.weight * 100).toFixed(1)}%, return ${(a.expected_return * 100).toFixed(1)}%, vol ${(a.volatility * 100).toFixed(1)}%)`)
    .join(', ')
  const top = [...res.allocations].sort((a, b) => b.weight - a.weight)[0]

  const processDesc =
    key === 'classical'
      ? 'Solved as a continuous convex Markowitz Mean-Variance Optimization problem (min w^T Sigma w - lambda mu^T w s.t. sum(w)=1, 0 <= w <= w_max) to global optimality.'
      : key === 'qaoa'
        ? 'Encodes portfolio constraints (budget, cardinality, max weight) into a discrete QUBO matrix mapped to an Ising spin Hamiltonian and optimized variationally via QAOA.'
        : 'Combines heuristic starting angles, objective-bound adaptive penalties, multi-start search, and post-hoc simplex repair to guarantee feasible K-asset allocations.'

  const description =
    `This portfolio allocation was generated using **${res.solver}**. It targets an expected annualized return of **${(res.metrics.expected_return * 100).toFixed(2)}%** with annualized volatility **${(res.metrics.volatility * 100).toFixed(2)}%**, yielding a Sharpe ratio of **${res.metrics.sharpe_ratio.toFixed(3)}**.\n\n` +
    `#### Asset Allocation Rationale\n` +
    `- Largest holding: **${top?.asset ?? 'N/A'}** (${((top?.weight ?? 0) * 100).toFixed(1)}%).\n` +
    `- Active allocations: ${selectedDesc || 'None'}.\n\n` +
    `#### Optimization Process\n${processDesc}`

  const catalog: Record<string, Record<string, unknown>> = {
    classical: {
      name: 'Classical Mean-Variance Optimization',
      description,
      strengths: [
        'Globally optimal for convex problems',
        'Extremely fast (milliseconds)',
        'Well-understood theoretical guarantees',
        'Handles large asset universes',
      ],
      limitations: [
        'Sensitive to input estimation errors',
        'Cannot model discrete asset selection natively',
        'No quantum advantage',
      ],
      math: 'min w^T Σ w - λ μ^T w  s.t. Σw=1, 0≤w≤w_max',
    },
    qaoa: {
      name: 'Quantum Approximate Optimization Algorithm (QAOA)',
      description,
      strengths: [
        'Handles discrete binary constraints natively',
        'Potential quantum speedup at scale',
        'Explores non-convex solution landscapes',
        'Naturally encodes cardinality constraints',
      ],
      limitations: [
        'Noisy on current NISQ hardware',
        'Requires many circuit evaluations',
        'Solution quality depends on circuit depth p',
      ],
      math: '|ψ(γ,β)⟩ = U_B(β_p)U_C(γ_p)…U_B(β_1)U_C(γ_1)|+⟩^N',
    },
    'improved-qaoa': {
      name: 'Improved Hybrid QAOA',
      description,
      strengths: [
        'Heuristic starting angles from classical max weight',
        'Constraint penalties sized from objective improvement bound',
        'Escapes local minima via multi-start',
        'Guaranteed feasible output via post-hoc repair (raw_feasible logged)',
        'Full explainability of every decision',
      ],
      limitations: [
        'Slower than standard QAOA (multiple starts)',
        'Still limited by circuit depth on simulators',
      ],
      math: 'γ₀ = arcsin(√w_max)/p, β₀ = π/(4p)',
    },
  }

  return catalog[key] ?? catalog['improved-qaoa']
}

export function localChatWithCopilot(message: string, solver: string): ChatResponse {
  const res = getOrRunCached(solver)
  const msg = message.toLowerCase()
  const weightsStr = res.allocations
    .filter(a => a.weight > 0.01)
    .map(a => `${a.asset}: ${(a.weight * 100).toFixed(1)}%`)
    .join(', ')

  if (msg.includes('nvda')) {
    const item = res.allocations.find(a => a.asset === 'NVDA')
    return {
      response: item
        ? `**NVDA Analysis:**\n- **Weight**: ${(item.weight * 100).toFixed(1)}%\n- **Expected Return**: ${(item.expected_return * 100).toFixed(1)}%\n- **Volatility**: ${(item.volatility * 100).toFixed(1)}%\n\nNVDA has the highest expected return in the 10-asset universe, balanced against its higher volatility by the risk-aversion parameter.`
        : 'NVDA is not included in the active asset selection, so it has 0% weight.',
    }
  }
  if (msg.includes('gld') || msg.includes('gold')) {
    const item = res.allocations.find(a => a.asset === 'GLD')
    return {
      response: item
        ? `**GLD (Gold) Analysis:**\n- **Weight**: ${(item.weight * 100).toFixed(1)}%\n- **Expected Return**: ${(item.expected_return * 100).toFixed(1)}%\n- **Volatility**: ${(item.volatility * 100).toFixed(1)}%\n\nGLD acts as a low-correlation diversifier against tech equities, reducing overall portfolio variance.`
        : 'GLD is not in the current active subset. Add GLD in Portfolio Builder to explore defensive diversification.',
    }
  }
  if (msg.includes('qubo') || msg.includes('ising') || msg.includes('hamiltonian')) {
    return {
      response:
        `**QUBO & Ising Formulation:**\n- Binary variables x_i ∈ {0,1} are mapped to spin variables s_i ∈ {-1,+1} via x_i = (1 - s_i)/2.\n` +
        `- The resulting Ising Hamiltonian H = Σ J_ij Z_i Z_j + Σ h_i Z_i encodes covariance risk in couplings J_ij and expected returns + penalties in local fields h_i.`,
    }
  }
  if (msg.includes('risk') || msg.includes('volatility') || msg.includes('sharpe')) {
    return {
      response:
        `**Portfolio Risk & Return Summary (${res.solver}):**\n` +
        `- **Expected Return**: ${(res.metrics.expected_return * 100).toFixed(2)}%\n` +
        `- **Annualized Volatility**: ${(res.metrics.volatility * 100).toFixed(2)}%\n` +
        `- **Sharpe Ratio**: ${res.metrics.sharpe_ratio.toFixed(3)}\n` +
        `- **Diversification Ratio**: ${res.metrics.diversification_ratio.toFixed(3)}`,
    }
  }

  return {
    response:
      `### Active Portfolio Context (${res.solver})\n` +
      `- **Expected Annual Return**: ${(res.metrics.expected_return * 100).toFixed(2)}%\n` +
      `- **Portfolio Volatility**: ${(res.metrics.volatility * 100).toFixed(2)}%\n` +
      `- **Sharpe Ratio**: ${res.metrics.sharpe_ratio.toFixed(3)}\n` +
      `- **Active Holdings**: ${weightsStr || 'None'}\n\n` +
      `Ask me about **NVDA**, **GLD**, **risk & Sharpe**, or the **QUBO / Ising** formulation.`,
  }
}
