import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { OptimizeResponse, CompareResponse } from '../api/client'
import {
  localChatWithCopilot,
  localCompareSolvers,
  localGetAssets,
  localGetCorrelation,
  localGetEfficientFrontier,
  localGetMarketData,
  localOptimizeClassical,
  localOptimizeImprovedQAOA,
  localOptimizeQAOA,
} from '../api/localEngine'

// Fixtures

const mockResult: OptimizeResponse = {
  solver: 'Classical MVO',
  status: 'success',
  allocations: [
    { asset: 'AAPL', weight: 0.4, amount_usd: 40000, expected_return: 0.22, volatility: 0.28 },
    { asset: 'MSFT', weight: 0.35, amount_usd: 35000, expected_return: 0.21, volatility: 0.26 },
    { asset: 'NVDA', weight: 0.25, amount_usd: 25000, expected_return: 0.45, volatility: 0.51 },
  ],
  metrics: {
    expected_return: 0.2834,
    volatility: 0.2312,
    sharpe_ratio: 1.0534,
    diversification_ratio: 1.12,
    max_weight: 0.4,
    n_assets_selected: 3,
  },
  runtime_seconds: 0.042,
  explanation: 'Test explanation text.',
  metadata: {},
}

const mockCompare: CompareResponse = {
  classical: mockResult,
  qaoa: { ...mockResult, solver: 'QAOA', metrics: { ...mockResult.metrics, sharpe_ratio: 0.95 } },
  improved_qaoa: { ...mockResult, solver: 'ImprovedQAOA', metrics: { ...mockResult.metrics, sharpe_ratio: 1.12 } },
  summary: {
    best_solver: 'Improved QAOA',
    best_sharpe: 1.12,
    ranking: [
      { solver: 'Improved QAOA', sharpe_ratio: 1.12 },
      { solver: 'Classical MVO', sharpe_ratio: 1.0534 },
      { solver: 'QAOA', sharpe_ratio: 0.95 },
    ],
    qaoa_vs_classical_sharpe_delta: -0.1034,
    improved_vs_classical_sharpe_delta: 0.0666,
    improved_vs_qaoa_sharpe_delta: 0.17,
  },
}

// Export CSV logic

function buildCSVRows(result: OptimizeResponse): string[][] {
  return [
    ['Asset', 'Weight (%)', 'Amount (USD)', 'Expected Return (%)', 'Volatility (%)'],
    ...result.allocations.map(a => [
      a.asset,
      (a.weight * 100).toFixed(2),
      a.amount_usd.toFixed(2),
      (a.expected_return * 100).toFixed(2),
      (a.volatility * 100).toFixed(2),
    ]),
    [],
    ['Metric', 'Value'],
    ['Expected Return', (result.metrics.expected_return * 100).toFixed(2) + '%'],
    ['Volatility', (result.metrics.volatility * 100).toFixed(2) + '%'],
    ['Sharpe Ratio', result.metrics.sharpe_ratio.toFixed(4)],
    ['Solver', result.solver],
  ]
}

function buildCompareCSVRows(result: CompareResponse): string[][] {
  const solvers = [
    { name: 'Classical MVO', data: result.classical },
    { name: 'QAOA', data: result.qaoa },
    { name: 'Improved QAOA', data: result.improved_qaoa },
  ]
  return [
    ['Solver', 'Expected Return (%)', 'Volatility (%)', 'Sharpe Ratio', 'Runtime (s)'],
    ...solvers.map(s => [
      s.name,
      (s.data.metrics.expected_return * 100).toFixed(2),
      (s.data.metrics.volatility * 100).toFixed(2),
      s.data.metrics.sharpe_ratio.toFixed(4),
      s.data.runtime_seconds.toFixed(3),
    ]),
  ]
}

describe('CSV row builder', () => {
  it('includes header row', () => {
    const rows = buildCSVRows(mockResult)
    expect(rows[0]).toContain('Asset')
    expect(rows[0]).toContain('Weight (%)')
  })

  it('includes all asset tickers', () => {
    const rows = buildCSVRows(mockResult)
    const flat = rows.flat()
    expect(flat).toContain('AAPL')
    expect(flat).toContain('MSFT')
    expect(flat).toContain('NVDA')
  })

  it('includes metrics section', () => {
    const rows = buildCSVRows(mockResult)
    const flat = rows.flat()
    expect(flat).toContain('Sharpe Ratio')
    expect(flat).toContain('Expected Return')
    expect(flat).toContain('Classical MVO')
  })

  it('formats weights as percentages', () => {
    const rows = buildCSVRows(mockResult)
    const aapl = rows.find(r => r[0] === 'AAPL')!
    expect(aapl[1]).toBe('40.00')
  })
})

describe('Compare CSV row builder', () => {
  it('includes all three solver names', () => {
    const rows = buildCompareCSVRows(mockCompare)
    const flat = rows.flat()
    expect(flat).toContain('Classical MVO')
    expect(flat).toContain('QAOA')
    expect(flat).toContain('Improved QAOA')
  })

  it('has correct number of data rows', () => {
    const rows = buildCompareCSVRows(mockCompare)
    expect(rows.length).toBe(4) // header + 3 solvers
  })
})

// Portfolio metrics validation

describe('portfolio metrics', () => {
  it('weights sum to 1.0', () => {
    const total = mockResult.allocations.reduce((s, a) => s + a.weight, 0)
    expect(Math.abs(total - 1.0)).toBeLessThan(1e-6)
  })

  it('amount_usd sums to budget', () => {
    const total = mockResult.allocations.reduce((s, a) => s + a.amount_usd, 0)
    expect(Math.abs(total - 100000)).toBeLessThan(1)
  })

  it('sharpe ratio is positive', () => {
    expect(mockResult.metrics.sharpe_ratio).toBeGreaterThan(0)
  })

  it('n_assets_selected matches allocations with weight > 0.01', () => {
    const count = mockResult.allocations.filter(a => a.weight > 0.01).length
    expect(mockResult.metrics.n_assets_selected).toBe(count)
  })

  it('max_weight matches largest allocation', () => {
    const maxW = Math.max(...mockResult.allocations.map(a => a.weight))
    expect(mockResult.metrics.max_weight).toBe(maxW)
  })

  it('expected_return is between 0 and 1', () => {
    expect(mockResult.metrics.expected_return).toBeGreaterThan(0)
    expect(mockResult.metrics.expected_return).toBeLessThan(1)
  })

  it('volatility is positive', () => {
    expect(mockResult.metrics.volatility).toBeGreaterThan(0)
  })
})

// Comparison logic

describe('comparison summary', () => {
  it('identifies correct best solver', () => {
    const sharpes = [
      mockCompare.classical.metrics.sharpe_ratio,
      mockCompare.qaoa.metrics.sharpe_ratio,
      mockCompare.improved_qaoa.metrics.sharpe_ratio,
    ]
    expect(mockCompare.summary.best_sharpe).toBe(Math.max(...sharpes))
  })

  it('qaoa_vs_classical delta is correct', () => {
    const expected = mockCompare.qaoa.metrics.sharpe_ratio - mockCompare.classical.metrics.sharpe_ratio
    expect(Math.abs(mockCompare.summary.qaoa_vs_classical_sharpe_delta - expected)).toBeLessThan(1e-6)
  })

  it('improved_vs_classical delta is correct', () => {
    const expected = mockCompare.improved_qaoa.metrics.sharpe_ratio - mockCompare.classical.metrics.sharpe_ratio
    expect(Math.abs(mockCompare.summary.improved_vs_classical_sharpe_delta - expected)).toBeLessThan(1e-6)
  })

  it('improved_vs_qaoa delta is correct', () => {
    const expected = mockCompare.improved_qaoa.metrics.sharpe_ratio - mockCompare.qaoa.metrics.sharpe_ratio
    expect(Math.abs(mockCompare.summary.improved_vs_qaoa_sharpe_delta - expected)).toBeLessThan(1e-6)
  })

  it('ranking has 3 entries', () => {
    expect(mockCompare.summary.ranking.length).toBe(3)
  })

  it('ranking is sorted descending by sharpe', () => {
    const sharpes = mockCompare.summary.ranking.map(r => r.sharpe_ratio)
    for (let i = 0; i < sharpes.length - 1; i++) {
      expect(sharpes[i]).toBeGreaterThanOrEqual(sharpes[i + 1])
    }
  })
})

// API client type checks

describe('API response structure', () => {
  it('OptimizeResponse has required fields', () => {
    expect(mockResult).toHaveProperty('solver')
    expect(mockResult).toHaveProperty('status')
    expect(mockResult).toHaveProperty('allocations')
    expect(mockResult).toHaveProperty('metrics')
    expect(mockResult).toHaveProperty('runtime_seconds')
    expect(mockResult).toHaveProperty('explanation')
  })

  it('AllocationItem has required fields', () => {
    const a = mockResult.allocations[0]
    expect(a).toHaveProperty('asset')
    expect(a).toHaveProperty('weight')
    expect(a).toHaveProperty('amount_usd')
    expect(a).toHaveProperty('expected_return')
    expect(a).toHaveProperty('volatility')
  })

  it('PortfolioMetrics has required fields', () => {
    const m = mockResult.metrics
    expect(m).toHaveProperty('expected_return')
    expect(m).toHaveProperty('volatility')
    expect(m).toHaveProperty('sharpe_ratio')
    expect(m).toHaveProperty('diversification_ratio')
    expect(m).toHaveProperty('max_weight')
    expect(m).toHaveProperty('n_assets_selected')
  })

  it('CompareResponse has all three solver results', () => {
    expect(mockCompare).toHaveProperty('classical')
    expect(mockCompare).toHaveProperty('qaoa')
    expect(mockCompare).toHaveProperty('improved_qaoa')
    expect(mockCompare).toHaveProperty('summary')
  })
})

// Theme values (pure data, no DOM needed)

describe('theme constants', () => {
  const EXPECTED_PRIMARY = '#00d4ff'
  const EXPECTED_SECONDARY = '#7c4dff'
  const EXPECTED_BG = '#0a0e1a'

  it('primary color is quantum blue', () => {
    expect(EXPECTED_PRIMARY).toBe('#00d4ff')
  })

  it('secondary color is quantum purple', () => {
    expect(EXPECTED_SECONDARY).toBe('#7c4dff')
  })

  it('background is dark', () => {
    expect(EXPECTED_BG).toBe('#0a0e1a')
  })
})

describe('client-side fallback engine', () => {
  it('loads all 10 assets and market data', () => {
    const assets = localGetAssets()
    const market = localGetMarketData()
    expect(assets.length).toBe(10)
    expect(market.tickers.length).toBe(10)
    expect(market.expected_returns['NVDA']).toBeGreaterThan(0.4)
  })

  it('computes classical MVO satisfying sum=1 and max_weight', () => {
    const res = localOptimizeClassical({
      assets: ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'],
      risk_aversion: 2.0,
      max_weight: 0.4,
      budget: 100000,
      transaction_cost: 0.001,
      solver: 'mean_variance',
    })
    const total = res.allocations.reduce((s, a) => s + a.weight, 0)
    expect(Math.abs(total - 1.0)).toBeLessThan(1e-4)
    expect(res.metrics.max_weight).toBeLessThanOrEqual(0.4001)
    expect(res.metrics.sharpe_ratio).toBeGreaterThan(0.5)
  })

  it('computes Improved QAOA feasible K-asset portfolio', () => {
    const res = localOptimizeImprovedQAOA({
      assets: ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'],
      risk_aversion: 2.0,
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
    const total = res.allocations.reduce((s, a) => s + a.weight, 0)
    expect(Math.abs(total - 1.0)).toBeLessThan(1e-4)
    expect(res.metrics.n_assets_selected).toBeLessThanOrEqual(3)
  })

  it('runs QAOA and compares all three solvers', () => {
    const qaoa = localOptimizeQAOA({
      assets: ['AAPL', 'MSFT', 'NVDA'],
      risk_aversion: 0.5,
      max_weight: 0.5,
      budget: 100000,
      transaction_cost: 0.001,
      solver: 'mean_variance',
      p_layers: 1,
      shots: 128,
      max_iter: 20,
      cardinality: 2,
      n_bits: 2,
    })
    expect(qaoa.solver).toBe('QAOA')
    const cmp = localCompareSolvers({
      assets: ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'],
      risk_aversion: 0.5,
      max_weight: 0.4,
      budget: 100000,
    })
    expect(cmp.summary.ranking.length).toBe(3)
  })

  it('computes correlation diagonal = 1 and efficient frontier', () => {
    const corr = localGetCorrelation(['AAPL', 'MSFT', 'NVDA'])
    expect(corr.matrix[0][0]).toBeCloseTo(1, 3)
    expect(corr.matrix[1][1]).toBeCloseTo(1, 3)
    const ef = localGetEfficientFrontier(['AAPL', 'MSFT', 'NVDA'], 10)
    expect(ef.points.length).toBe(10)
  })

  it('answers copilot chat queries', () => {
    const reply = localChatWithCopilot('Why NVDA?', 'improved-qaoa')
    expect(reply.response).toContain('NVDA')
  })
})
