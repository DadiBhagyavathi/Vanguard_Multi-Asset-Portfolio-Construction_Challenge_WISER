import axios from 'axios'
import {
  localChatWithCopilot,
  localCompareSolvers,
  localGetAssets,
  localGetCorrelation,
  localGetEfficientFrontier,
  localGetExplanation,
  localGetMarketData,
  localGetPriceHistory,
  localOptimizeClassical,
  localOptimizeImprovedQAOA,
  localOptimizeQAOA,
} from './localEngine'

const api = axios.create({ baseURL: '/api/v1', timeout: 300_000 })
const USE_STATIC_ONLY = import.meta.env.VITE_STATIC_DEMO === 'true'

async function withFallback<T>(remote: () => Promise<T>, fallback: () => T): Promise<T> {
  if (USE_STATIC_ONLY) {
    return fallback()
  }
  try {
    return await remote()
  } catch (err: any) {
    const status = err?.response?.status
    if (!err?.response || status === 404 || status >= 502) {
      return fallback()
    }
    throw err
  }
}

export interface AssetInfo {
  ticker: string
  name: string
  asset_class: string
  sector: string
  exchange: string
}

export interface AllocationItem {
  asset: string
  weight: number
  amount_usd: number
  expected_return: number
  volatility: number
}

export interface PortfolioMetrics {
  expected_return: number
  volatility: number
  sharpe_ratio: number
  diversification_ratio: number
  max_weight: number
  n_assets_selected: number
}

export interface OptimizeResponse {
  solver: string
  status: string
  allocations: AllocationItem[]
  metrics: PortfolioMetrics
  runtime_seconds: number
  explanation: string
  metadata: Record<string, unknown>
}

export interface CompareResponse {
  classical: OptimizeResponse
  qaoa: OptimizeResponse
  improved_qaoa: OptimizeResponse
  summary: {
    best_solver: string
    best_sharpe: number
    ranking: { solver: string; sharpe_ratio: number }[]
    qaoa_vs_classical_sharpe_delta: number
    improved_vs_classical_sharpe_delta: number
    improved_vs_qaoa_sharpe_delta: number
  }
}

export interface EfficientFrontierPoint {
  risk_aversion: number
  expected_return: number
  volatility: number
  sharpe_ratio: number
  weights: Record<string, number>
}

export interface EfficientFrontierResponse {
  points: EfficientFrontierPoint[]
  assets: string[]
}

export interface CorrelationResponse {
  assets: string[]
  matrix: number[][]
}

export interface MarketDataResponse {
  tickers: string[]
  expected_returns: Record<string, number>
  volatilities: Record<string, number>
  sharpe_ratios: Record<string, number>
}

export interface PriceHistoryResponse {
  dates: string[]
  prices: Record<string, number[]>
}

export interface ClassicalRequest {
  assets: string[]
  risk_aversion: number
  max_weight: number
  budget: number
  transaction_cost: number
  solver: string
}

export interface QAOARequest extends ClassicalRequest {
  p_layers: number
  shots: number
  max_iter: number
  cardinality: number
  n_bits: number
}

export interface ImprovedQAOARequest extends QAOARequest {
  n_starts: number
  use_warm_start: boolean
  use_adaptive_penalties: boolean
  use_repair: boolean
}

export interface CompareRequest {
  assets: string[]
  risk_aversion: number
  max_weight: number
  budget: number
}

export const getAssets = () =>
  withFallback(
    () => api.get<{ assets: AssetInfo[] }>('/assets').then(r => r.data.assets),
    () => localGetAssets(),
  )

export const getMarketData = () =>
  withFallback(
    () => api.get<MarketDataResponse>('/market-data').then(r => r.data),
    () => localGetMarketData(),
  )

export const getPriceHistory = (assets: string[], period = '1y') =>
  withFallback(
    () => api.get<PriceHistoryResponse>('/price-history', {
      params: { assets: assets.join(','), period },
    }).then(r => r.data),
    () => localGetPriceHistory(assets, period),
  )

export const getCorrelation = (assets: string[]) =>
  withFallback(
    () => api.get<CorrelationResponse>('/correlation', {
      params: { assets: assets.join(',') },
    }).then(r => r.data),
    () => localGetCorrelation(assets),
  )

export const getEfficientFrontier = (assets: string[], n_points = 25) =>
  withFallback(
    () => api.get<EfficientFrontierResponse>('/efficient-frontier', {
      params: { assets: assets.join(','), n_points },
    }).then(r => r.data),
    () => localGetEfficientFrontier(assets, n_points),
  )

export const optimizeClassical = (req: ClassicalRequest) =>
  withFallback(
    () => api.post<OptimizeResponse>('/optimize/classical', req).then(r => r.data),
    () => localOptimizeClassical(req),
  )

export const optimizeQAOA = (req: QAOARequest) =>
  withFallback(
    () => api.post<OptimizeResponse>('/optimize/qaoa', req).then(r => r.data),
    () => localOptimizeQAOA(req),
  )

export const optimizeImprovedQAOA = (req: ImprovedQAOARequest) =>
  withFallback(
    () => api.post<OptimizeResponse>('/optimize/improved-qaoa', req).then(r => r.data),
    () => localOptimizeImprovedQAOA(req),
  )

export const compareSolvers = (req: CompareRequest) =>
  withFallback(
    () => api.post<CompareResponse>('/compare', req).then(r => r.data),
    () => localCompareSolvers(req),
  )

export const getExplanation = (solver: string) =>
  withFallback(
    () => api.get<Record<string, unknown>>(`/explain/${solver}`).then(r => r.data),
    () => localGetExplanation(solver),
  )

export interface ChatResponse {
  response: string
}

export const chatWithCopilot = (message: string, solver: string) =>
  withFallback(
    () => api.post<ChatResponse>('/chat', { message, solver }).then(r => r.data),
    () => localChatWithCopilot(message, solver),
  )
