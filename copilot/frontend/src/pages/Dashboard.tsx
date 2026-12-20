import { useEffect, useState } from 'react'
import {
  Box, Grid, Card, CardContent, Typography, Chip, CircularProgress,
  Table, TableBody, TableCell, TableHead, TableRow, Alert,
} from '@mui/material'
import TrendingUpIcon from '@mui/icons-material/TrendingUp'
import MemoryIcon from '@mui/icons-material/Memory'
import AccountBalanceIcon from '@mui/icons-material/AccountBalance'
import SpeedIcon from '@mui/icons-material/Speed'
import Plot from 'react-plotly.js'
import { getMarketData, getPriceHistory, type MarketDataResponse } from '../api/client'

const COLORS = ['#00d4ff', '#7c4dff', '#00e676', '#ffab40', '#ff5252',
                 '#f06292', '#4dd0e1', '#aed581', '#ffcc02', '#ff7043']

export default function Dashboard() {
  const [market, setMarket] = useState<MarketDataResponse | null>(null)
  const [priceData, setPriceData] = useState<{ dates: string[]; prices: Record<string, number[]> } | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    Promise.all([
      getMarketData(),
      getPriceHistory(['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'], '1y'),
    ])
      .then(([m, p]) => { setMarket(m); setPriceData(p) })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <Box display="flex" justifyContent="center" mt={8}><CircularProgress /></Box>
  if (error) return <Alert severity="error" sx={{ m: 3 }}>{error}</Alert>
  if (!market) return null

  const tickers = market.tickers
  const bestSharpe = tickers.reduce((best, t) =>
    market.sharpe_ratios[t] > market.sharpe_ratios[best] ? t : best, tickers[0])

  const statCards = [
    { label: 'Assets Available', value: tickers.length, icon: <AccountBalanceIcon />, color: '#00d4ff' },
    { label: 'Best Sharpe Asset', value: bestSharpe, icon: <TrendingUpIcon />, color: '#00e676' },
    { label: 'Solvers Available', value: 3, icon: <MemoryIcon />, color: '#7c4dff' },
    { label: 'Avg Expected Return', value: (Object.values(market.expected_returns).reduce((a, b) => a + b, 0) / tickers.length * 100).toFixed(1) + '%', icon: <SpeedIcon />, color: '#ffab40' },
  ]

  // Normalized price chart
  const priceTraces = priceData
    ? Object.entries(priceData.prices).map(([ticker, prices], i) => {
        const base = prices[0] || 1
        return {
          x: priceData.dates,
          y: prices.map(p => ((p - base) / base) * 100),
          name: ticker,
          type: 'scatter' as const,
          mode: 'lines' as const,
          line: { color: COLORS[i % COLORS.length], width: 2 },
        }
      })
    : []

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Portfolio Co-Pilot Dashboard
      </Typography>
      <Typography variant="body1" color="text.secondary" mb={3}>
        WISER × Vanguard Quantum Portfolio Optimization — Integrating Classical MVO, QAOA, and Improved Hybrid QAOA
      </Typography>

      {/* Stat cards */}
      <Grid container spacing={2} mb={3}>
        {statCards.map(card => (
          <Grid item xs={12} sm={6} md={3} key={card.label}>
            <Card>
              <CardContent sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                <Box sx={{ color: card.color, fontSize: 40 }}>{card.icon}</Box>
                <Box>
                  <Typography variant="h5" sx={{ color: card.color, fontWeight: 700 }}>
                    {card.value}
                  </Typography>
                  <Typography variant="body2" color="text.secondary">{card.label}</Typography>
                </Box>
              </CardContent>
            </Card>
          </Grid>
        ))}
      </Grid>

      <Grid container spacing={3}>
        {/* Price chart */}
        <Grid item xs={12} md={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>Normalized Price Performance (1Y)</Typography>
              <Plot
                data={priceTraces}
                layout={{
                  paper_bgcolor: 'transparent',
                  plot_bgcolor: 'transparent',
                  font: { color: '#e2e8f0', size: 11 },
                  xaxis: { gridcolor: 'rgba(255,255,255,0.08)', showgrid: true },
                  yaxis: { gridcolor: 'rgba(255,255,255,0.08)', showgrid: true, title: 'Return (%)' },
                  legend: { orientation: 'h', y: -0.2 },
                  margin: { t: 10, b: 60, l: 50, r: 10 },
                  height: 320,
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: '100%' }}
              />
            </CardContent>
          </Card>
        </Grid>

        {/* Market summary table */}
        <Grid item xs={12} md={4}>
          <Card sx={{ height: '100%' }}>
            <CardContent>
              <Typography variant="h6" gutterBottom>Market Summary</Typography>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Ticker</TableCell>
                    <TableCell align="right">Return</TableCell>
                    <TableCell align="right">Sharpe</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {tickers.map(t => (
                    <TableRow key={t} hover>
                      <TableCell>
                        <Chip label={t} size="small" sx={{ bgcolor: 'rgba(0,212,255,0.15)', color: '#00d4ff' }} />
                      </TableCell>
                      <TableCell align="right" sx={{ color: market.expected_returns[t] > 0 ? '#00e676' : '#ff5252' }}>
                        {(market.expected_returns[t] * 100).toFixed(1)}%
                      </TableCell>
                      <TableCell align="right">
                        {market.sharpe_ratios[t].toFixed(2)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </Grid>

        {/* Project overview */}
        <Grid item xs={12}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>About This Project</Typography>
              <Grid container spacing={2}>
                {[
                  { title: 'Classical MVO', desc: 'Markowitz mean-variance optimization via CVXPY. Globally optimal, millisecond runtime.', color: '#00d4ff' },
                  { title: 'QAOA', desc: 'Quantum Approximate Optimization Algorithm. Encodes portfolio as QUBO → Ising → variational circuit.', color: '#7c4dff' },
                  { title: 'Improved Hybrid QAOA', desc: 'Enhanced QAOA with heuristic starting angles, adaptive penalties, multi-start, and portfolio repair.', color: '#00e676' },
                ].map(item => (
                  <Grid item xs={12} md={4} key={item.title}>
                    <Box sx={{ p: 2, borderRadius: 2, border: `1px solid ${item.color}40`, bgcolor: `${item.color}08` }}>
                      <Typography variant="subtitle1" sx={{ color: item.color, fontWeight: 700 }} gutterBottom>
                        {item.title}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">{item.desc}</Typography>
                    </Box>
                  </Grid>
                ))}
              </Grid>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  )
}
