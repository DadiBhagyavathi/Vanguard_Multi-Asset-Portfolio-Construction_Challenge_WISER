import { useEffect, useState } from 'react'
import {
  Box, Grid, Card, CardContent, Typography, Chip, CircularProgress,
  Alert, ToggleButton, ToggleButtonGroup,
} from '@mui/material'
import Plot from 'react-plotly.js'
import {
  getEfficientFrontier, getCorrelation, getPriceHistory,
  type EfficientFrontierResponse, type CorrelationResponse,
} from '../api/client'

const VALID_TICKERS = ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM', 'SPY', 'GLD', 'TLT', 'VNQ', 'USO']
const COLORS = ['#00d4ff', '#7c4dff', '#00e676', '#ffab40', '#ff5252',
                 '#f06292', '#4dd0e1', '#aed581', '#ffcc02', '#ff7043']

export default function Charts() {
  const [selected, setSelected] = useState<string[]>(['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'])
  const [period, setPeriod] = useState<'1m' | '3m' | '6m' | '1y' | '2y'>('1y')
  const [frontier, setFrontier] = useState<EfficientFrontierResponse | null>(null)
  const [corr, setCorr] = useState<CorrelationResponse | null>(null)
  const [priceData, setPriceData] = useState<{ dates: string[]; prices: Record<string, number[]> } | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const toggleAsset = (t: string) =>
    setSelected(prev => prev.includes(t) ? prev.filter(x => x !== t) : [...prev, t])

  useEffect(() => {
    if (selected.length < 2) return
    setLoading(true); setError('')
    Promise.all([
      getEfficientFrontier(selected, 30),
      getCorrelation(selected),
      getPriceHistory(selected, period),
    ])
      .then(([f, c, p]) => { setFrontier(f); setCorr(c); setPriceData(p) })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [selected, period])

  const plotBase = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { color: '#e2e8f0', size: 11 },
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>Charts & Analysis</Typography>
      <Typography variant="body1" color="text.secondary" mb={3}>
        Interactive charts for portfolio analysis.
      </Typography>

      {/* Asset selector */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Typography variant="subtitle2" gutterBottom>Select Assets</Typography>
          <Box display="flex" flexWrap="wrap" gap={1}>
            {VALID_TICKERS.map(t => (
              <Chip key={t} label={t} onClick={() => toggleAsset(t)}
                color={selected.includes(t) ? 'primary' : 'default'}
                variant={selected.includes(t) ? 'filled' : 'outlined'}
                sx={{ cursor: 'pointer' }} />
            ))}
          </Box>
        </CardContent>
      </Card>

      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
      {loading && <Box display="flex" justifyContent="center" my={4}><CircularProgress /></Box>}

      {!loading && (
        <Grid container spacing={3}>
          {/* Efficient Frontier */}
          {frontier && (
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Efficient Frontier</Typography>
                  <Plot
                    data={[
                      {
                        type: 'scatter',
                        mode: 'markers',
                        x: frontier.points.map(p => p.volatility * 100),
                        y: frontier.points.map(p => p.expected_return * 100),
                        marker: {
                          color: frontier.points.map(p => p.sharpe_ratio),
                          colorscale: 'Viridis',
                          size: 8,
                          colorbar: { title: 'Sharpe', thickness: 12 },
                        },
                        text: frontier.points.map(p => `Sharpe: ${p.sharpe_ratio.toFixed(3)}`),
                        hovertemplate: 'Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>%{text}<extra></extra>',
                      },
                    ]}
                    layout={{
                      ...plotBase,
                      xaxis: { title: 'Volatility (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      yaxis: { title: 'Expected Return (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      margin: { t: 10, b: 50, l: 60, r: 80 }, height: 320,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>
          )}

          {/* Correlation Heatmap */}
          {corr && (
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Correlation Heatmap</Typography>
                  <Plot
                    data={[{
                      type: 'heatmap',
                      z: corr.matrix,
                      x: corr.assets,
                      y: corr.assets,
                      colorscale: 'RdBu',
                      reversescale: true,
                      zmin: -1, zmax: 1,
                      text: corr.matrix.map(row => row.map(v => v.toFixed(2))),
                      texttemplate: '%{text}',
                      textfont: { size: 10 },
                    }]}
                    layout={{
                      ...plotBase,
                      margin: { t: 10, b: 60, l: 60, r: 10 }, height: 320,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>
          )}

          {/* Price History */}
          {priceData && (
            <Grid item xs={12}>
              <Card>
                <CardContent>
                  <Box display="flex" justifyContent="space-between" alignItems="center" mb={1}>
                    <Typography variant="h6">Price History (Normalized)</Typography>
                    <ToggleButtonGroup value={period} exclusive size="small"
                      onChange={(_, v) => v && setPeriod(v)}>
                      {(['1m', '3m', '6m', '1y', '2y'] as const).map(p => (
                        <ToggleButton key={p} value={p}>{p.toUpperCase()}</ToggleButton>
                      ))}
                    </ToggleButtonGroup>
                  </Box>
                  <Plot
                    data={Object.entries(priceData.prices).map(([ticker, prices], i) => {
                      const base = prices[0] || 1
                      return {
                        type: 'scatter' as const,
                        mode: 'lines' as const,
                        name: ticker,
                        x: priceData.dates,
                        y: prices.map(p => ((p - base) / base) * 100),
                        line: { color: COLORS[i % COLORS.length], width: 2 },
                      }
                    })}
                    layout={{
                      ...plotBase,
                      xaxis: { gridcolor: 'rgba(255,255,255,0.08)' },
                      yaxis: { title: 'Return (%)', gridcolor: 'rgba(255,255,255,0.08)', zeroline: true, zerolinecolor: 'rgba(255,255,255,0.3)' },
                      legend: { orientation: 'h', y: -0.2 },
                      margin: { t: 10, b: 80, l: 60, r: 10 }, height: 340,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>
          )}

          {/* Risk vs Return scatter for individual assets */}
          {frontier && (
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Asset Risk vs Return</Typography>
                  <Plot
                    data={[{
                      type: 'scatter',
                      mode: 'markers+text',
                      x: selected.map((_, i) => {
                        const pt = frontier.points[Math.floor(frontier.points.length / 2)]
                        return pt ? Object.values(pt.weights)[i] * 100 : 0
                      }),
                      y: frontier.points.length > 0
                        ? selected.map((t, i) => {
                            const pt = frontier.points[frontier.points.length - 1]
                            return pt ? (pt.expected_return * 100) : 0
                          })
                        : [],
                      text: selected,
                      textposition: 'top center',
                      marker: { size: 14, color: COLORS.slice(0, selected.length) },
                    }]}
                    layout={{
                      ...plotBase,
                      xaxis: { title: 'Weight at Max Sharpe (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      yaxis: { title: 'Expected Return (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      showlegend: false,
                      margin: { t: 10, b: 50, l: 60, r: 10 }, height: 300,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>
          )}
        </Grid>
      )}
    </Box>
  )
}
