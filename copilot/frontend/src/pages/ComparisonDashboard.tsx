import { useState } from 'react'
import {
  Box, Grid, Card, CardContent, Typography, Button, CircularProgress,
  Alert, Chip, Table, TableBody, TableCell, TableHead, TableRow,
  Slider, TextField, ToggleButton, ToggleButtonGroup,
} from '@mui/material'
import CompareArrowsIcon from '@mui/icons-material/CompareArrows'
import EmojiEventsIcon from '@mui/icons-material/EmojiEvents'
import Plot from 'react-plotly.js'
import { compareSolvers, type CompareResponse } from '../api/client'
import { exportCompareCSV } from '../utils/export'

const VALID_TICKERS = ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM', 'SPY', 'GLD', 'TLT', 'VNQ', 'USO']
const SOLVER_COLORS = { 'Classical MVO': '#00d4ff', 'QAOA': '#7c4dff', 'Improved QAOA': '#00e676' }

export default function ComparisonDashboard() {
  const [selected, setSelected] = useState<string[]>(['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'])
  const [riskAversion, setRiskAversion] = useState(0.5)
  const [maxWeight, setMaxWeight] = useState(0.40)
  const [budget, setBudget] = useState(100000)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<CompareResponse | null>(null)
  const [error, setError] = useState('')

  const toggleAsset = (t: string) =>
    setSelected(prev => prev.includes(t) ? prev.filter(x => x !== t) : [...prev, t])

  const handleCompare = async () => {
    if (selected.length < 2) { setError('Select at least 2 assets.'); return }
    setError(''); setLoading(true); setResult(null)
    try {
      const res = await compareSolvers({ assets: selected, risk_aversion: riskAversion, max_weight: maxWeight, budget })
      setResult(res)
    } catch (e: any) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }

  const solvers = result
    ? [
        { name: 'Classical MVO', data: result.classical },
        { name: 'QAOA', data: result.qaoa },
        { name: 'Improved QAOA', data: result.improved_qaoa },
      ]
    : []

  const metrics = ['expected_return', 'volatility', 'sharpe_ratio', 'diversification_ratio'] as const
  const metricLabels: Record<string, string> = {
    expected_return: 'Expected Return',
    volatility: 'Volatility',
    sharpe_ratio: 'Sharpe Ratio',
    diversification_ratio: 'Diversification',
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>Comparison Dashboard</Typography>
      <Typography variant="body1" color="text.secondary" mb={3}>
        Run all three solvers simultaneously and compare results.
      </Typography>

      {/* Config */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Grid container spacing={3} alignItems="center">
            <Grid item xs={12} md={5}>
              <Typography variant="subtitle2" gutterBottom>Asset Universe</Typography>
              <Box display="flex" flexWrap="wrap" gap={1}>
                {VALID_TICKERS.map(t => (
                  <Chip key={t} label={t} onClick={() => toggleAsset(t)}
                    color={selected.includes(t) ? 'primary' : 'default'}
                    variant={selected.includes(t) ? 'filled' : 'outlined'}
                    sx={{ cursor: 'pointer' }} />
                ))}
              </Box>
            </Grid>
            <Grid item xs={12} md={3}>
              <Typography variant="body2" gutterBottom>Risk Aversion: <strong>{riskAversion}</strong></Typography>
              <Slider value={riskAversion} min={0.01} max={5} step={0.01}
                onChange={(_, v) => setRiskAversion(v as number)} />
              <Typography variant="body2" gutterBottom mt={1}>Max Weight: <strong>{(maxWeight * 100).toFixed(0)}%</strong></Typography>
              <Slider value={maxWeight} min={0.05} max={1} step={0.05}
                onChange={(_, v) => setMaxWeight(v as number)} />
            </Grid>
            <Grid item xs={12} md={2}>
              <TextField label="Budget (USD)" type="number" value={budget}
                onChange={e => setBudget(Number(e.target.value))}
                fullWidth size="small" inputProps={{ min: 1000 }} />
            </Grid>
            <Grid item xs={12} md={2}>
              {error && <Alert severity="error" sx={{ mb: 1 }}>{error}</Alert>}
              <Button variant="contained" fullWidth size="large"
                startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <CompareArrowsIcon />}
                onClick={handleCompare} disabled={loading || selected.length < 2}>
                {loading ? 'Running…' : 'Compare All'}
              </Button>
              {result && (
                <Button variant="outlined" fullWidth size="small" sx={{ mt: 1 }}
                  onClick={() => exportCompareCSV(result)}>
                  Export CSV
                </Button>
              )}
            </Grid>
          </Grid>
        </CardContent>
      </Card>

      {result && (
        <>
          {/* Winner banner */}
          <Card sx={{ mb: 3, border: '1px solid #00e676', bgcolor: 'rgba(0,230,118,0.05)' }}>
            <CardContent sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
              <EmojiEventsIcon sx={{ color: '#ffab40', fontSize: 40 }} />
              <Box>
                <Typography variant="h6">Best Solver: <strong style={{ color: '#00e676' }}>{result.summary.best_solver}</strong></Typography>
                <Typography variant="body2" color="text.secondary">
                  Sharpe Ratio: {result.summary.best_sharpe.toFixed(4)} |
                  Improved vs Classical: {result.summary.improved_vs_classical_sharpe_delta > 0 ? '+' : ''}{result.summary.improved_vs_classical_sharpe_delta.toFixed(4)} |
                  Improved vs QAOA: {result.summary.improved_vs_qaoa_sharpe_delta > 0 ? '+' : ''}{result.summary.improved_vs_qaoa_sharpe_delta.toFixed(4)}
                </Typography>
              </Box>
            </CardContent>
          </Card>

          {/* Metrics comparison table */}
          <Card sx={{ mb: 3 }}>
            <CardContent>
              <Typography variant="h6" gutterBottom>Metrics Comparison</Typography>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Metric</TableCell>
                    {solvers.map(s => (
                      <TableCell key={s.name} align="center">
                        <Chip label={s.name} size="small"
                          sx={{ bgcolor: `${(SOLVER_COLORS as any)[s.name]}22`, color: (SOLVER_COLORS as any)[s.name] }} />
                      </TableCell>
                    ))}
                  </TableRow>
                </TableHead>
                <TableBody>
                  {metrics.map(metric => {
                    const vals = solvers.map(s => s.data.metrics[metric])
                    const best = metric === 'volatility' ? Math.min(...vals) : Math.max(...vals)
                    return (
                      <TableRow key={metric} hover>
                        <TableCell>{metricLabels[metric]}</TableCell>
                        {solvers.map((s, i) => {
                          const val = s.data.metrics[metric]
                          const isBest = val === best
                          const display = metric === 'expected_return' || metric === 'volatility'
                            ? `${(val * 100).toFixed(2)}%`
                            : val.toFixed(4)
                          return (
                            <TableCell key={s.name} align="center"
                              sx={{ color: isBest ? '#00e676' : 'text.primary', fontWeight: isBest ? 700 : 400 }}>
                              {display} {isBest && '★'}
                            </TableCell>
                          )
                        })}
                      </TableRow>
                    )
                  })}
                  <TableRow hover>
                    <TableCell>Runtime (s)</TableCell>
                    {solvers.map(s => (
                      <TableCell key={s.name} align="center">{s.data.runtime_seconds.toFixed(3)}</TableCell>
                    ))}
                  </TableRow>
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          {/* Charts */}
          <Grid container spacing={3}>
            {/* Bar chart: Sharpe comparison */}
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Sharpe Ratio Comparison</Typography>
                  <Plot
                    data={[{
                      type: 'bar',
                      x: solvers.map(s => s.name),
                      y: solvers.map(s => s.data.metrics.sharpe_ratio),
                      marker: { color: solvers.map(s => (SOLVER_COLORS as any)[s.name]) },
                      text: solvers.map(s => s.data.metrics.sharpe_ratio.toFixed(4)),
                      textposition: 'outside',
                    }]}
                    layout={{
                      paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
                      font: { color: '#e2e8f0', size: 11 },
                      yaxis: { title: 'Sharpe Ratio', gridcolor: 'rgba(255,255,255,0.08)' },
                      margin: { t: 10, b: 40, l: 50, r: 10 }, height: 280,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>

            {/* Risk vs Return scatter */}
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Risk vs Return</Typography>
                  <Plot
                    data={solvers.map(s => ({
                      type: 'scatter' as const,
                      mode: 'markers+text' as const,
                      x: [s.data.metrics.volatility * 100],
                      y: [s.data.metrics.expected_return * 100],
                      name: s.name,
                      text: [s.name],
                      textposition: 'top center' as const,
                      marker: { size: 16, color: (SOLVER_COLORS as any)[s.name] },
                    }))}
                    layout={{
                      paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
                      font: { color: '#e2e8f0', size: 11 },
                      xaxis: { title: 'Volatility (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      yaxis: { title: 'Expected Return (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      showlegend: false,
                      margin: { t: 10, b: 50, l: 60, r: 10 }, height: 280,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>

            {/* Allocation comparison */}
            <Grid item xs={12}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Allocation Comparison</Typography>
                  <Plot
                    data={solvers.map(s => ({
                      type: 'bar' as const,
                      name: s.name,
                      x: s.data.allocations.map(a => a.asset),
                      y: s.data.allocations.map(a => a.weight * 100),
                      marker: { color: (SOLVER_COLORS as any)[s.name] },
                    }))}
                    layout={{
                      barmode: 'group' as const,
                      paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
                      font: { color: '#e2e8f0', size: 11 },
                      yaxis: { title: 'Weight (%)', gridcolor: 'rgba(255,255,255,0.08)' },
                      xaxis: { gridcolor: 'rgba(255,255,255,0.08)' },
                      legend: { orientation: 'h', y: -0.2 },
                      margin: { t: 10, b: 80, l: 50, r: 10 }, height: 300,
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%' }}
                  />
                </CardContent>
              </Card>
            </Grid>
          </Grid>
        </>
      )}
    </Box>
  )
}
