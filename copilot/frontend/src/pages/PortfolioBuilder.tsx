import { useEffect, useState } from 'react'
import {
  Box, Grid, Card, CardContent, Typography, Button, Slider, TextField,
  Checkbox, FormControlLabel, Chip, CircularProgress, Alert, Divider,
  ToggleButton, ToggleButtonGroup, Tooltip, Switch, FormGroup,
} from '@mui/material'
import PlayArrowIcon from '@mui/icons-material/PlayArrow'
import InfoOutlinedIcon from '@mui/icons-material/InfoOutlined'
import {
  getAssets, optimizeClassical, optimizeQAOA, optimizeImprovedQAOA,
  type AssetInfo, type OptimizeResponse,
} from '../api/client'
import ResultPanel from '../components/ResultPanel'

const VALID_TICKERS = ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM', 'SPY', 'GLD', 'TLT', 'VNQ', 'USO']

export default function PortfolioBuilder() {
  const [assets, setAssets] = useState<AssetInfo[]>([])
  const [selected, setSelected] = useState<string[]>(['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'JPM'])
  const [mode, setMode] = useState<'classical' | 'qaoa' | 'improved'>('classical')
  const [riskAversion, setRiskAversion] = useState(0.5)
  const [maxWeight, setMaxWeight] = useState(0.40)
  const [budget, setBudget] = useState(100000)
  const [txCost, setTxCost] = useState(0.001)
  const [pLayers, setPLayers] = useState(1)
  const [shots, setShots] = useState(256)
  const [maxIter, setMaxIter] = useState(80)
  const [cardinality, setCardinality] = useState(3)
  const [nBits, setNBits] = useState(2)
  const [nStarts, setNStarts] = useState(3)
  const [warmStart, setWarmStart] = useState(true)
  const [adaptivePenalties, setAdaptivePenalties] = useState(true)
  const [repair, setRepair] = useState(true)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<OptimizeResponse | null>(null)
  const [error, setError] = useState('')

  useEffect(() => { getAssets().then(setAssets).catch(() => {}) }, [])

  const toggleAsset = (ticker: string) => {
    setSelected(prev =>
      prev.includes(ticker) ? prev.filter(t => t !== ticker) : [...prev, ticker]
    )
  }

  const handleRun = async () => {
    if (selected.length < 2) { setError('Select at least 2 assets.'); return }
    setError(''); setLoading(true); setResult(null)
    try {
      const base = { assets: selected, risk_aversion: riskAversion, max_weight: maxWeight, budget, transaction_cost: txCost }
      let res: OptimizeResponse
      if (mode === 'classical') {
        res = await optimizeClassical({ ...base, solver: 'mean_variance' })
      } else if (mode === 'qaoa') {
        res = await optimizeQAOA({ ...base, solver: 'mean_variance', p_layers: pLayers, shots, max_iter: maxIter, cardinality: Math.min(cardinality, selected.length), n_bits: nBits })
      } else {
        res = await optimizeImprovedQAOA({ ...base, solver: 'mean_variance', p_layers: pLayers, shots, max_iter: maxIter, cardinality: Math.min(cardinality, selected.length), n_bits: nBits, n_starts: nStarts, use_warm_start: warmStart, use_adaptive_penalties: adaptivePenalties, use_repair: repair })
      }
      setResult(res)
    } catch (e: any) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>Portfolio Builder</Typography>
      <Typography variant="body1" color="text.secondary" mb={3}>
        Configure your portfolio and run optimization.
      </Typography>

      <Grid container spacing={3}>
        {/* Left: Configuration */}
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>Asset Selection</Typography>
              <Box display="flex" flexWrap="wrap" gap={1} mb={2}>
                {VALID_TICKERS.map(ticker => {
                  const info = assets.find(a => a.ticker === ticker)
                  return (
                    <Tooltip key={ticker} title={info ? `${info.name} — ${info.sector}` : ticker}>
                      <Chip
                        label={ticker}
                        onClick={() => toggleAsset(ticker)}
                        color={selected.includes(ticker) ? 'primary' : 'default'}
                        variant={selected.includes(ticker) ? 'filled' : 'outlined'}
                        sx={{ cursor: 'pointer' }}
                      />
                    </Tooltip>
                  )
                })}
              </Box>
              <Typography variant="caption" color="text.secondary">
                {selected.length} selected
              </Typography>

              <Divider sx={{ my: 2 }} />

              <Typography variant="h6" gutterBottom>Solver</Typography>
              <ToggleButtonGroup
                value={mode}
                exclusive
                onChange={(_, v) => v && setMode(v)}
                fullWidth
                size="small"
                sx={{ mb: 2 }}
              >
                <ToggleButton value="classical">Classical</ToggleButton>
                <ToggleButton value="qaoa">QAOA</ToggleButton>
                <ToggleButton value="improved">Improved</ToggleButton>
              </ToggleButtonGroup>

              <Divider sx={{ my: 2 }} />

              <Typography variant="h6" gutterBottom>Risk Settings</Typography>

              <Typography variant="body2" gutterBottom>
                Risk Aversion (λ): <strong>{riskAversion}</strong>
              </Typography>
              <Slider value={riskAversion} min={0.01} max={5} step={0.01}
                onChange={(_, v) => setRiskAversion(v as number)} sx={{ mb: 2 }} />

              <Typography variant="body2" gutterBottom>
                Max Weight per Asset: <strong>{(maxWeight * 100).toFixed(0)}%</strong>
              </Typography>
              <Slider value={maxWeight} min={0.05} max={1} step={0.05}
                onChange={(_, v) => setMaxWeight(v as number)} sx={{ mb: 2 }} />

              <TextField
                label="Budget (USD)"
                type="number"
                value={budget}
                onChange={e => setBudget(Number(e.target.value))}
                fullWidth size="small" sx={{ mb: 2 }}
                inputProps={{ min: 1000 }}
              />

              <TextField
                label="Transaction Cost"
                type="number"
                value={txCost}
                onChange={e => setTxCost(Number(e.target.value))}
                fullWidth size="small" sx={{ mb: 2 }}
                inputProps={{ min: 0, max: 0.05, step: 0.001 }}
              />

              {/* Quantum settings */}
              {(mode === 'qaoa' || mode === 'improved') && (
                <>
                  <Divider sx={{ my: 2 }} />
                  <Typography variant="h6" gutterBottom>Quantum Settings</Typography>

                  <Typography variant="body2" gutterBottom>Circuit Depth (p): <strong>{pLayers}</strong></Typography>
                  <Slider value={pLayers} min={1} max={3} step={1}
                    onChange={(_, v) => setPLayers(v as number)} marks sx={{ mb: 2 }} />

                  <Typography variant="body2" gutterBottom>Shots: <strong>{shots}</strong></Typography>
                  <Slider value={shots} min={64} max={1024} step={64}
                    onChange={(_, v) => setShots(v as number)} sx={{ mb: 2 }} />

                  <Typography variant="body2" gutterBottom>Max Iterations: <strong>{maxIter}</strong></Typography>
                  <Slider value={maxIter} min={20} max={200} step={10}
                    onChange={(_, v) => setMaxIter(v as number)} sx={{ mb: 2 }} />

                  <Typography variant="body2" gutterBottom>Cardinality (K): <strong>{Math.min(cardinality, selected.length)}</strong></Typography>
                  <Slider value={cardinality} min={1} max={Math.min(selected.length, 8)} step={1}
                    onChange={(_, v) => setCardinality(v as number)} marks sx={{ mb: 2 }} />

                  <Typography variant="body2" gutterBottom>Bits per Weight: <strong>{nBits}</strong></Typography>
                  <Slider value={nBits} min={1} max={4} step={1}
                    onChange={(_, v) => setNBits(v as number)} marks sx={{ mb: 2 }} />
                </>
              )}

              {/* Improved QAOA settings */}
              {mode === 'improved' && (
                <>
                  <Divider sx={{ my: 2 }} />
                  <Typography variant="h6" gutterBottom>Hybrid Improvements</Typography>

                  <Typography variant="body2" gutterBottom>Multi-Start Count: <strong>{nStarts}</strong></Typography>
                  <Slider value={nStarts} min={1} max={5} step={1}
                    onChange={(_, v) => setNStarts(v as number)} marks sx={{ mb: 2 }} />

                  <FormGroup>
                    <FormControlLabel control={<Switch checked={warmStart} onChange={e => setWarmStart(e.target.checked)} />} label="Heuristic Starting Angles" />
                    <FormControlLabel control={<Switch checked={adaptivePenalties} onChange={e => setAdaptivePenalties(e.target.checked)} />} label="Adaptive Penalties" />
                    <FormControlLabel control={<Switch checked={repair} onChange={e => setRepair(e.target.checked)} />} label="Portfolio Repair" />
                  </FormGroup>
                </>
              )}

              <Divider sx={{ my: 2 }} />

              {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}

              <Button
                variant="contained"
                fullWidth
                size="large"
                startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <PlayArrowIcon />}
                onClick={handleRun}
                disabled={loading || selected.length < 2}
              >
                {loading ? 'Optimizing…' : 'Run Optimization'}
              </Button>
            </CardContent>
          </Card>
        </Grid>

        {/* Right: Results */}
        <Grid item xs={12} md={8}>
          {result ? (
            <ResultPanel result={result} budget={budget} />
          ) : (
            <Card sx={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <CardContent sx={{ textAlign: 'center' }}>
                <InfoOutlinedIcon sx={{ fontSize: 64, color: 'text.secondary', mb: 2 }} />
                <Typography variant="h6" color="text.secondary">
                  Configure your portfolio and click Run Optimization
                </Typography>
              </CardContent>
            </Card>
          )}
        </Grid>
      </Grid>
    </Box>
  )
}
