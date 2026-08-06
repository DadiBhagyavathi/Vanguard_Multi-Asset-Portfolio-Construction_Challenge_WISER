import { useState } from 'react'
import {
  Box, Card, CardContent, Typography, Grid, Chip, Button, Divider,
  Table, TableBody, TableCell, TableHead, TableRow, Tabs, Tab,
} from '@mui/material'
import DownloadIcon from '@mui/icons-material/Download'
import PictureAsPdfIcon from '@mui/icons-material/PictureAsPdf'
import Plot from 'react-plotly.js'
import type { OptimizeResponse } from '../api/client'
import { exportCSV, exportPDF } from '../utils/export'

interface Props { result: OptimizeResponse; budget: number }

const COLORS = ['#00d4ff', '#7c4dff', '#00e676', '#ffab40', '#ff5252',
                 '#f06292', '#4dd0e1', '#aed581', '#ffcc02', '#ff7043']

function MetricCard({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <Box sx={{ p: 1.5, borderRadius: 2, bgcolor: 'rgba(255,255,255,0.04)', textAlign: 'center' }}>
      <Typography variant="h6" sx={{ color: color || '#00d4ff', fontWeight: 700 }}>{value}</Typography>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
    </Box>
  )
}

export default function ResultPanel({ result, budget }: Props) {
  const [tab, setTab] = useState(0)
  const m = result.metrics
  const allocs = result.allocations.filter(a => a.weight > 0.001)

  const pieData = [{
    type: 'pie' as const,
    labels: allocs.map(a => a.asset),
    values: allocs.map(a => a.weight),
    marker: { colors: COLORS },
    textinfo: 'label+percent' as const,
    hole: 0.4,
  }]

  const barData = [{
    type: 'bar' as const,
    x: allocs.map(a => a.asset),
    y: allocs.map(a => a.weight * 100),
    marker: { color: COLORS.slice(0, allocs.length) },
    text: allocs.map(a => `${(a.weight * 100).toFixed(1)}%`),
    textposition: 'outside' as const,
  }]

  const plotLayout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { color: '#e2e8f0', size: 11 },
    margin: { t: 10, b: 40, l: 40, r: 10 },
    height: 280,
    showlegend: false,
  }

  return (
    <Card>
      <CardContent>
        <Box display="flex" justifyContent="space-between" alignItems="center" mb={2}>
          <Box>
            <Typography variant="h6">{result.solver} Results</Typography>
            <Chip label={`${result.runtime_seconds.toFixed(2)}s`} size="small" sx={{ mt: 0.5 }} />
          </Box>
          <Box display="flex" gap={1}>
            <Button size="small" startIcon={<DownloadIcon />} onClick={() => exportCSV(result)}>CSV</Button>
            <Button size="small" startIcon={<PictureAsPdfIcon />} onClick={() => exportPDF(result)}>PDF</Button>
          </Box>
        </Box>

        {/* Metrics */}
        <Grid container spacing={1} mb={2}>
          <Grid item xs={6} sm={3}><MetricCard label="Expected Return" value={`${(m.expected_return * 100).toFixed(2)}%`} color="#00e676" /></Grid>
          <Grid item xs={6} sm={3}><MetricCard label="Volatility" value={`${(m.volatility * 100).toFixed(2)}%`} color="#ffab40" /></Grid>
          <Grid item xs={6} sm={3}><MetricCard label="Sharpe Ratio" value={m.sharpe_ratio.toFixed(3)} color="#00d4ff" /></Grid>
          <Grid item xs={6} sm={3}><MetricCard label="Diversification" value={m.diversification_ratio.toFixed(3)} color="#7c4dff" /></Grid>
        </Grid>

        <Tabs value={tab} onChange={(_, v) => setTab(v)} sx={{ mb: 2 }}>
          <Tab label="Allocation Chart" />
          <Tab label="Bar Chart" />
          <Tab label="Holdings Table" />
          <Tab label="AI Explanation" />
        </Tabs>

        {tab === 0 && (
          <Plot data={pieData} layout={{ ...plotLayout, height: 300 }}
            config={{ displayModeBar: false, responsive: true }} style={{ width: '100%' }} />
        )}

        {tab === 1 && (
          <Plot
            data={barData}
            layout={{
              ...plotLayout,
              yaxis: { title: 'Weight (%)', gridcolor: 'rgba(255,255,255,0.08)' },
              xaxis: { gridcolor: 'rgba(255,255,255,0.08)' },
            }}
            config={{ displayModeBar: false, responsive: true }}
            style={{ width: '100%' }}
          />
        )}

        {tab === 2 && (
          <Table size="small">
            <TableHead>
              <TableRow>
                <TableCell>Asset</TableCell>
                <TableCell align="right">Weight</TableCell>
                <TableCell align="right">Amount (USD)</TableCell>
                <TableCell align="right">Exp. Return</TableCell>
                <TableCell align="right">Volatility</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {result.allocations.map((a, i) => (
                <TableRow key={a.asset} hover>
                  <TableCell>
                    <Chip label={a.asset} size="small"
                      sx={{ bgcolor: `${COLORS[i % COLORS.length]}22`, color: COLORS[i % COLORS.length] }} />
                  </TableCell>
                  <TableCell align="right">{(a.weight * 100).toFixed(2)}%</TableCell>
                  <TableCell align="right">${a.amount_usd.toLocaleString('en-US', { minimumFractionDigits: 2 })}</TableCell>
                  <TableCell align="right" sx={{ color: a.expected_return > 0 ? '#00e676' : '#ff5252' }}>
                    {(a.expected_return * 100).toFixed(2)}%
                  </TableCell>
                  <TableCell align="right">{(a.volatility * 100).toFixed(2)}%</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}

        {tab === 3 && (
          <Box sx={{ p: 2, bgcolor: 'rgba(0,212,255,0.05)', borderRadius: 2, border: '1px solid rgba(0,212,255,0.2)' }}>
            <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', lineHeight: 1.8 }}>
              {result.explanation}
            </Typography>
          </Box>
        )}
      </CardContent>
    </Card>
  )
}
