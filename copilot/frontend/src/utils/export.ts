import type { OptimizeResponse, CompareResponse } from '../api/client'

export function exportCSV(result: OptimizeResponse): void {
  const rows = [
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
    ['Diversification Ratio', result.metrics.diversification_ratio.toFixed(4)],
    ['Assets Selected', result.metrics.n_assets_selected.toString()],
    ['Runtime (s)', result.runtime_seconds.toFixed(3)],
    ['Solver', result.solver],
  ]
  const csv = rows.map(r => r.join(',')).join('\n')
  const blob = new Blob([csv], { type: 'text/csv' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `portfolio_${result.solver.replace(/\s+/g, '_')}_${Date.now()}.csv`
  a.click()
  URL.revokeObjectURL(url)
}

export function exportCompareCSV(result: CompareResponse): void {
  const solvers = [
    { name: 'Classical MVO', data: result.classical },
    { name: 'QAOA', data: result.qaoa },
    { name: 'Improved QAOA', data: result.improved_qaoa },
  ]
  const rows = [
    ['Solver', 'Expected Return (%)', 'Volatility (%)', 'Sharpe Ratio', 'Diversification', 'Runtime (s)'],
    ...solvers.map(s => [
      s.name,
      (s.data.metrics.expected_return * 100).toFixed(2),
      (s.data.metrics.volatility * 100).toFixed(2),
      s.data.metrics.sharpe_ratio.toFixed(4),
      s.data.metrics.diversification_ratio.toFixed(4),
      s.data.runtime_seconds.toFixed(3),
    ]),
  ]
  const csv = rows.map(r => r.join(',')).join('\n')
  const blob = new Blob([csv], { type: 'text/csv' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `comparison_${Date.now()}.csv`
  a.click()
  URL.revokeObjectURL(url)
}

export async function exportPDF(result: OptimizeResponse): Promise<void> {
  const { jsPDF } = await import('jspdf')
  const autoTable = (await import('jspdf-autotable')).default

  const doc = new jsPDF()
  const ts = new Date().toLocaleString()

  doc.setFontSize(18)
  doc.setTextColor(0, 150, 200)
  doc.text('Portfolio Co-Pilot Report', 14, 20)

  doc.setFontSize(10)
  doc.setTextColor(100)
  doc.text(`Solver: ${result.solver}  |  Generated: ${ts}`, 14, 28)

  doc.setFontSize(13)
  doc.setTextColor(0)
  doc.text('Portfolio Metrics', 14, 40)

  autoTable(doc, {
    startY: 44,
    head: [['Metric', 'Value']],
    body: [
      ['Expected Return', (result.metrics.expected_return * 100).toFixed(2) + '%'],
      ['Volatility', (result.metrics.volatility * 100).toFixed(2) + '%'],
      ['Sharpe Ratio', result.metrics.sharpe_ratio.toFixed(4)],
      ['Diversification Ratio', result.metrics.diversification_ratio.toFixed(4)],
      ['Assets Selected', result.metrics.n_assets_selected.toString()],
      ['Runtime', result.runtime_seconds.toFixed(3) + 's'],
    ],
    theme: 'striped',
    headStyles: { fillColor: [0, 150, 200] },
  })

  const afterMetrics = (doc as any).lastAutoTable.finalY + 10
  doc.setFontSize(13)
  doc.text('Asset Allocations', 14, afterMetrics)

  autoTable(doc, {
    startY: afterMetrics + 4,
    head: [['Asset', 'Weight (%)', 'Amount (USD)', 'Exp. Return (%)', 'Volatility (%)']],
    body: result.allocations.map(a => [
      a.asset,
      (a.weight * 100).toFixed(2),
      a.amount_usd.toLocaleString('en-US', { minimumFractionDigits: 2 }),
      (a.expected_return * 100).toFixed(2),
      (a.volatility * 100).toFixed(2),
    ]),
    theme: 'striped',
    headStyles: { fillColor: [0, 150, 200] },
  })

  doc.save(`portfolio_${result.solver.replace(/\s+/g, '_')}_${Date.now()}.pdf`)
}
