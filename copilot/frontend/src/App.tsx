import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { ThemeProvider, CssBaseline } from '@mui/material'
import theme from './theme/theme'
import Layout from './components/Layout'
import Dashboard from './pages/Dashboard'
import PortfolioBuilder from './pages/PortfolioBuilder'
import ComparisonDashboard from './pages/ComparisonDashboard'
import Charts from './pages/Charts'
import AIExplanation from './pages/AIExplanation'

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <BrowserRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/builder" element={<PortfolioBuilder />} />
            <Route path="/compare" element={<ComparisonDashboard />} />
            <Route path="/charts" element={<Charts />} />
            <Route path="/explain" element={<AIExplanation />} />
          </Routes>
        </Layout>
      </BrowserRouter>
    </ThemeProvider>
  )
}
