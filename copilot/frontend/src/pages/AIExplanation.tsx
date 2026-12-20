import { useEffect, useState } from 'react'
import {
  Box, Grid, Card, CardContent, Typography, Chip, CircularProgress,
  Alert, Accordion, AccordionSummary, AccordionDetails, List, ListItem,
  ListItemIcon, ListItemText, Button, TextField, Select, MenuItem,
  FormControl, InputLabel, Divider
} from '@mui/material'
import ExpandMoreIcon from '@mui/icons-material/ExpandMore'
import CheckCircleIcon from '@mui/icons-material/CheckCircle'
import WarningIcon from '@mui/icons-material/Warning'
import AutoAwesomeIcon from '@mui/icons-material/AutoAwesome'
import ChatIcon from '@mui/icons-material/Chat'
import SendIcon from '@mui/icons-material/Send'
import DeleteSweepIcon from '@mui/icons-material/DeleteSweep'
import { getExplanation, chatWithCopilot } from '../api/client'

const SOLVERS = [
  { key: 'classical', label: 'Classical MVO', color: '#00d4ff' },
  { key: 'qaoa', label: 'QAOA', color: '#7c4dff' },
  { key: 'improved-qaoa', label: 'Improved Hybrid QAOA', color: '#00e676' },
]

export default function AIExplanation() {
  const [explanations, setExplanations] = useState<Record<string, any>>({})
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // Chat state
  const [chatSolver, setChatSolver] = useState('improved-qaoa')
  const [chatInput, setChatInput] = useState('')
  const [messages, setMessages] = useState<Array<{ sender: 'user' | 'bot'; text: string }>>([
    {
      sender: 'bot',
      text: "Hello! I am your Portfolio Co-Pilot. I can answer questions about your optimized portfolios and the mathematical/quantum formulations. Ask me anything, e.g., 'Why NVDA?', 'How does the Ising Hamiltonian represent constraints?', or 'What is the impact of risk aversion?'"
    }
  ])
  const [chatLoading, setChatLoading] = useState(false)

  useEffect(() => {
    Promise.all(SOLVERS.map(s => getExplanation(s.key).then(data => ({ key: s.key, data }))))
      .then(results => {
        const map: Record<string, any> = {}
        results.forEach(r => { map[r.key] = r.data })
        setExplanations(map)
      })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const handleSendMessage = async () => {
    if (!chatInput.trim()) return
    const userText = chatInput
    setChatInput('')
    setMessages(prev => [...prev, { sender: 'user', text: userText }])
    setChatLoading(true)

    try {
      const res = await chatWithCopilot(userText, chatSolver)
      setMessages(prev => [...prev, { sender: 'bot', text: res.response }])
    } catch (e: any) {
      setMessages(prev => [...prev, { sender: 'bot', text: `Sorry, I encountered an error: ${e.message}` }])
    } finally {
      setChatLoading(false)
    }
  }

  const handleClearChat = () => {
    setMessages([
      {
        sender: 'bot',
        text: "Hello! I am your Portfolio Co-Pilot. I can answer questions about your optimized portfolios and the mathematical/quantum formulations. Ask me anything, e.g., 'Why NVDA?', 'How does the Ising Hamiltonian represent constraints?', or 'What is the impact of risk aversion?'"
      }
    ])
  }

  const parseBoldText = (text: string) => {
    const parts = text.split('**')
    return parts.map((part, i) => {
      if (i % 2 === 1) {
        return <strong key={i} style={{ color: '#ffffff', fontWeight: 600 }}>{part}</strong>
      }
      return part
    })
  }

  const renderMarkdown = (text: string) => {
    if (!text) return null
    const lines = text.split('\n')
    return lines.map((line, idx) => {
      const trimmed = line.trim()
      if (!trimmed) return <Box key={idx} sx={{ height: 8 }} />

      if (trimmed.startsWith('#### ')) {
        return (
          <Typography key={idx} variant="subtitle2" fontWeight={700} sx={{ color: '#00d4ff', mt: 1.5, mb: 0.5 }}>
            {trimmed.slice(5)}
          </Typography>
        )
      }
      if (trimmed.startsWith('### ')) {
        return (
          <Typography key={idx} variant="subtitle1" fontWeight={700} sx={{ color: '#00e676', mt: 2, mb: 0.5 }}>
            {trimmed.slice(4)}
          </Typography>
        )
      }
      if (trimmed.startsWith('## ')) {
        return (
          <Typography key={idx} variant="h6" fontWeight={700} sx={{ color: '#ffab40', mt: 2, mb: 1 }}>
            {trimmed.slice(3)}
          </Typography>
        )
      }
      if (trimmed.startsWith('- ')) {
        return (
          <Typography key={idx} variant="body2" color="text.secondary" sx={{ ml: 2, display: 'list-item', mb: 0.5 }}>
            {parseBoldText(trimmed.slice(2))}
          </Typography>
        )
      }

      return (
        <Typography key={idx} variant="body2" color="text.secondary" sx={{ mb: 1, lineHeight: 1.5 }}>
          {parseBoldText(line)}
        </Typography>
      )
    })
  }

  if (loading) return <Box display="flex" justifyContent="center" mt={8}><CircularProgress /></Box>
  if (error) return <Alert severity="error" sx={{ m: 3 }}>{error}</Alert>

  return (
    <Box>
      <Typography variant="h4" gutterBottom>AI Portfolio Explanation</Typography>
      <Typography variant="body1" color="text.secondary" mb={3}>
        Understand how each solver works, its strengths, limitations, and the mathematics behind it.
      </Typography>

      <Grid container spacing={3}>
        {SOLVERS.map(solver => {
          const exp = explanations[solver.key]
          if (!exp) return null
          return (
            <Grid item xs={12} key={solver.key}>
              <Card sx={{ border: `1px solid ${solver.color}40` }}>
                <CardContent>
                  <Box display="flex" alignItems="center" gap={2} mb={2}>
                    <AutoAwesomeIcon sx={{ color: solver.color, fontSize: 32 }} />
                    <Box>
                      <Typography variant="h6" sx={{ color: solver.color }}>{exp.name}</Typography>
                      <Chip label={solver.label} size="small"
                        sx={{ bgcolor: `${solver.color}22`, color: solver.color }} />
                    </Box>
                  </Box>

                  <Box mb={2}>
                    {renderMarkdown(exp.description)}
                  </Box>

                  <Box sx={{ p: 2, bgcolor: 'rgba(255,255,255,0.04)', borderRadius: 2, mb: 2, fontFamily: 'monospace' }}>
                    <Typography variant="body2" sx={{ color: solver.color }}>
                      {exp.math}
                    </Typography>
                  </Box>

                  <Grid container spacing={2}>
                    <Grid item xs={12} md={6}>
                      <Typography variant="subtitle2" gutterBottom sx={{ color: '#00e676' }}>
                        Strengths
                      </Typography>
                      <List dense>
                        {(exp.strengths as string[]).map((s: string) => (
                          <ListItem key={s} disablePadding>
                            <ListItemIcon sx={{ minWidth: 28 }}>
                              <CheckCircleIcon sx={{ color: '#00e676', fontSize: 16 }} />
                            </ListItemIcon>
                            <ListItemText primary={s} primaryTypographyProps={{ variant: 'body2' }} />
                          </ListItem>
                        ))}
                      </List>
                    </Grid>
                    <Grid item xs={12} md={6}>
                      <Typography variant="subtitle2" gutterBottom sx={{ color: '#ffab40' }}>
                        Limitations
                      </Typography>
                      <List dense>
                        {(exp.limitations as string[]).map((l: string) => (
                          <ListItem key={l} disablePadding>
                            <ListItemIcon sx={{ minWidth: 28 }}>
                              <WarningIcon sx={{ color: '#ffab40', fontSize: 16 }} />
                            </ListItemIcon>
                            <ListItemText primary={l} primaryTypographyProps={{ variant: 'body2' }} />
                          </ListItem>
                        ))}
                      </List>
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            </Grid>
          )
        })}

        {/* Quantum concepts */}
        <Grid item xs={12}>
          <Typography variant="h5" gutterBottom mt={2}>Quantum Computing Concepts</Typography>
          {[
            {
              title: 'QUBO — Quadratic Unconstrained Binary Optimization',
              content: 'The portfolio problem is encoded as minimize x^T Q x where x ∈ {0,1}^(n×B) is a binary vector encoding portfolio weights using B bits per asset. The QUBO matrix Q encodes the objective (risk − return) plus penalty terms for budget, cardinality, and max-weight constraints.',
            },
            {
              title: 'Ising Hamiltonian',
              content: 'The QUBO is converted to an Ising Hamiltonian H(s) = Σ_{i<j} J_{ij} s_i s_j + Σ_i h_i s_i via the substitution x_i = (1 − s_i)/2. The coupling matrix J and local fields h encode the portfolio optimization problem as a spin system.',
            },
            {
              title: 'QAOA Circuit',
              content: 'The QAOA ansatz |ψ(γ,β)⟩ = U_B(β_p)U_C(γ_p)…|+⟩^N alternates cost unitaries U_C(γ) = exp(−iγH_C) with mixer unitaries U_B(β) = exp(−iβΣX_i). The variational parameters (γ,β) are optimized classically with COBYLA.',
            },
            {
              title: 'Heuristic Starting Angles (Classical MVO-Seeded)',
              content: 'Instead of purely random initialization, Improved Hybrid QAOA derives initial rotation angles from the classical MVO max weight: γ₀ = arcsin(√w_max)/p and β₀ = π/(4p). Note: this seeds initial angles only (it is not an Egger et al. 2021 warm-start quantum state preparation).',
            },
          ].map(item => (
            <Accordion key={item.title} sx={{ mb: 1, bgcolor: 'background.paper' }}>
              <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography variant="subtitle1" fontWeight={600}>{item.title}</Typography>
              </AccordionSummary>
              <AccordionDetails>
                <Typography variant="body2" color="text.secondary">{item.content}</Typography>
              </AccordionDetails>
            </Accordion>
          ))}
        </Grid>

        {/* Portfolio Co-Pilot Chat Interface */}
        <Grid item xs={12} mt={3}>
          <Card sx={{ border: '1px solid rgba(0, 212, 255, 0.4)', bgcolor: 'background.paper' }}>
            <CardContent>
              <Box display="flex" alignItems="center" justifyContent="space-between" mb={2} flexWrap="wrap" gap={2}>
                <Box display="flex" alignItems="center" gap={1.5}>
                  <ChatIcon sx={{ color: '#00d4ff', fontSize: 32 }} />
                  <Typography variant="h5" sx={{ color: '#00d4ff', fontWeight: 700 }}>
                    Portfolio Co-Pilot Chat
                  </Typography>
                </Box>
                <Box display="flex" alignItems="center" gap={2} flexWrap="wrap">
                  <FormControl size="small" sx={{ minWidth: 160 }}>
                    <InputLabel id="chat-solver-select-label" sx={{ color: 'text.secondary' }}>Solver Context</InputLabel>
                    <Select
                      labelId="chat-solver-select-label"
                      value={chatSolver}
                      label="Solver Context"
                      onChange={e => setChatSolver(e.target.value)}
                      sx={{ color: '#ffffff', '.MuiOutlinedInput-notchedOutline': { borderColor: 'rgba(255,255,255,0.2)' } }}
                    >
                      <MenuItem value="classical">Classical MVO</MenuItem>
                      <MenuItem value="qaoa">QAOA</MenuItem>
                      <MenuItem value="improved-qaoa">Improved Hybrid QAOA</MenuItem>
                    </Select>
                  </FormControl>
                  <Button
                    size="small"
                    variant="outlined"
                    color="error"
                    startIcon={<DeleteSweepIcon />}
                    onClick={handleClearChat}
                  >
                    Clear
                  </Button>
                </Box>
              </Box>

              <Divider sx={{ mb: 2 }} />

              {/* Message Area */}
              <Box sx={{
                height: 320,
                overflowY: 'auto',
                bgcolor: 'rgba(0,0,0,0.15)',
                borderRadius: 2,
                p: 2,
                mb: 2,
                border: '1px solid rgba(255,255,255,0.05)',
                display: 'flex',
                flexDirection: 'column',
                gap: 1.5
              }}>
                {messages.map((msg, i) => (
                  <Box
                    key={i}
                    sx={{
                      alignSelf: msg.sender === 'user' ? 'flex-end' : 'flex-start',
                      maxWidth: '85%',
                      bgcolor: msg.sender === 'user' ? 'rgba(0, 212, 255, 0.15)' : 'rgba(255,255,255,0.03)',
                      color: '#ffffff',
                      borderRadius: 2,
                      p: 1.5,
                      border: msg.sender === 'user' ? '1px solid #00d4ff40' : '1px solid rgba(255,255,255,0.08)',
                      boxShadow: 1
                    }}
                  >
                    <Typography variant="caption" sx={{ color: msg.sender === 'user' ? '#00d4ff' : '#00e676', display: 'block', mb: 0.5, fontWeight: 700 }}>
                      {msg.sender === 'user' ? 'You' : 'Portfolio Co-Pilot'}
                    </Typography>
                    <Box>
                      {renderMarkdown(msg.text)}
                    </Box>
                  </Box>
                ))}
                {chatLoading && (
                  <Box display="flex" gap={1.5} alignItems="center" sx={{ alignSelf: 'flex-start', bgcolor: 'rgba(255,255,255,0.03)', borderRadius: 2, p: 1.5, border: '1px solid rgba(255,255,255,0.08)' }}>
                    <CircularProgress size={16} sx={{ color: '#00e676' }} />
                    <Typography variant="body2" color="text.secondary">Thinking...</Typography>
                  </Box>
                )}
              </Box>

              {/* Input Row */}
              <Box display="flex" gap={2}>
                <TextField
                  fullWidth
                  variant="outlined"
                  size="small"
                  placeholder="Ask a question about the active portfolio..."
                  value={chatInput}
                  onChange={e => setChatInput(e.target.value)}
                  onKeyDown={e => { if (e.key === 'Enter') handleSendMessage() }}
                  disabled={chatLoading}
                  sx={{
                    input: { color: '#ffffff' },
                    '.MuiOutlinedInput-notchedOutline': { borderColor: 'rgba(255,255,255,0.2)' }
                  }}
                />
                <Button
                  variant="contained"
                  onClick={handleSendMessage}
                  disabled={chatLoading || !chatInput.trim()}
                  sx={{ px: 3, bgcolor: '#00d4ff', '&:hover': { bgcolor: '#00b4d8' } }}
                  endIcon={<SendIcon />}
                >
                  Send
                </Button>
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  )
}
