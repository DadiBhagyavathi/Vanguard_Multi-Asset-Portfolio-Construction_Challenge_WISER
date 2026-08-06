import { useState } from 'react'
import { useNavigate, useLocation } from 'react-router-dom'
import {
  Box, Drawer, List, ListItem, ListItemButton, ListItemIcon, ListItemText,
  Typography, Divider, IconButton, useTheme, useMediaQuery, AppBar, Toolbar,
} from '@mui/material'
import DashboardIcon from '@mui/icons-material/Dashboard'
import BuildIcon from '@mui/icons-material/Build'
import CompareArrowsIcon from '@mui/icons-material/CompareArrows'
import BarChartIcon from '@mui/icons-material/BarChart'
import AutoAwesomeIcon from '@mui/icons-material/AutoAwesome'
import MenuIcon from '@mui/icons-material/Menu'
import MemoryIcon from '@mui/icons-material/Memory'

const DRAWER_WIDTH = 240

const NAV_ITEMS = [
  { path: '/', label: 'Dashboard', icon: <DashboardIcon /> },
  { path: '/builder', label: 'Portfolio Builder', icon: <BuildIcon /> },
  { path: '/compare', label: 'Comparison', icon: <CompareArrowsIcon /> },
  { path: '/charts', label: 'Charts', icon: <BarChartIcon /> },
  { path: '/explain', label: 'AI Explanation', icon: <AutoAwesomeIcon /> },
]

export default function Layout({ children }: { children: React.ReactNode }) {
  const navigate = useNavigate()
  const location = useLocation()
  const theme = useTheme()
  const isMobile = useMediaQuery(theme.breakpoints.down('md'))
  const [mobileOpen, setMobileOpen] = useState(false)

  const drawer = (
    <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <Box sx={{ p: 2.5, display: 'flex', alignItems: 'center', gap: 1.5 }}>
        <MemoryIcon sx={{ color: '#00d4ff', fontSize: 32 }} />
        <Box>
          <Typography variant="subtitle1" fontWeight={700} sx={{ color: '#00d4ff', lineHeight: 1.2 }}>
            Portfolio Co-Pilot
          </Typography>
          <Typography variant="caption" color="text.secondary">
            WISER × Vanguard
          </Typography>
        </Box>
      </Box>
      <Divider />
      <List sx={{ flex: 1, pt: 1 }}>
        {NAV_ITEMS.map(item => (
          <ListItem key={item.path} disablePadding>
            <ListItemButton
              selected={location.pathname === item.path}
              onClick={() => { navigate(item.path); setMobileOpen(false) }}
              sx={{
                mx: 1, borderRadius: 2, mb: 0.5,
                '&.Mui-selected': {
                  bgcolor: 'rgba(0,212,255,0.15)',
                  '& .MuiListItemIcon-root': { color: '#00d4ff' },
                  '& .MuiListItemText-primary': { color: '#00d4ff', fontWeight: 700 },
                },
              }}
            >
              <ListItemIcon sx={{ minWidth: 40 }}>{item.icon}</ListItemIcon>
              <ListItemText primary={item.label} />
            </ListItemButton>
          </ListItem>
        ))}
      </List>
      <Divider />
      <Box sx={{ p: 2 }}>
        <Typography variant="caption" color="text.secondary">
          Quantum Portfolio Optimization v1.0
        </Typography>
      </Box>
    </Box>
  )

  return (
    <Box sx={{ display: 'flex', minHeight: '100vh' }}>
      {isMobile && (
        <AppBar position="fixed" sx={{ bgcolor: 'background.paper', borderBottom: '1px solid rgba(255,255,255,0.08)' }}>
          <Toolbar>
            <IconButton onClick={() => setMobileOpen(true)} edge="start" sx={{ mr: 2 }}>
              <MenuIcon />
            </IconButton>
            <MemoryIcon sx={{ color: '#00d4ff', mr: 1 }} />
            <Typography variant="h6" sx={{ color: '#00d4ff' }}>Portfolio Co-Pilot</Typography>
          </Toolbar>
        </AppBar>
      )}

      <Box component="nav" sx={{ width: { md: DRAWER_WIDTH }, flexShrink: { md: 0 } }}>
        {isMobile ? (
          <Drawer
            variant="temporary"
            open={mobileOpen}
            onClose={() => setMobileOpen(false)}
            ModalProps={{ keepMounted: true }}
            sx={{ '& .MuiDrawer-paper': { width: DRAWER_WIDTH, bgcolor: 'background.paper' } }}
          >
            {drawer}
          </Drawer>
        ) : (
          <Drawer
            variant="permanent"
            sx={{
              '& .MuiDrawer-paper': {
                width: DRAWER_WIDTH,
                bgcolor: 'background.paper',
                borderRight: '1px solid rgba(255,255,255,0.08)',
              },
            }}
            open
          >
            {drawer}
          </Drawer>
        )}
      </Box>

      <Box
        component="main"
        sx={{
          flexGrow: 1,
          p: 3,
          mt: isMobile ? 8 : 0,
          minHeight: '100vh',
          bgcolor: 'background.default',
          maxWidth: `calc(100vw - ${isMobile ? 0 : DRAWER_WIDTH}px)`,
          overflow: 'auto',
        }}
      >
        {children}
      </Box>
    </Box>
  )
}
