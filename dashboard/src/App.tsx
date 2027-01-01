import { useQuery } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { LogOut, ShieldCheck } from 'lucide-react'
import { NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import CommandPalette from './components/CommandPalette'
import TopBar from './components/TopBar'
import { EmbeddedPage, PageHeader } from './components/common'
import { Tabs, type TabItem, useTab } from './components/Tabs'
import { Button, Skeleton } from './components/ui'
import { api } from './lib/api'
import { useAuth } from './lib/auth'
import { useDataset } from './lib/dataset'
import { MOVED, NAV } from './lib/nav'
import { cn } from './lib/utils'
import Batch from './pages/Batch'
import CaseDetail from './pages/CaseDetail'
import { GuidedScenarios } from './pages/Explainability'
import IeeeCase from './pages/ieee/Case'
import IeeeLiveFeed from './pages/ieee/LiveFeed'
import IeeeModelLab from './pages/ieee/ModelLab'
import IeeeMonitoring from './pages/ieee/Monitoring'
import IeeeOverview from './pages/ieee/Overview'
import IeeeQueue from './pages/ieee/Queue'
import IeeeSimulator from './pages/ieee/Simulator'
import LiveFeed from './pages/LiveFeed'
import Login from './pages/Login'
import ModelLab from './pages/ModelLab'
import Monitoring from './pages/Monitoring'
import Overview from './pages/Overview'
import Reports from './pages/Reports'
import Results from './pages/Results'
import ReviewQueue from './pages/ReviewQueue'
import Settings from './pages/Settings'
import Simulator from './pages/Simulator'

// The page for the dataset chosen in the top bar.
function ByDataset({ paysim, ieee }: { paysim: ReactNode; ieee: ReactNode }) {
  const { dataset } = useDataset()
  return <>{dataset === 'ieee_cis' ? ieee : paysim}</>
}

const PAYSIM_LIVE_TABS: TabItem<'feed' | 'scenarios' | 'batch'>[] = [
  { id: 'feed', label: 'Feed' }, { id: 'scenarios', label: 'Guided scenarios' }, { id: 'batch', label: 'Score a file' },
]

function PaysimLive() {
  const [tab, setTab] = useTab(PAYSIM_LIVE_TABS)
  return (
    <>
      <PageHeader title="Live feed" />
      <Tabs tabs={PAYSIM_LIVE_TABS} current={tab} onChange={setTab} label="Live feed" />
      <EmbeddedPage>
        {tab === 'feed' && <LiveFeed />}
        {tab === 'scenarios' && <GuidedScenarios />}
        {tab === 'batch' && <Batch />}
      </EmbeddedPage>
    </>
  )
}

function Shell() {
  const { user, signOut } = useAuth()
  const { dataset } = useDataset()
  const overview = useQuery({ queryKey: ['overview'], queryFn: api.overview, refetchInterval: 15_000 })
  // IEEE-CIS's queue exists only where its replay runs; elsewhere the badge is left off.
  const local = useQuery({ queryKey: ['ieee-local-status'], queryFn: api.ieeeLocalStatus, staleTime: 60_000, enabled: dataset === 'ieee_cis' })
  const ieeeQueue = useQuery({ queryKey: ['ieee-queue'], queryFn: api.ieeeQueue, refetchInterval: 15_000,
    enabled: dataset === 'ieee_cis' && local.data?.available === true })
  const waiting = dataset === 'paysim' ? overview.data?.kpis.review_queue : ieeeQueue.data?.cases.length
  const role = user!.role

  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 flex h-screen w-56 shrink-0 flex-col border-r bg-surface">
        <div className="flex items-center gap-2 px-4 py-4">
          <ShieldCheck className="h-5 w-5 text-accent" aria-hidden="true" />
          <div className="leading-tight">
            <div className="text-sm font-semibold">Fraud Operations</div>
            <div className="text-[11px] text-muted">Cost-aware decisioning</div>
          </div>
        </div>
        <nav className="flex-1 overflow-y-auto px-2" aria-label="Main">
          {NAV.map((group) => {
            const items = group.items.filter((item) => item.roles.includes(role))
            if (!items.length) return null
            return (
              <div key={group.heading} className="mb-3">
                <div className="px-2 pb-1 text-[11px] font-medium tracking-wide text-muted uppercase">{group.heading}</div>
                {items.map(({ to, label, icon: Icon }) => (
                  <NavLink key={to} to={to} end={to === '/'}
                    className={({ isActive }) => cn('flex items-center gap-2 rounded-md px-2 py-1.5 text-[13px]',
                      isActive ? 'bg-surface-2 font-medium text-text' : 'text-secondary hover:bg-surface-2')}>
                    <Icon className="h-4 w-4" />
                    <span className="flex-1">{label}</span>
                    {to === '/queue' && waiting != null && waiting > 0 && (
                      <span className="tabular rounded bg-review-soft px-1.5 text-[11px] font-semibold text-review-ink">{dataset === 'ieee_cis' && waiting >= 200 ? '200+' : waiting}</span>
                    )}
                  </NavLink>
                ))}
              </div>
            )
          })}
        </nav>
        <div className="flex items-center justify-between gap-2 border-t p-3 text-xs">
          <div className="min-w-0">
            <div className="truncate font-medium">{user!.username}</div>
            <div className="text-muted capitalize">{role}</div>
          </div>
          <Button variant="ghost" size="icon" onClick={signOut} aria-label="Sign out"><LogOut className="h-4 w-4" /></Button>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar role={role} />
        <main className="min-w-0 flex-1 px-6 py-5">
          <div className="mx-auto max-w-[1400px]">
            <Routes>
              <Route path="/" element={<ByDataset paysim={<Overview />} ieee={<IeeeOverview />} />} />
              <Route path="/live" element={<ByDataset paysim={<PaysimLive />} ieee={<IeeeLiveFeed />} />} />
              <Route path="/queue" element={<ByDataset paysim={<ReviewQueue />} ieee={<IeeeQueue />} />} />
              <Route path="/cases/:id" element={<CaseDetail />} />
              <Route path="/ieee-cis/cases/:id" element={<IeeeCase />} />
              <Route path="/results" element={<Results />} />
              <Route path="/reports/:dataset/:name" element={<Reports />} />
              <Route path="/simulator" element={<ByDataset paysim={<Simulator />} ieee={<IeeeSimulator />} />} />
              <Route path="/settings" element={<Settings role={role} />} />
              {role === 'admin' && <Route path="/monitoring" element={<ByDataset paysim={<Monitoring />} ieee={<IeeeMonitoring />} />} />}
              {role === 'admin' && <Route path="/models" element={<ByDataset paysim={<ModelLab />} ieee={<IeeeModelLab />} />} />}
              {Object.entries(MOVED).map(([from, to]) => <Route key={from} path={from} element={<Navigate to={to} replace />} />)}
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </div>
        </main>
      </div>
      <CommandPalette role={role} />
    </div>
  )
}

export default function App() {
  const { user, loading } = useAuth()
  const location = useLocation()
  if (loading) return <div className="p-8"><Skeleton className="h-8 w-64" /></div>
  if (!user) return <Login />
  if (location.pathname === '/login') return <Navigate to="/" replace />
  return <Shell />
}
