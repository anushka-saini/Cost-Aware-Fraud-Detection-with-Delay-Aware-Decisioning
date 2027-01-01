import { Activity, BarChart3, ClipboardList, FlaskConical, LayoutDashboard, Radio, Settings, SlidersHorizontal } from 'lucide-react'
import type { ComponentType } from 'react'
import type { Role } from './api'

// The pages in the sidebar. The command palette (Ctrl+K) uses the same list.

export interface NavItem { to: string; label: string; icon: ComponentType<{ className?: string }>; roles: Role[] }

// Analysts work transactions; admins also own the model, the policy changes and the API keys.
export const NAV: { heading: string; items: NavItem[] }[] = [
  { heading: 'Operations', items: [
    { to: '/', label: 'Overview', icon: LayoutDashboard, roles: ['analyst', 'admin'] },
    { to: '/live', label: 'Live feed', icon: Radio, roles: ['analyst', 'admin'] },
    { to: '/queue', label: 'Review queue', icon: ClipboardList, roles: ['analyst', 'admin'] },
  ] },
  { heading: 'Model', items: [
    { to: '/results', label: 'Results', icon: BarChart3, roles: ['analyst', 'admin'] },
    { to: '/models', label: 'Model lab', icon: FlaskConical, roles: ['admin'] },
    { to: '/simulator', label: 'Threshold simulator', icon: SlidersHorizontal, roles: ['analyst', 'admin'] },
    { to: '/monitoring', label: 'Monitoring', icon: Activity, roles: ['admin'] },
  ] },
  { heading: 'Admin', items: [
    { to: '/settings', label: 'Settings', icon: Settings, roles: ['analyst', 'admin'] },
  ] },
]

// Pages that were merged into others: their old addresses still work.
export const MOVED: Record<string, string> = {
  '/batch': '/live?view=batch',
  '/explain': '/models?view=explain',
  '/reports': '/results',
  '/policy': '/settings?tab=policy',
  '/clients': '/settings?tab=keys',
  '/audit': '/settings?tab=audit',
  '/status': '/settings?tab=status',
  '/about': '/settings?tab=about',
}

export function pagesFor(role: Role) {
  return NAV.flatMap((group) => group.items.filter((item) => item.roles.includes(role)))
}
