import { Activity, ClipboardList, FileSpreadsheet, FileText, FlaskConical, Info, KeyRound, LayoutDashboard, Lightbulb, Radio, ScrollText, Server, Shield, SlidersHorizontal } from 'lucide-react'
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
    { to: '/batch', label: 'Batch scoring', icon: FileSpreadsheet, roles: ['analyst', 'admin'] },
  ] },
  { heading: 'Model', items: [
    { to: '/simulator', label: 'Threshold simulator', icon: SlidersHorizontal, roles: ['analyst', 'admin'] },
    { to: '/explain', label: 'Explainability', icon: Lightbulb, roles: ['analyst', 'admin'] },
    { to: '/monitoring', label: 'Monitoring', icon: Activity, roles: ['admin'] },
    { to: '/models', label: 'Model lab', icon: FlaskConical, roles: ['admin'] },
    { to: '/reports', label: 'Reports', icon: FileText, roles: ['analyst', 'admin'] },
  ] },
  { heading: 'Governance', items: [
    { to: '/policy', label: 'Policy', icon: Shield, roles: ['analyst', 'admin'] },
    { to: '/clients', label: 'API keys', icon: KeyRound, roles: ['admin'] },
    { to: '/audit', label: 'Audit log', icon: ScrollText, roles: ['analyst', 'admin'] },
    { to: '/status', label: 'System status', icon: Server, roles: ['analyst', 'admin'] },
    { to: '/about', label: 'About', icon: Info, roles: ['analyst', 'admin'] },
  ] },
]

export function pagesFor(role: Role) {
  return NAV.flatMap((group) => group.items.filter((item) => item.roles.includes(role)))
}
