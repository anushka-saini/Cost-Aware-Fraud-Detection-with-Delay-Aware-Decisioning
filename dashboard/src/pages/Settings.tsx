import { EmbeddedPage, PageHeader } from '@/components/common'
import { Tabs, useTab, type TabItem } from '@/components/Tabs'
import type { Role } from '@/lib/api'
import About from './About'
import ApiKeys from './ApiKeys'
import AuditLog from './AuditLog'
import Policy from './Policy'
import Status from './Status'

type SettingsTab = 'policy' | 'keys' | 'audit' | 'status' | 'about'

const ALL: (TabItem<SettingsTab> & { admin?: boolean })[] = [
  { id: 'policy', label: 'Policy' },
  { id: 'keys', label: 'API keys', admin: true },
  { id: 'audit', label: 'Audit log' },
  { id: 'status', label: 'System status' },
  { id: 'about', label: 'About' },
]

export default function Settings({ role }: { role: Role }) {
  const tabs = ALL.filter((t) => !t.admin || role === 'admin')
  const [tab, setTab] = useTab(tabs, 'tab')
  return (
    <>
      <PageHeader title="Settings" description="The decision policy, API keys, the audit log, the service's health and what this project is." />
      <Tabs tabs={tabs} current={tab} onChange={setTab} label="Settings" />
      <EmbeddedPage>
        {tab === 'policy' && <Policy />}
        {tab === 'keys' && <ApiKeys />}
        {tab === 'audit' && <AuditLog />}
        {tab === 'status' && <Status />}
        {tab === 'about' && <About />}
      </EmbeddedPage>
    </>
  )
}
