import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download, FlaskConical, RotateCcw, Send } from 'lucide-react'
import { useState } from 'react'
import { Async, EmptyState, Note, PageHeader, StatusBadge } from '@/components/common'
import { Button, Card, CardBody, CardHeader, Input, Label, Select, Table, Td, Textarea, Th } from '@/components/ui'
import { api, type Policy, type PolicyPreview, type PolicyState, type PolicyVersion, type Rule, type RuleTest } from '@/lib/api'
import { useAuth } from '@/lib/auth'
import { useToast } from '@/lib/toast'
import { cn, fmt } from '@/lib/utils'

// The decision policy: rules that run before the model, the lists they use
// and the cost assumptions. A change is proposed by one admin, previewed on
// replayed held-out transactions, and goes live only when a second admin
// approves it. The thresholds belong to the model and are shown read-only.

const OP_TEXT: Record<string, string> = { '==': 'is', '!=': 'is not', '>': '>', '>=': '≥', '<': '<', '<=': '≤', in: 'is one of', not_in: 'is not one of' }
const FIELD_TEXT: Record<string, string> = {
  type: 'type', amount: 'amount', sender: 'sender', recipient: 'recipient', recipient_is_new: 'recipient is new',
  drains_whole_balance: 'drains the whole balance', recipient_payments_last_24h: 'payments to the recipient in 24h',
  recipient_payments_last_7d: 'payments to the recipient in 7 days', hour_of_day: 'hour of day',
  sender_balance_before: 'sender balance before', sender_balance_after: 'sender balance after',
  recipient_balance_before: 'recipient balance before', recipient_balance_after: 'recipient balance after',
}

function valueText(value: unknown, lists: Policy['lists']) {
  if (typeof value === 'string' && value.startsWith('@')) {
    const items = lists[value.slice(1)] ?? []
    return `the ${value.slice(1).replace(/_/g, ' ')} list (${items.length})`
  }
  if (Array.isArray(value)) return value.join(', ')
  if (typeof value === 'number') return fmt.int(value)
  return String(value)
}

export function conditionText(rule: Rule, lists: Policy['lists']) {
  const join = rule.when.all ? ' and ' : ' or '
  const tests = (rule.when.all ?? rule.when.any ?? []) as RuleTest[]
  return tests.map((t) => {
    if (typeof t.value === 'boolean') return t.value === (t.op === '==') ? FIELD_TEXT[t.field] ?? t.field : `not ${FIELD_TEXT[t.field] ?? t.field}`
    return `${FIELD_TEXT[t.field] ?? t.field} ${OP_TEXT[t.op] ?? t.op} ${valueText(t.value, lists)}`
  }).join(join)
}

const ActionBadge = ({ action }: { action: string }) => (
  <span className={cn('inline-flex whitespace-nowrap rounded-md border px-1.5 py-0.5 text-xs font-medium',
    action === 'BLOCK' ? 'border-block/40 bg-block-soft text-block-ink' : 'border-review/50 bg-review-soft text-review-ink')}>
    {action === 'BLOCK' ? 'Block' : 'Step-up'}
  </span>
)

function RulesTable({ policy, editable, onChange }: { policy: Policy; editable?: boolean; onChange?: (p: Policy) => void }) {
  const update = (index: number, change: (rule: Rule) => void) => {
    const next: Policy = structuredClone(policy)
    change(next.rules[index])
    onChange?.(next)
  }
  return (
    <Table>
      <thead><tr><Th>Rule</Th><Th>When</Th><Th>Action</Th><Th>On</Th></tr></thead>
      <tbody>
        {policy.rules.map((rule, index) => {
          const numberTests = (rule.when.all ?? rule.when.any ?? []).map((t, i) => ({ t, i })).filter(({ t }) => typeof t.value === 'number')
          return (
            <tr key={rule.id} className={cn(rule.enabled === false && 'text-muted')}>
              <Td><div className="font-medium">{rule.description}</div><div className="font-mono text-[11px] text-muted">{rule.id}</div></Td>
              <Td className="max-w-md">
                {conditionText(rule, policy.lists)}
                {editable && numberTests.map(({ t, i }) => (
                  <label key={i} className="mt-1 flex items-center gap-2 text-xs text-secondary">
                    {FIELD_TEXT[t.field] ?? t.field} {OP_TEXT[t.op]}
                    <Input type="number" className="h-7 w-36" value={t.value as number} aria-label={`${rule.id}: ${t.field} value`}
                      onChange={(e) => update(index, (r) => { (r.when.all ?? r.when.any)![i].value = Number(e.target.value) })} />
                  </label>
                ))}
              </Td>
              <Td>
                {editable ? (
                  <Select className="h-8" value={rule.action} aria-label={`${rule.id}: action`}
                    onChange={(e) => update(index, (r) => { r.action = e.target.value as Rule['action'] })}>
                    <option value="STEP_UP">Step-up</option><option value="BLOCK">Block</option>
                  </Select>
                ) : <ActionBadge action={rule.action} />}
              </Td>
              <Td>
                {editable ? (
                  <input type="checkbox" className="h-4 w-4 accent-[var(--accent)]" checked={rule.enabled !== false}
                    aria-label={`${rule.id}: enabled`} onChange={(e) => update(index, (r) => { r.enabled = e.target.checked })} />
                ) : rule.enabled === false ? 'off' : 'on'}
              </Td>
            </tr>
          )
        })}
      </tbody>
    </Table>
  )
}

function EffectTable({ preview }: { preview: PolicyPreview }) {
  const rows: { label: string; get: (e: PolicyPreview['active']) => number; money?: boolean }[] = [
    { label: 'Approved', get: (e) => e.counts.APPROVE },
    { label: 'Stepped up', get: (e) => e.counts.STEP_UP },
    { label: 'Blocked', get: (e) => e.counts.BLOCK },
    { label: 'Fraud stopped (blocked or stepped up)', get: (e) => e.fraud.blocked + e.fraud.stepped_up },
    { label: 'Fraud approved', get: (e) => e.fraud.approved },
    { label: 'Legitimate payments blocked', get: (e) => e.legitimate.blocked },
    { label: 'Legitimate payments stepped up', get: (e) => e.legitimate.stepped_up },
    { label: 'Cost', get: (e) => e.cost, money: true },
  ]
  return (
    <div>
      <Table>
        <thead><tr><Th>On {fmt.int(preview.rows)} replayed transactions ({preview.fraud_rows} fraud)</Th><Th className="text-right">In force</Th><Th className="text-right">Proposed</Th><Th className="text-right">Change</Th></tr></thead>
        <tbody>
          {rows.map((r) => {
            const before = r.get(preview.active), after = r.get(preview.proposed), change = after - before
            const show = r.money ? fmt.money : fmt.int
            return (
              <tr key={r.label}>
                <Td>{r.label}</Td><Td className="tabular text-right">{show(before)}</Td><Td className="tabular text-right">{show(after)}</Td>
                <Td className={cn('tabular text-right', change !== 0 && 'font-medium')}>{change === 0 ? '–' : `${change > 0 ? '+' : '−'}${show(Math.abs(change))}`}</Td>
              </tr>
            )
          })}
        </tbody>
      </Table>
      <p className="mt-2 text-[11px] text-muted">{preview.note} Model {preview.model_version}; cost = approved fraud amount + false-block cost × legitimate blocks + step-up cost × step-ups, with the proposed cost assumptions on both sides.</p>
    </div>
  )
}

function changesText(before: Policy, after: Policy): string[] {
  const out: string[] = []
  for (const rule of after.rules) {
    const old = before.rules.find((r) => r.id === rule.id)
    if (!old) { out.push(`new rule: ${rule.description}`); continue }
    if ((old.enabled !== false) !== (rule.enabled !== false)) out.push(`${rule.enabled === false ? 'turns off' : 'turns on'}: ${rule.description}`)
    if (old.action !== rule.action) out.push(`${rule.description}: ${old.action} → ${rule.action}`)
    if (JSON.stringify(old.when) !== JSON.stringify(rule.when)) out.push(`${rule.description}: condition is now "${conditionText(rule, after.lists)}"`)
  }
  for (const rule of before.rules) if (!after.rules.some((r) => r.id === rule.id)) out.push(`removes rule: ${rule.description}`)
  for (const [name, items] of Object.entries(after.lists)) {
    const old = before.lists[name] ?? []
    const added = items.filter((x) => !old.includes(x)), removed = old.filter((x) => !items.includes(x))
    if (added.length) out.push(`${name.replace(/_/g, ' ')}: adds ${added.join(', ')}`)
    if (removed.length) out.push(`${name.replace(/_/g, ' ')}: removes ${removed.join(', ')}`)
  }
  for (const key of ['false_block', 'step_up'] as const) {
    if (before.costs[key] !== after.costs[key]) out.push(`${key.replace('_', '-')} cost: ${before.costs[key]} → ${after.costs[key]}`)
  }
  return out.length ? out : ['no visible change']
}

function Proposal({ version, active }: { version: PolicyVersion; active: PolicyVersion }) {
  const { user } = useAuth()
  const toast = useToast()
  const queryClient = useQueryClient()
  const [note, setNote] = useState('')
  const isAdmin = user!.role === 'admin'
  const own = version.proposed_by === user!.username
  // The public demo refuses to put a policy in force, so the button is off there.
  const demo = useQuery({ queryKey: ['status'], queryFn: api.status }).data?.demo_mode ?? false
  const review = useMutation({
    mutationFn: (approve: boolean) => (approve ? api.approvePolicy : api.rejectPolicy)(version.version, note),
    onSuccess: (v) => {
      toast(v.status === 'active' ? `Version ${v.version} is now in force` : `Version ${v.version} ${v.status}`)
      queryClient.invalidateQueries({ queryKey: ['policy'] })
      queryClient.invalidateQueries({ queryKey: ['policy-versions'] })
    },
    onError: (e) => toast(e instanceof Error ? e.message : 'Could not save', 'error'),
  })
  return (
    <Card>
      <CardHeader title={`Version ${version.version}, waiting for approval`}
        description={<>Proposed by <b>{version.proposed_by}</b> on {fmt.time(version.proposed_at)}, based on version {version.based_on}: “{version.summary}”</>} />
      <CardBody className="space-y-4 pt-0">
        <ul className="list-disc pl-5 text-[13px]">{changesText(active.policy, version.policy).map((c) => <li key={c}>{c}</li>)}</ul>
        {version.preview ? <EffectTable preview={version.preview} /> : <Note>No replay data was available to preview this change.</Note>}
        {isAdmin && (
          <div className="space-y-2">
            <Label htmlFor={`note-${version.version}`}>Review note</Label>
            <Textarea id={`note-${version.version}`} rows={2} value={note} onChange={(e) => setNote(e.target.value)}
              placeholder={own ? 'Why you are withdrawing it' : 'What you checked'} />
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="primary" disabled={demo || own || note.trim().length < 3 || review.isPending} onClick={() => review.mutate(true)}>Approve and put in force</Button>
              <Button disabled={note.trim().length < 3 || review.isPending} onClick={() => review.mutate(false)}>{own ? 'Withdraw' : 'Reject'}</Button>
              {own && <span className="text-xs text-secondary">You proposed this, so a different admin must approve it.</span>}
            </div>
            {demo && <Note>This is the public demo, so a proposal can be reviewed and rejected but not put in force.</Note>}
          </div>
        )}
      </CardBody>
    </Card>
  )
}

function Editor({ state, onDone }: { state: PolicyState; onDone: () => void }) {
  const toast = useToast()
  const queryClient = useQueryClient()
  const [draft, setDraft] = useState<Policy>(() => structuredClone(state.active.policy))
  const [summary, setSummary] = useState('')
  const [preview, setPreview] = useState<PolicyPreview | null>(null)
  const changed = JSON.stringify(draft) !== JSON.stringify(state.active.policy)
  const edit = (next: Policy) => { setDraft(next); setPreview(null) }

  const runPreview = useMutation({ mutationFn: () => api.previewPolicy(draft), onSuccess: setPreview,
    onError: (e) => toast(e instanceof Error ? e.message : 'Preview failed', 'error') })
  const submit = useMutation({
    mutationFn: () => api.proposePolicy(draft, summary),
    onSuccess: (v) => {
      toast(`Version ${v.version} proposed. A second admin must approve it.`)
      queryClient.invalidateQueries({ queryKey: ['policy'] })
      queryClient.invalidateQueries({ queryKey: ['policy-versions'] })
      onDone()
    },
    onError: (e) => toast(e instanceof Error ? e.message : 'Could not propose', 'error'),
  })

  return (
    <Card>
      <CardHeader title="Propose a change" description="Edit a copy of the policy in force. Nothing changes until a second admin approves it." />
      <CardBody className="space-y-5 pt-0">
        <div className="overflow-x-auto rounded-md border"><RulesTable policy={draft} editable onChange={edit} /></div>
        <div className="grid gap-4 md:grid-cols-2">
          {Object.entries(draft.lists).map(([name, items]) => (
            <div key={name} className="space-y-1">
              <Label htmlFor={`list-${name}`}>{name.replace(/_/g, ' ')} (one account per line)</Label>
              <Textarea id={`list-${name}`} rows={3} className="font-mono text-[12px]" value={items.join('\n')}
                onChange={(e) => edit({ ...draft, lists: { ...draft.lists, [name]: e.target.value.split('\n').map((x) => x.trim()).filter(Boolean) } })} />
            </div>
          ))}
        </div>
        <div className="flex flex-wrap gap-4">
          {(['false_block', 'step_up'] as const).map((key) => (
            <div key={key} className="space-y-1">
              <Label htmlFor={`cost-${key}`}>{key === 'false_block' ? 'Cost of blocking a legitimate payment' : 'Cost of a step-up'}</Label>
              <Input id={`cost-${key}`} type="number" min={0.01} step="any" className="w-40" value={draft.costs[key]}
                onChange={(e) => edit({ ...draft, costs: { ...draft.costs, [key]: Number(e.target.value) } })} />
            </div>
          ))}
        </div>
        <div className="flex flex-wrap gap-2">
          <Button disabled={!changed || runPreview.isPending} onClick={() => runPreview.mutate()}>
            <FlaskConical className="h-4 w-4" />{runPreview.isPending ? 'Scoring the replay…' : 'Preview the effect'}
          </Button>
          <Button variant="ghost" disabled={!changed} onClick={() => edit(structuredClone(state.active.policy))}>Start again</Button>
        </div>
        {preview && <EffectTable preview={preview} />}
        <div className="space-y-1">
          <Label htmlFor="summary">What changes and why</Label>
          <Textarea id="summary" rows={2} value={summary} onChange={(e) => setSummary(e.target.value)} />
        </div>
        <div className="flex gap-2">
          <Button variant="primary" disabled={!changed || summary.trim().length < 3 || submit.isPending} onClick={() => submit.mutate()}>
            <Send className="h-4 w-4" />Propose
          </Button>
          <Button variant="ghost" onClick={onDone}>Cancel</Button>
        </div>
      </CardBody>
    </Card>
  )
}

function History({ active }: { active: PolicyVersion }) {
  const { user } = useAuth()
  const toast = useToast()
  const queryClient = useQueryClient()
  const versions = useQuery({ queryKey: ['policy-versions'], queryFn: api.policyVersions })
  const demo = useQuery({ queryKey: ['status'], queryFn: api.status }).data?.demo_mode ?? false
  const [reason, setReason] = useState('')
  const [target, setTarget] = useState<number | null>(null)
  const restore = useMutation({
    mutationFn: () => api.rollbackPolicy(target!, reason),
    onSuccess: (v) => {
      toast(`Version ${v.version} is back in force`)
      setTarget(null); setReason('')
      queryClient.invalidateQueries({ queryKey: ['policy'] })
      queryClient.invalidateQueries({ queryKey: ['policy-versions'] })
    },
    onError: (e) => toast(e instanceof Error ? e.message : 'Could not restore', 'error'),
  })
  return (
    <Card>
      <CardHeader title="History" description="Every version is kept. A version that was in force before can be restored at once: it was approved by two admins already." />
      <Async query={versions} rows={3}>
        {({ versions: rows }) => (
          <div className="overflow-x-auto">
            <Table>
              <thead><tr><Th>Version</Th><Th>Status</Th><Th>Summary</Th><Th>Proposed</Th><Th>Reviewed</Th><Th /></tr></thead>
              <tbody>
                {rows.map((v) => (
                  <tr key={v.version}>
                    <Td className="tabular">{v.version}</Td>
                    <Td><StatusBadge status={v.status} /></Td>
                    <Td className="max-w-sm">{v.summary}</Td>
                    <Td className="whitespace-nowrap">{v.proposed_by}<div className="text-[11px] text-muted">{fmt.time(v.proposed_at)}</div></Td>
                    <Td className="whitespace-nowrap">{v.reviewed_by ?? '–'}{v.review_note && <div className="max-w-56 truncate text-[11px] text-muted" title={v.review_note}>{v.review_note}</div>}</Td>
                    <Td>
                      {user!.role === 'admin' && !demo && v.status === 'superseded' && v.version !== active.version && (
                        <Button size="sm" onClick={() => setTarget(v.version)}><RotateCcw className="h-3.5 w-3.5" />Restore</Button>
                      )}
                    </Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
        )}
      </Async>
      {target !== null && (
        <CardBody className="flex flex-wrap items-end gap-2 border-t">
          <div className="min-w-64 flex-1 space-y-1">
            <Label htmlFor="restore-reason">Why restore version {target}?</Label>
            <Input id="restore-reason" value={reason} onChange={(e) => setReason(e.target.value)} />
          </div>
          <Button variant="primary" disabled={reason.trim().length < 3 || restore.isPending} onClick={() => restore.mutate()}>Restore version {target}</Button>
          <Button variant="ghost" onClick={() => setTarget(null)}>Cancel</Button>
        </CardBody>
      )}
    </Card>
  )
}

export default function PolicyPage() {
  const { user } = useAuth()
  const toast = useToast()
  const query = useQuery({ queryKey: ['policy'], queryFn: api.policy })
  const [editing, setEditing] = useState(false)
  const exportYaml = useMutation({
    mutationFn: api.policyYaml,
    onSuccess: (blob) => {
      const url = URL.createObjectURL(blob)
      const a = Object.assign(document.createElement('a'), { href: url, download: 'decision_policy.yaml' })
      a.click(); URL.revokeObjectURL(url)
    },
    onError: () => toast('Could not export the policy', 'error'),
  })

  return (
    <>
      <PageHeader title="Decision policy"
        description="Rules that run before the model, the lists they use, and the cost assumptions. A rule can only make a decision stricter. Changes need a second admin's approval."
        actions={<>
          <Button onClick={() => exportYaml.mutate()}><Download className="h-4 w-4" />Export YAML</Button>
          {user!.role === 'admin' && !editing && <Button variant="primary" onClick={() => setEditing(true)}>Propose a change</Button>}
        </>} />
      <Async query={query} rows={8}>
        {(state) => (
          <div className="space-y-4">
            <div className="grid gap-4 lg:grid-cols-3">
              <Card className="lg:col-span-2">
                <CardHeader title={`In force: version ${state.active.version}`}
                  description={<>{state.active.summary}. Approved by <b>{state.active.reviewed_by}</b>
                    {state.active.activated_at && <> on {fmt.time(state.active.activated_at)}</>}.</>} />
                <div className="overflow-x-auto"><RulesTable policy={state.active.policy} /></div>
                <CardBody className="grid gap-3 border-t text-[13px] sm:grid-cols-2">
                  {Object.entries(state.active.policy.lists).map(([name, items]) => (
                    <div key={name}>
                      <div className="text-xs font-medium text-muted">{name.replace(/_/g, ' ')}</div>
                      {items.length ? <div className="mt-1 flex flex-wrap gap-1">{items.map((x) => <code key={x} className="rounded bg-surface-2 px-1.5 py-0.5 text-[12px]">{x}</code>)}</div>
                        : <div className="mt-1 text-secondary">empty</div>}
                    </div>
                  ))}
                </CardBody>
              </Card>
              <div className="space-y-4">
                <Card>
                  <CardHeader title="Thresholds" description={state.thresholds.note} />
                  <CardBody className="space-y-2 pt-0 text-[13px]">
                    <div className="flex justify-between"><span>Step-up at or above</span><span className="tabular font-medium">{fmt.threshold(state.thresholds.step_up)}</span></div>
                    <div className="flex justify-between"><span>Block at or above</span><span className="tabular font-medium">{fmt.threshold(state.thresholds.block)}</span></div>
                    <div className="text-xs text-muted">Model {state.thresholds.model}. The model's REVIEW tier is a step-up here.</div>
                  </CardBody>
                </Card>
                <Card>
                  <CardHeader title="Cost assumptions" description="Used to price a change in the preview." />
                  <CardBody className="space-y-2 pt-0 text-[13px]">
                    <div className="flex justify-between"><span>A missed fraud</span><span className="font-medium">its amount</span></div>
                    <div className="flex justify-between"><span>Blocking a legitimate payment</span><span className="tabular font-medium">{state.active.policy.costs.false_block}</span></div>
                    <div className="flex justify-between"><span>A step-up</span><span className="tabular font-medium">{state.active.policy.costs.step_up}</span></div>
                  </CardBody>
                </Card>
              </div>
            </div>
            {state.pending.length > 0
              ? state.pending.map((v) => <Proposal key={v.version} version={v} active={state.active} />)
              : !editing && <Card><EmptyState title="No changes waiting for approval" description={user!.role === 'admin' ? 'Use “Propose a change” to edit a copy of the policy.' : 'Admins propose and approve policy changes.'} /></Card>}
            {editing && <Editor state={state} onDone={() => setEditing(false)} />}
            <History active={state.active} />
          </div>
        )}
      </Async>
    </>
  )
}
