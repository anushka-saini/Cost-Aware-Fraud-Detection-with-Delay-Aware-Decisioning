import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Check, CornerUpRight, X } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Async, EmptyState, PageHeader } from '@/components/common'
import { LOADING_NOTE, LocalOnly } from '@/components/LocalOnly'
import { ScoreScale } from '@/components/ScoreScale'
import { ShapWaterfall } from '@/components/ShapWaterfall'
import { Button, Card, CardBody, CardHeader, Table, Td, Textarea, Th } from '@/components/ui'
import { api, type IeeeCase } from '@/lib/api'
import { IeeeTierBadge, TruthCell } from '@/lib/ieeeTier'
import { useToast } from '@/lib/toast'
import { cn, fmt } from '@/lib/utils'

type Action = 'approve' | 'decline' | 'escalate'
const DONE: Record<Action, string> = { approve: 'approved', decline: 'declined', escalate: 'escalated' }

const Field = ({ label, children }: { label: string; children: ReactNode }) => (
  <div className="flex items-baseline justify-between gap-4 border-b py-1.5 last:border-0">
    <dt className="text-[13px] text-muted">{label}</dt>
    <dd className="tabular text-right text-[13px]">{children}</dd>
  </div>
)

function Decision({ data }: { data: IeeeCase }) {
  const client = useQueryClient()
  const navigate = useNavigate()
  const toast = useToast()
  const [note, setNote] = useState('')
  const decide = useMutation({
    mutationFn: (action: Action) => api.ieeeDecide(data.transaction_id, action, note.trim()),
    onSuccess: (_, action) => {
      toast(`Transaction ${data.transaction_id} ${DONE[action]}`)
      setNote('')
      client.invalidateQueries({ queryKey: ['ieee-case', data.transaction_id] })
      client.invalidateQueries({ queryKey: ['ieee-queue'] })
    },
  })
  const ready = note.trim().length >= 3
  const last = data.decisions.at(-1)
  return (
    <Card>
      <CardHeader title="Decision" description="A note is required. Decisions are kept on this computer only." />
      <CardBody className="space-y-3">
        {last && <p className="text-[13px] text-secondary">Last: {DONE[last.action as Action] ?? last.action} by {last.actor}, {fmt.time(last.created_at)}.</p>}
        <Textarea aria-label="Note" placeholder="Why? Required for a decision." value={note} onChange={(e) => setNote(e.target.value)} />
        {decide.error && <div role="alert" className="text-[13px] text-block-ink">{decide.error.message}</div>}
        <div className="grid grid-cols-3 gap-2">
          <Button variant="allow" disabled={!ready || decide.isPending} onClick={() => decide.mutate('approve')}><Check className="h-4 w-4" />Approve</Button>
          <Button variant="block" disabled={!ready || decide.isPending} onClick={() => decide.mutate('decline')}><X className="h-4 w-4" />Decline</Button>
          <Button variant="review" disabled={!ready || decide.isPending} onClick={() => decide.mutate('escalate')}><CornerUpRight className="h-4 w-4" />Escalate</Button>
        </div>
        {decide.isSuccess && (
          <button type="button" className="text-xs text-accent hover:underline" onClick={() => navigate('/queue')}>Saved. Back to the queue</button>
        )}
      </CardBody>
    </Card>
  )
}

// Many inputs share one plain-words label (Vesta's V columns, say); those rows lead with the column's name.
function namedContributions(explanation: IeeeCase['explanation']) {
  const uses = new Map<string, number>()
  for (const c of explanation.contributions) uses.set(c.label, (uses.get(c.label) ?? 0) + 1)
  return { ...explanation, contributions: explanation.contributions.map((c) => (uses.get(c.label)! > 1 ? { ...c, label: `${c.feature}: ${c.label}` } : c)) }
}

function CaseBody({ data }: { data: IeeeCase }) {
  return (
    <>
      <PageHeader title={`Transaction ${data.transaction_id}`}
        description={<span className="inline-flex flex-wrap items-center gap-2"><IeeeTierBadge tier={data.tier} />
          <span>IEEE-CIS, day {data.day}, replay position {fmt.int(data.position + 1)}</span></span>} />
      <div className="grid gap-4 xl:grid-cols-3">
        <div className="space-y-4 xl:col-span-2">
          <Card>
            <CardHeader title="Fraud probability" description={`Model ${data.model}, calibrated on days 122–151`} />
            <CardBody>
              <div className="tabular text-3xl font-semibold tracking-tight">{fmt.probability(data.fraud_probability)}</div>
              <ScoreScale value={data.fraud_probability} tReview={data.thresholds.t_review} tBlock={data.thresholds.t_block} />
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Why it was flagged" description="How each input moved this transaction's score away from the average one." />
            <CardBody>
              <ShapWaterfall explanation={namedContributions(data.explanation)} source="from the blend's LightGBM member, first seed" />
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="The card's earlier transactions"
              description={`Most recent first, for card ${data.card}. Labels younger than 30 days are not known yet, as in real use.`} />
            <CardBody className="pt-2">
              {data.card_history.length === 0 ? <EmptyState title="No earlier transactions" description="This is the first time this card appears." /> : (
                <Table>
                  <thead><tr><Th>Transaction</Th><Th className="text-right">Day</Th><Th>Product</Th><Th className="text-right">Amount</Th><Th>Label</Th></tr></thead>
                  <tbody>
                    {data.card_history.map((h) => (
                      <tr key={h.transaction_id}>
                        <Td className="tabular text-secondary">{h.transaction_id}</Td>
                        <Td className="tabular text-right text-secondary">{h.day}</Td>
                        <Td className="text-secondary">{h.product}</Td>
                        <Td className="tabular text-right">{fmt.money(h.amount)}</Td>
                        <Td className={cn(h.label === 'fraud' ? 'font-medium text-block-ink' : 'text-muted')}>{h.label}</Td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              )}
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Decisions" description="Everything recorded about this transaction on this computer." />
            <CardBody className="pt-2">
              {data.decisions.length === 0 ? <div className="py-3 text-[13px] text-muted">No decision yet.</div> : (
                <Table>
                  <thead><tr><Th>When</Th><Th>Action</Th><Th>By</Th><Th>Note</Th></tr></thead>
                  <tbody>
                    {data.decisions.map((d) => (
                      <tr key={d.id}>
                        <Td className="tabular whitespace-nowrap text-secondary">{fmt.time(d.created_at)}</Td>
                        <Td>{d.action}</Td>
                        <Td className="text-secondary">{d.actor} <span className="text-muted">({d.role})</span></Td>
                        <Td className="text-secondary">{d.note}</Td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              )}
            </CardBody>
          </Card>
        </div>

        <div className="space-y-4">
          <Decision data={data} />
          <Card>
            <CardHeader title="Transaction" />
            <CardBody className="pt-2">
              <dl>
                <Field label="Amount"><span className="font-semibold">{fmt.money(data.amount)}</span></Field>
                <Field label="Product">{data.product}</Field>
                <Field label="Day">{data.day}</Field>
                <Field label="Card"><span className="font-mono text-xs">{data.card}</span></Field>
                <Field label="Truth"><TruthCell fraud={data.actual_fraud} /></Field>
              </dl>
            </CardBody>
          </Card>
          <Card>
            <CardHeader title="Similar past cases" description="Days 122–151: same product, half to twice the amount, closest probability." />
            <CardBody className="pt-2">
              {data.similar_cases.length === 0 ? <div className="py-3 text-[13px] text-muted">No earlier transactions like this one.</div> : (
                <ul className="divide-y">
                  {data.similar_cases.map((c) => (
                    <li key={c.transaction_id} className="flex items-center justify-between gap-2 py-2 text-[13px]">
                      <span className="tabular">{c.transaction_id} · day {c.day} · {fmt.money(c.amount)}</span>
                      <span className="flex items-center gap-2">
                        <span className="tabular text-muted">{fmt.probability(c.fraud_probability)}</span>
                        <span className={cn(c.label === 'fraud' ? 'font-medium text-block-ink' : 'text-muted')}>{c.label}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </CardBody>
          </Card>
        </div>
      </div>
    </>
  )
}

function Loaded() {
  const id = Number(useParams().id)
  const query = useQuery({ queryKey: ['ieee-case', id], queryFn: () => api.ieeeCase(id), enabled: Number.isFinite(id) })
  return <Async query={query} rows={8} loading={LOADING_NOTE}>{(data) => <CaseBody data={data} />}</Async>
}

export default function IeeeCasePage() {
  return (
    <>
      <Link to="/queue" className="mb-3 inline-flex items-center gap-1 text-[13px] text-secondary hover:text-text"><ArrowLeft className="h-3.5 w-3.5" />Review queue</Link>
      <LocalOnly title="IEEE-CIS case"><Loaded /></LocalOnly>
    </>
  )
}
