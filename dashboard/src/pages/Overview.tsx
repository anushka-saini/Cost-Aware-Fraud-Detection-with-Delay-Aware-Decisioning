import { useQuery } from '@tanstack/react-query'
import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Async, ChartTooltip, EmptyState, Kpi, Legend, LevelBadge, PageHeader, Sparkline } from '@/components/common'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api } from '@/lib/api'
import { fmt } from '@/lib/utils'

const TIER_SERIES = [
  { key: 'ALLOW', label: 'Allow', color: 'var(--allow)' },
  { key: 'REVIEW', label: 'Review', color: 'var(--review)' },
  { key: 'BLOCK', label: 'Block', color: 'var(--block)' },
] as const

const EVENT_LABEL: Record<string, string> = {
  'assessment.block': 'Transaction blocked',
  'case.escalate': 'Case escalated',
  'model.activate': 'Serving model changed',
  'thresholds.propose': 'Threshold change proposed',
}

// Cost avoided on the held-out days, against two fair alternatives: the best
// hand-written rule (picked on days 5-10) and sending everything to review.
// Blocking nothing is only a footnote, because no one would do that.
// All figures are read from results/metrics.json (scripts/final_test.py and
// scripts/rule_baselines.py).
function CostAvoided() {
  const query = useQuery({ queryKey: ['results-final-model'], queryFn: api.finalModel, staleTime: Infinity })
  const data = query.data?.available ? query.data : null
  const label = 'Cost avoided vs best rule'
  if (!data) return <Kpi label={label} value="–" hint={query.isPending ? 'loading…' : 'held-out results not available'} />
  const held = data.held_out
  const v3 = held.v3.total_cost
  const best = data.rules?.rules.find((r) => r.key === data.rules?.best_rule)
  const everything = held.baselines.review_everything
  return (
    <Kpi label={label} value={<span className="text-lg">{best ? fmt.int(best.days_14_16.total_cost - v3) : '–'}</span>}
      hint={<>
        <span className="block">vs review everything: <span className="tabular font-medium text-text">{fmt.int(everything - v3)}</span></span>
        <span className="block">Days {held.days[0]}–{held.days[held.days.length - 1]}: model v3 {fmt.int(v3)}{best && <>, best rule {fmt.int(best.days_14_16.total_cost)}</>}.{' '}
          <Link to="/models" className="text-accent hover:underline">Model lab</Link></span>
        <span className="mt-1 block text-[11px] text-muted">vs blocking nothing: {fmt.money(held.baselines.block_nothing - v3)}</span>
      </>} />
  )
}

const share = (part: number, whole: number) => (whole ? part / whole : null)

// What a fraud manager watches: money saved and at risk, customer friction,
// analyst load and speed. Each figure's exact definition comes from the API.
function BusinessKpis() {
  const query = useQuery({ queryKey: ['kpis'], queryFn: api.kpis, refetchInterval: 15_000 })
  return (
    <Async query={query} rows={2}>
      {(k) => {
        const tiles = [
          { label: 'Fraud loss prevented', value: fmt.money(k.fraud_loss_prevented.value), hint: 'confirmed fraud that was stopped', definition: k.fraud_loss_prevented.definition },
          { label: 'Money at risk in the queue', value: fmt.money(k.money_at_risk_in_queue.value),
            hint: `${fmt.int(k.money_at_risk_in_queue.cases)} ${k.money_at_risk_in_queue.cases === 1 ? 'case' : 'cases'} waiting`, definition: k.money_at_risk_in_queue.definition },
          { label: 'Step-up rate', value: fmt.pct(k.step_up_rate.value),
            hint: k.step_up_outcomes.settled ? `${fmt.pct(k.step_up_outcomes.pass_rate, 0)} of ${fmt.int(k.step_up_outcomes.settled)} codes entered correctly` : `${fmt.int(k.step_up_rate.count)} of ${fmt.int(k.step_up_rate.of)} payments`,
            definition: k.step_up_rate.definition },
          { label: 'False-block rate', value: fmt.pct(k.false_block_rate.value),
            hint: k.false_block_rate.of ? `${fmt.int(k.false_block_rate.count)} of ${fmt.int(k.false_block_rate.of)} blocks with a known outcome` : 'no blocked payment with a known outcome yet',
            definition: k.false_block_rate.definition },
          { label: 'Analyst workload', value: `${fmt.int(k.analyst_workload.value)} open`,
            hint: `${fmt.int(k.analyst_workload.decided_last_24h)} closed in 24h${k.analyst_workload.per_analyst_last_24h != null ? `, ${k.analyst_workload.per_analyst_last_24h.toFixed(1)} per analyst` : ''}`,
            definition: k.analyst_workload.definition },
          { label: 'p95 decision time', value: k.p95_decision_ms.value == null ? '–' : `${Math.round(k.p95_decision_ms.value)} ms`,
            hint: k.p95_decision_ms.count ? `${fmt.int(k.p95_decision_ms.count)} API decisions, ${k.p95_decision_ms.window}` : 'no API decisions yet',
            definition: k.p95_decision_ms.definition },
        ]
        return (
          <div>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-3 xl:grid-cols-6">
              {tiles.map((t) => <Kpi key={t.label} label={t.label} value={<span className="text-lg">{t.value}</span>} hint={t.hint} />)}
            </div>
            <details className="mt-2 text-xs text-secondary">
              <summary className="cursor-pointer select-none">How these are counted ({fmt.int(k.scored_payments)} scored payments)</summary>
              <dl className="mt-2 grid gap-x-6 gap-y-1 md:grid-cols-2">
                {tiles.map((t) => <div key={t.label}><dt className="inline font-medium text-text">{t.label}: </dt><dd className="inline">{t.definition}</dd></div>)}
              </dl>
            </details>
          </div>
        )
      }}
    </Async>
  )
}

export default function Overview() {
  const query = useQuery({ queryKey: ['overview'], queryFn: api.overview, refetchInterval: 15_000 })

  return (
    <>
      <PageHeader title="Overview" description="What the scoring service has done, what is waiting for a person, and whether the model's inputs still look like its training data." />
      <Async query={query} rows={6}>
        {({ kpis, scored_by_hour, tier_mix, drift_alerts, recent_events }) => {
          const batchTotal = (b: (typeof tier_mix)[number]) => b.ALLOW + b.REVIEW + b.BLOCK
          return (
          <div className="space-y-4">
            <BusinessKpis />
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-3 xl:grid-cols-6">
              <Kpi label="Scored, last 24 hours" value={fmt.int(kpis.scored_last_24h)} hint={`${fmt.int(kpis.scored_total)} in total; line: per hour`}>
                <Sparkline values={scored_by_hour} label="Transactions scored per hour, last 24 hours" format={(v) => `${fmt.int(v)} scored in this hour`} />
              </Kpi>
              <Kpi label="Block rate" value={fmt.pct(kpis.block_rate)} hint="last 24 hours; line: per batch of scored transactions">
                <Sparkline values={tier_mix.map((b) => share(b.BLOCK, batchTotal(b)))} label="Block rate per batch" format={(v) => `${fmt.pct(v)} blocked in this batch`} />
              </Kpi>
              <Kpi label="Review queue" value={fmt.int(kpis.review_queue)}
                hint={kpis.review_queue ? `oldest waiting ${fmt.duration(kpis.oldest_open_case_seconds)}` : 'nothing waiting'}>
                {kpis.escalated > 0 && <div className="mt-1 text-xs text-review-ink">{kpis.escalated} escalated to an admin</div>}
                <Sparkline values={tier_mix.map((b) => share(b.REVIEW, batchTotal(b)))} label="Share sent to review per batch" format={(v) => `${fmt.pct(v)} sent to review in this batch`} />
              </Kpi>
              <Kpi label="Override rate" value={fmt.pct(kpis.override_rate, 1)} hint="customers who proceeded after a warning" />
              <CostAvoided />
              <Kpi label="Drift status" value={<LevelBadge level={kpis.drift_status} />}
                hint={<Link to="/monitoring" className="text-accent hover:underline">{drift_alerts.length} flagged inputs</Link>} />
            </div>

            <div className="grid gap-4 xl:grid-cols-3">
              <Card className="xl:col-span-2">
                <CardHeader title="Decision mix over time"
                  description="Each bar is a consecutive batch of scored transactions, oldest on the left. Allowed transactions are left out so the two tiers that need attention are readable."
                  action={<Legend items={TIER_SERIES.slice(1).map((s) => ({ label: s.label, color: s.color }))} />} />
                <CardBody>
                  {tier_mix.length === 0 ? (
                    <EmptyState title="Nothing scored yet" description="Start the live feed to replay held-out transactions through the model."
                      action={<Link to="/live" className="text-[13px] text-accent hover:underline">Open the live feed</Link>} />
                  ) : (
                    <div className="h-64">
                      <ResponsiveContainer>
                        <BarChart data={tier_mix.map((b) => ({ ...b, label: `${b.from}–${b.to}` }))} barCategoryGap={2}>
                          <CartesianGrid vertical={false} />
                          <XAxis dataKey="label" tickLine={false} axisLine={false} interval="preserveStartEnd" minTickGap={40} />
                          <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={32} />
                          <Tooltip cursor={{ fill: 'var(--surface-2)' }}
                            content={<ChartTooltip labelFormatter={(l) => `Transactions ${l}`} formatter={(v) => fmt.int(v)} />} />
                          <Bar dataKey="REVIEW" name="Review" stackId="t" fill="var(--review)" stroke="var(--surface)" strokeWidth={1} isAnimationActive={false} />
                          <Bar dataKey="BLOCK" name="Block" stackId="t" fill="var(--block)" stroke="var(--surface)" strokeWidth={1} radius={[3, 3, 0, 0]} isAnimationActive={false} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </CardBody>
              </Card>

              <Card>
                <CardHeader title="Drift alerts" description="Inputs or scores whose distribution has moved away from the training window."
                  action={<Link to="/monitoring" className="inline-flex items-center gap-1 text-xs text-accent hover:underline">Details<ArrowRight className="h-3 w-3" /></Link>} />
                <CardBody className="pt-2">
                  {drift_alerts.length === 0 ? <EmptyState title="No drift alerts" /> : (
                    <Table>
                      <thead><tr><Th>Input and period</Th><Th className="text-right">PSI</Th></tr></thead>
                      <tbody>
                        {drift_alerts.map((a) => (
                          <tr key={`${a.period}-${a.name}`}>
                            <Td>
                              <div className="font-mono text-xs break-all">{a.name}</div>
                              <div className="text-xs text-muted">{a.period.replace('_', ' ')}</div>
                            </Td>
                            <Td className="text-right">
                              <div className="tabular">{a.value.toFixed(3)}</div>
                              <div className="mt-1"><LevelBadge level={a.level} /></div>
                            </Td>
                          </tr>
                        ))}
                      </tbody>
                    </Table>
                  )}
                </CardBody>
              </Card>
            </div>

            <Card>
              <CardHeader title="Recent events" description="Blocks, escalations, model changes and threshold proposals."
                action={<Link to="/settings?tab=audit" className="inline-flex items-center gap-1 text-xs text-accent hover:underline">Audit log<ArrowRight className="h-3 w-3" /></Link>} />
              <CardBody className="pt-2">
                {recent_events.length === 0 ? <EmptyState title="No events yet" /> : (
                  <Table>
                    <thead><tr><Th>When</Th><Th>Event</Th><Th>By</Th><Th>Detail</Th></tr></thead>
                    <tbody>
                      {recent_events.map((e) => (
                        <tr key={e.id}>
                          <Td className="tabular whitespace-nowrap text-secondary">{fmt.time(e.at)}</Td>
                          <Td>{EVENT_LABEL[e.action] ?? e.action}</Td>
                          <Td className="text-secondary">{e.actor}</Td>
                          <Td className="tabular text-secondary">
                            {typeof e.detail.amount === 'number' && <>amount {fmt.money(e.detail.amount)} </>}
                            {typeof e.detail.fraud_probability === 'number' && <>· probability {fmt.probability(e.detail.fraud_probability)} </>}
                            {typeof e.detail.reason === 'string' && e.detail.reason}
                            {typeof e.detail.rationale === 'string' && e.detail.rationale}
                          </Td>
                        </tr>
                      ))}
                    </tbody>
                  </Table>
                )}
              </CardBody>
            </Card>
          </div>
          )
        }}
      </Async>
    </>
  )
}
