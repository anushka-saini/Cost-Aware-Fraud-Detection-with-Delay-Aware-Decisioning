import { useQuery } from '@tanstack/react-query'
import { CheckCircle2, XCircle } from 'lucide-react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Async, ChartTooltip, Kpi, Legend, LevelBadge, Note, PageHeader } from '@/components/common'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type IeeeCisV2 } from '@/lib/api'
import { cn, fmt } from '@/lib/utils'
import { largeShifts } from './Overview'

const CONDITIONS: Record<string, string> = {
  pr_auc_calibrate_significantly_higher: 'PR-AUC significantly higher than v1 on the calibration days (122–151)',
  pr_auc_test_significantly_higher: 'PR-AUC significantly higher than v1 on the test days (152–182)',
  cost_at_main_cap_not_significantly_higher: 'Cost at the 10% review cap not significantly higher than v1\'s',
}
const pctTick = (v: number) => `${Math.round(v * 100)}%`

function OperatingRates({ data }: { data: IeeeCisV2 }) {
  const rows = data.test_day_curves.by_day.map((d) => ({
    day: d.day, review: d.review_rate, block: d.n_rows ? d.block / d.n_rows : 0, caught: d.n_fraud ? d.fraud_caught / d.n_fraud : 0,
  }))
  return (
    <Card>
      <CardHeader title="Operating rates by day"
        description="Share of each day's transactions sent to review or blocked, and share of its fraud caught, at the registered thresholds."
        action={<Legend items={[{ label: 'Sent to review', color: 'var(--review)' }, { label: 'Blocked', color: 'var(--block)' }, { label: 'Fraud caught', color: 'var(--series-1)' }]} />} />
      <CardBody>
        <div className="h-64">
          <ResponsiveContainer>
            <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="day" tickLine={false} axisLine={false} minTickGap={24}
                label={{ value: 'Day', position: 'insideBottom', offset: -2, fontSize: 11 }} height={32} />
              <YAxis domain={[0, 1]} tickFormatter={pctTick} tickLine={false} axisLine={false} width={44}
                label={{ value: 'Share', angle: -90, position: 'insideLeft', fontSize: 11 }} />
              <Tooltip cursor={{ stroke: 'var(--text-muted)', strokeDasharray: '3 3' }}
                content={<ChartTooltip labelFormatter={(l) => `Day ${l}`} formatter={(v) => fmt.pct(v, 1)} />} />
              <Line dataKey="review" name="Sent to review" stroke="var(--review)" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line dataKey="block" name="Blocked" stroke="var(--block)" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line dataKey="caught" name="Fraud caught" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </CardBody>
    </Card>
  )
}

function Body({ data }: { data: IeeeCisV2 }) {
  const t = data.test_days
  const drift = t.drift_top_features
  const shifted = largeShifts(data)
  const v2 = t.under_v2_costs[`cap_${t.main_review_cap}`].v2
  const blocked = data.test_day_curves.by_day.reduce((sum, d) => sum + d.block, 0)
  const registered = t.registration.registered
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Kpi label="Drift status" value={<LevelBadge level={shifted.length ? 'warning' : 'ok'} />}
          hint={`${shifted.length} of ${drift.features.length} top inputs with PSI above 0.25`} />
        <Kpi label="Review rate" value={fmt.pct(v2.review_rate)} hint={`days ${t.days[0]}–${t.days[1]}; thresholds set to review at most ${fmt.pct(t.main_review_cap, 0)} on days 122–151`} />
        <Kpi label="Block rate" value={fmt.pct(blocked / t.n_rows, 3)} hint={`${fmt.int(blocked)} transactions`} />
        <Kpi label="Fraud caught" value={fmt.pct(v2.recall, 1)} hint={`${fmt.int(v2.fraud_caught)} of ${fmt.int(v2.n_fraud)}`} />
      </div>

      <OperatingRates data={data} />

      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader title="Input drift: the model's most used inputs"
            description={`Population Stability Index of present values, days ${drift.reference_days[0]}–${drift.reference_days[1]} against ${t.days[0]}–${t.days[1]}, and how often each is missing.`} />
          <div className="max-h-[28rem] overflow-auto">
            <Table>
              <thead><tr><Th>Input</Th><Th className="text-right">PSI</Th><Th className="text-right">Missing before</Th><Th className="text-right">Missing now</Th></tr></thead>
              <tbody>
                {[...drift.features].sort((a, b) => b.psi_of_present_values - a.psi_of_present_values).map((f) => (
                  <tr key={f.feature}>
                    <Td className="font-mono text-xs break-all">{f.feature}</Td>
                    <Td className={cn('tabular text-right', f.psi_of_present_values > 0.25 ? 'text-block-ink' : f.psi_of_present_values > 0.1 ? 'text-review-ink' : '')}>
                      {f.psi_of_present_values.toFixed(3)}
                    </Td>
                    <Td className="tabular text-right text-secondary">{fmt.pct(f.missing_share_reference, 1)}</Td>
                    <Td className="tabular text-right text-secondary">{fmt.pct(f.missing_share_test, 1)}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
          <CardBody className="pt-2 text-xs text-muted">
            PSI above 0.10 is a warning, above 0.25 an alert. Counts of earlier rows and dates grow with time, so their PSI is high by design.
          </CardBody>
        </Card>

        <div className="space-y-4">
          <Card>
            <CardHeader title="PR-AUC by week" description="Each week of the test days scored separately, v2 against v1." />
            <Table>
              <thead><tr><Th>Days</Th><Th className="text-right">Transactions</Th><Th className="text-right">Fraud</Th><Th className="text-right">v2</Th><Th className="text-right">v1</Th></tr></thead>
              <tbody>
                {t.pr_auc_by_week.map((w) => (
                  <tr key={w.days[0]}>
                    <Td>{w.days[0]}–{w.days[1]}</Td>
                    <Td className="tabular text-right">{fmt.int(w.n_rows)}</Td>
                    <Td className="tabular text-right">{fmt.int(w.n_fraud)}</Td>
                    <Td className="tabular text-right">{fmt.score(w.v2_pr_auc)}</Td>
                    <Td className="tabular text-right text-secondary">{fmt.score(w.v1_pr_auc)}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </Card>

          <Card>
            <CardHeader title="Retraining gate: v2's registration"
              description="v2 could replace v1 only if every condition held. Set before the test days were scored." />
            <CardBody className="space-y-2 pt-2">
              {Object.entries(t.registration.conditions).map(([key, passed]) => (
                <div key={key} className="flex items-start gap-2 text-[13px]">
                  {passed ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-allow" aria-hidden="true" />
                    : <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-block" aria-hidden="true" />}
                  <span>{CONDITIONS[key] ?? key}<span className="sr-only">{passed ? ': met' : ': not met'}</span></span>
                </div>
              ))}
              <p className={cn('rounded-md border px-3 py-2 text-[13px] font-medium',
                registered ? 'border-allow/30 bg-allow-soft text-allow-ink' : 'border-review/40 bg-review-soft text-review-ink')}>
                {registered ? 'Registered as fraud_scorer/ieee_cis/v2.' : 'Not registered: v1 stays.'}
              </p>
            </CardBody>
          </Card>
        </div>
      </div>
    </div>
  )
}

export default function IeeeMonitoring() {
  const query = useQuery({ queryKey: ['ieee-cis-v2'], queryFn: api.ieeeCisV2, staleTime: Infinity })
  return (
    <>
      <PageHeader title="Model monitoring"
        description="Whether IEEE-CIS v2's inputs on the test days still look like its training days, how its decision rates moved day by day, and the gate it passed to replace v1." />
      <Async query={query} rows={6} loading="Loading model v2's monitoring results">
        {(data) => data.available ? <Body data={data} />
          : <Note tone="warning">Result sections are missing: {data.missing_sections?.join(', ')}.</Note>}
      </Async>
    </>
  )
}
