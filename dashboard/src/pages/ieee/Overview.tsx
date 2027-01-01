import { useQuery } from '@tanstack/react-query'
import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Async, ChartTooltip, Kpi, Legend, LevelBadge, Note, PageHeader } from '@/components/common'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type IeeeCisV2 } from '@/lib/api'
import { fmt } from '@/lib/utils'

const PSI_LARGE = 0.25

export function largeShifts(data: IeeeCisV2) {
  return data.test_days.drift_top_features.features.filter((f) => f.psi_of_present_values > PSI_LARGE)
}

function Body({ data }: { data: IeeeCisV2 }) {
  const test = data.test_days
  const cap = `cap_${test.main_review_cap}`
  const v2 = test.under_v2_costs[cap].v2
  const rule = test.under_v2_costs[cap][test.best_rule]
  const days = data.test_day_curves.by_day
  const shifted = largeShifts(data)
  const drift = test.drift_top_features
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-3 xl:grid-cols-6">
        <Kpi label="Fraud caught" value={<span className="text-lg">{fmt.pct(v2.recall, 1)}</span>}
          hint={`${fmt.int(v2.fraud_caught)} of ${fmt.int(v2.n_fraud)} frauds, reviewed or blocked`} />
        <Kpi label="Saved against the best rule" value={<span className="text-lg">{fmt.money(rule.total_cost - v2.total_cost)}</span>}
          hint={`cost ${fmt.money(v2.total_cost)}, rule ${fmt.money(rule.total_cost)}`} />
        <Kpi label="Review rate" value={<span className="text-lg">{fmt.pct(v2.review_rate)}</span>}
          hint={`cap ${fmt.pct(test.main_review_cap, 0)}, set on days 122–151`} />
        <Kpi label="Wrongful blocks" value={<span className="text-lg">{fmt.int(v2.legit_blocked)}</span>}
          hint={`of ${fmt.int(test.n_rows - test.n_fraud)} legitimate transactions`} />
        <Kpi label="PR-AUC" value={<span className="text-lg">{fmt.score(test.ranking.v2.pr_auc.pr_auc)}</span>}
          hint={`v1: ${fmt.score(test.ranking.v1.pr_auc.pr_auc)}`} />
        <Kpi label="Drift status" value={<LevelBadge level={shifted.length ? 'warning' : 'ok'} />}
          hint={<Link to="/monitoring" className="text-accent hover:underline">{shifted.length} of {drift.features.length} top inputs shifted</Link>} />
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader title="Decision mix by day"
            description="Days 152–182 at the 10% review cap. Approved transactions are left out so the two tiers that need attention are readable."
            action={<Legend items={[{ label: 'Review', color: 'var(--review)' }, { label: 'Block', color: 'var(--block)' }]} />} />
          <CardBody>
            <div className="h-64">
              <ResponsiveContainer>
                <BarChart data={days} barCategoryGap={2}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="day" tickLine={false} axisLine={false} interval="preserveStartEnd" minTickGap={24}
                    label={{ value: 'Day', position: 'insideBottom', offset: -2, fontSize: 11 }} height={32} />
                  <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={40}
                    label={{ value: 'Transactions', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                  <Tooltip cursor={{ fill: 'var(--surface-2)' }}
                    content={<ChartTooltip labelFormatter={(l) => `Day ${l}`} formatter={(v) => fmt.int(v)} />} />
                  <Bar dataKey="review" name="Review" stackId="t" fill="var(--review)" stroke="var(--surface)" strokeWidth={1} isAnimationActive={false} />
                  <Bar dataKey="block" name="Block" stackId="t" fill="var(--block)" stroke="var(--surface)" strokeWidth={1} radius={[3, 3, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardBody>
        </Card>

        <Card>
          <CardHeader title="Largest input shifts" description={`Days ${drift.reference_days[0]}–${drift.reference_days[1]} against 152–182, among the inputs the model uses most.`}
            action={<Link to="/monitoring" className="inline-flex items-center gap-1 text-xs text-accent hover:underline">Details<ArrowRight className="h-3 w-3" /></Link>} />
          <CardBody className="pt-2">
            <Table>
              <thead><tr><Th>Input</Th><Th className="text-right">PSI</Th></tr></thead>
              <tbody>
                {[...drift.features].sort((a, b) => b.psi_of_present_values - a.psi_of_present_values).slice(0, 6).map((f) => (
                  <tr key={f.feature}>
                    <Td className="font-mono text-xs break-all">{f.feature}</Td>
                    <Td className="tabular text-right">{f.psi_of_present_values.toFixed(3)}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
            <p className="mt-2 text-xs text-muted">Counts of earlier rows and dates grow with time, so their PSI is high by design.</p>
          </CardBody>
        </Card>
      </div>
    </div>
  )
}

export default function IeeeOverview() {
  const query = useQuery({ queryKey: ['ieee-cis-v2'], queryFn: api.ieeeCisV2, staleTime: Infinity })
  return (
    <>
      <PageHeader title="Overview"
        description="IEEE-CIS model v2 on days 152–182, scored once and recorded. IEEE-CIS is not served live; on a computer with the data, the Live feed replays these days." />
      <Async query={query} rows={6}>
        {(data) => data.available ? <Body data={data} />
          : <Note tone="warning">Result sections are missing: {data.missing_sections?.join(', ')}.</Note>}
      </Async>
    </>
  )
}
