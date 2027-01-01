import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Async, ChartTooltip, Legend, Note, PageHeader } from '@/components/common'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type CardAgeGroup, type ResultsComparison } from '@/lib/api'
import { useDataset } from '@/lib/dataset'
import { caughtShare, costsText, intervalText, prChartRows, type ResultModel, savedVsRule } from '@/lib/results'
import { cn, fmt } from '@/lib/utils'

const COLOURS: Record<string, string> = {
  paysim_v3: 'var(--series-1)',
  ieee_cis_v1: 'var(--series-4)',
  ieee_cis_v2: 'var(--series-2)',
}

const pctTick = (v: number) => `${Math.round(v * 100)}%`

function SideBySide({ models, chosen }: { models: ResultModel[]; chosen: string }) {
  const rows: { label: string; cell: (m: ResultModel) => string }[] = [
    { label: 'Test days', cell: (m) => `${m.days[0]}–${m.days[1]}` },
    { label: 'Transactions (fraud)', cell: (m) => `${fmt.int(m.n_rows)} (${fmt.int(m.n_fraud)})` },
    { label: 'PR-AUC [95% CI]', cell: (m) => intervalText(m.pr_auc) },
    { label: 'ROC-AUC [95% CI]', cell: (m) => intervalText(m.roc_auc) },
    { label: 'Total cost', cell: (m) => fmt.money(m.total_cost) },
    { label: 'Best rule\'s cost', cell: (m) => fmt.money(m.best_rule.total_cost) },
    { label: 'Saved against the best rule', cell: (m) => fmt.money(savedVsRule(m)) },
    { label: 'Fraud caught', cell: (m) => `${fmt.int(m.fraud_caught)} of ${fmt.int(m.n_fraud)} (${fmt.pct(caughtShare(m), 1)})` },
    { label: 'Review rate', cell: (m) => fmt.pct(m.review_rate) },
    { label: 'Wrongful blocks', cell: (m) => fmt.int(m.legit_blocked) },
  ]
  return (
    <Card>
      <CardHeader title="Three models on their test days"
        description="Each column was scored once on days its model never saw, at the thresholds chosen beforehand. The review rate counts every transaction." />
      <div className="overflow-x-auto">
        <Table>
          <thead>
            <tr>
              <Th />
              {models.map((m) => (
                <Th key={m.key} className={cn('text-right', m.dataset === chosen && 'text-text')}>{m.label}</Th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.label}>
                <Td className="text-secondary">{row.label}</Td>
                {models.map((m) => <Td key={m.key} className="tabular text-right">{row.cell(m)}</Td>)}
              </tr>
            ))}
          </tbody>
        </Table>
      </div>
      <CardBody className="space-y-1 pt-2 text-xs text-secondary">
        {models.map((m) => <p key={m.key}><span className="font-medium text-text">{m.label}</span> costs: {costsText(m)}.</p>)}
      </CardBody>
    </Card>
  )
}

function PrCurves({ models, note }: { models: ResultModel[]; note: string }) {
  const rows = prChartRows(models)
  return (
    <Card>
      <CardHeader title="Precision against recall" description={`On each model's test days; ${note}.`} />
      <CardBody className="pt-0">
        <Legend items={models.map((m) => ({ label: m.label, color: COLOURS[m.key] }))} />
        <div className="mt-2 h-72">
          <ResponsiveContainer>
            <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="recall" type="number" domain={[0, 1]} tickFormatter={pctTick} tickLine={false} axisLine={false}
                label={{ value: 'Recall (share of fraud caught)', position: 'insideBottom', offset: -2, fontSize: 11 }} height={36} />
              <YAxis domain={[0, 1]} tickFormatter={pctTick} tickLine={false} axisLine={false} width={44}
                label={{ value: 'Precision', angle: -90, position: 'insideLeft', fontSize: 11 }} />
              <Tooltip cursor={{ stroke: 'var(--text-muted)', strokeDasharray: '3 3' }}
                content={<ChartTooltip labelFormatter={(v) => `Recall ${pctTick(Number(v))}`} formatter={(v) => `${(v * 100).toFixed(1)}% precision`} />} />
              {models.map((m) => (
                <Line key={m.key} dataKey={m.key} name={m.label} stroke={COLOURS[m.key]} strokeWidth={2} dot={false} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </CardBody>
    </Card>
  )
}

function CostAgainstRule({ models }: { models: ResultModel[] }) {
  const rows = models.map((m) => ({ label: m.label, model: m.total_cost, rule: m.best_rule.total_cost }))
  return (
    <Card>
      <CardHeader title="Cost against the best rule" description="Total cost on the test days, under each model's own costs." />
      <CardBody className="pt-0">
        <Legend items={[{ label: 'Model', color: 'var(--series-1)' }, { label: 'Best hand-written rule', color: 'var(--text-muted)' }]} />
        <div className="mt-2 h-72">
          <ResponsiveContainer>
            <BarChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 8 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="label" tickLine={false} axisLine={false} />
              <YAxis tickFormatter={(v) => fmt.compact(v)} tickLine={false} axisLine={false} width={48}
                label={{ value: 'Total cost', angle: -90, position: 'insideLeft', fontSize: 11 }} />
              <Tooltip cursor={{ fill: 'var(--surface-2)' }} content={<ChartTooltip formatter={(v) => fmt.money(v)} />} />
              <Bar dataKey="model" name="Model" fill="var(--series-1)" isAnimationActive={false} />
              <Bar dataKey="rule" name="Best rule" fill="var(--text-muted)" isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </CardBody>
    </Card>
  )
}

function CardAge({ data }: { data: ResultsComparison }) {
  const groups: [string, CardAgeGroup[]][] = [['IEEE-CIS v2', data.card_age.groups.v2], ['IEEE-CIS v1', data.card_age.groups.v1]]
  return (
    <Card>
      <CardHeader title="IEEE-CIS: known and new cards"
        description={`At the ${fmt.pct(data.card_age.review_cap, 0)} review cap. A card is known if its first transaction came before day 152.`} />
      <div className="overflow-x-auto">
        <Table>
          <thead>
            <tr><Th>Model</Th><Th>Cards</Th><Th className="text-right">Transactions</Th><Th className="text-right">PR-AUC [95% CI]</Th>
              <Th className="text-right">Fraud caught</Th><Th className="text-right">Review rate</Th><Th className="text-right">Wrongful blocks</Th></tr>
          </thead>
          <tbody>
            {groups.flatMap(([label, rows]) => rows.map((g) => (
              <tr key={`${label}-${g.group}`}>
                <Td>{label}</Td>
                <Td>{g.group === 'seen before the test period' ? 'Known' : 'New'}</Td>
                <Td className="tabular text-right">{fmt.int(g.n_rows)}</Td>
                <Td className="tabular text-right">{intervalText({ value: g.pr_auc.pr_auc, ci_low: g.pr_auc.ci_low, ci_high: g.pr_auc.ci_high })}</Td>
                <Td className="tabular text-right">{fmt.int(g.fraud_caught)} of {fmt.int(g.n_fraud)}</Td>
                <Td className="tabular text-right">{fmt.pct(g.review_rate)}</Td>
                <Td className="tabular text-right">{fmt.int(g.legit_blocked)}</Td>
              </tr>
            )))}
          </tbody>
        </Table>
      </div>
      {data.without_matured_labels && (
        <CardBody className="pt-2 text-xs text-secondary">
          Without the inputs that count a card&apos;s confirmed frauds from 30 or more days ago, v2&apos;s PR-AUC is{' '}
          {intervalText(data.without_matured_labels.pr_auc)}: {fmt.pct(data.without_matured_labels.share_of_gain, 1)} of its gain over v1 rests on them,
          almost all on known cards. Part of that gain may come from how Vesta labels a card&apos;s later transactions after a confirmed fraud.
        </CardBody>
      )}
    </Card>
  )
}

function Notes({ data }: { data: ResultsComparison }) {
  const v1 = data.v1_under_v2_costs
  return (
    <Card>
      <CardHeader title="Reading these numbers" />
      <CardBody className="space-y-2 pt-0 text-[13px] text-secondary">
        <p>
          PaySim scores higher because its simulator leaves a trace: in fraudulent transfers the account balances often do not add up.
          Without its balance inputs, the PaySim model&apos;s PR-AUC falls from {fmt.score(data.paysim_balance.with)} to {fmt.score(data.paysim_balance.without)}.
          IEEE-CIS has no balances, so its numbers are the more realistic ones.
        </p>
        <p>
          The two IEEE-CIS models use different costs. Under v2&apos;s costs and review cap, v1 would cost {fmt.money(v1.total_cost)},
          catch {fmt.int(v1.fraud_caught)} frauds, review {fmt.pct(v1.review_rate)} and wrongly block {fmt.int(v1.legit_blocked)}.
          v2&apos;s test days were already used by v1&apos;s test, so v2&apos;s is a second look at them.
        </p>
        {data.kaggle && (
          <p>
            On Kaggle&apos;s own unlabelled test set, v2 scored ROC-AUC {data.kaggle.public_score} (public) and {data.kaggle.private_score} (private),
            using earlier rows only.
          </p>
        )}
        <p>
          Full write-ups: <Link className="text-accent hover:underline" to="/reports/paysim/REPORT">PaySim</Link>,{' '}
          <Link className="text-accent hover:underline" to="/reports/ieee_cis/REPORT">IEEE-CIS v1</Link>,{' '}
          <Link className="text-accent hover:underline" to="/reports/ieee_cis/model_v2">IEEE-CIS v2</Link>.
        </p>
      </CardBody>
    </Card>
  )
}

export default function Results() {
  const { dataset } = useDataset()
  const query = useQuery({ queryKey: ['results-compare'], queryFn: api.compare, staleTime: Infinity })
  return (
    <>
      <PageHeader title="Results"
        description="PaySim model v3 and IEEE-CIS models v1 and v2, each on its own test days. Every number is read from the results files." />
      <Async query={query} rows={8}>
        {(data) => !data.available
          ? <Note tone="warning">Result sections are missing: {data.missing_sections?.join(', ')}.</Note>
          : (
            <div className="space-y-4">
              <SideBySide models={data.models} chosen={dataset} />
              <div className="grid gap-4 xl:grid-cols-2">
                <PrCurves models={data.models} note={data.pr_note} />
                <CostAgainstRule models={data.models} />
              </div>
              <CardAge data={data} />
              <Notes data={data} />
            </div>
          )}
      </Async>
    </>
  )
}
