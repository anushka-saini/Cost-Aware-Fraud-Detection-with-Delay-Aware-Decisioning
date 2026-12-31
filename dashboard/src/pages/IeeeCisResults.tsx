import { useQuery } from '@tanstack/react-query'
import { Async, Note } from '@/components/common'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type DatasetSummary, type Interval, type RechosenThresholds, type StudyGroup, type Test } from '@/lib/api'
import { cn, fmt } from '@/lib/utils'

const interval = (v: Interval) => `${v.value.toFixed(4)} [${v.ci_low.toFixed(4)}, ${v.ci_high.toFixed(4)}]`
const difference = (t: Test, format: (v: number) => string) =>
  `${format(t.difference)} [${format(t.ci_low)}, ${format(t.ci_high)}]${t.significant ? '' : ', not significant'}`
const signedMoney = (v: number) => `${v >= 0 ? '+' : '−'}${fmt.money(Math.abs(v))}`
const dayRange = (data: DatasetSummary, period: string) => {
  const range = data.periods[period]
  return range ? `days ${range[0]}–${range[1]}` : period
}

function costsLine(data: DatasetSummary) {
  const costs = data.costs
  if (!costs) return ''
  return `Costs: a missed fraud costs its amount, a wrongful block ${costs.false_block}, a review ${costs.review}.`
}

function FinalTest({ data }: { data: DatasetSummary }) {
  const t = data.final_test
  const sides = [t.challenger, t.incumbent]
  return (
    <Card>
      <CardHeader title={`The one-time final test (days ${t.days[0]}–${t.days[1]})`}
        description={`${fmt.int(t.n_rows)} transactions, ${fmt.int(t.n_fraud)} fraud, scored once after every choice was made on earlier days.`} />
      <CardBody className="space-y-3 pt-2">
        <Note>{t.rule}</Note>
        <div className={cn('rounded-md border px-3 py-2 text-[13px] font-medium',
          t.replace_incumbent ? 'border-allow/30 bg-allow-soft text-allow-ink' : 'border-review/40 bg-review-soft text-review-ink')}>
          Result: {t.verdict}
        </div>
        <Table>
          <thead><tr><Th>Measure</Th>{sides.map((s) => <Th key={s.name} className="text-right">{s.name}</Th>)}</tr></thead>
          <tbody>
            <tr><Td className="text-secondary">PR-AUC [95% CI]</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{interval(s.pr_auc)}</Td>)}</tr>
            <tr><Td className="text-secondary">ROC-AUC [95% CI]</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{interval(s.roc_auc)}</Td>)}</tr>
            <tr><Td className="text-secondary">Total cost</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{fmt.money(s.total_cost)}</Td>)}</tr>
            <tr><Td className="text-secondary">Fraud caught</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{fmt.int(t.n_fraud - s.fraud_allowed)} of {fmt.int(t.n_fraud)}</Td>)}</tr>
            <tr><Td className="text-secondary">Frauds let through</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{fmt.int(s.fraud_allowed)}</Td>)}</tr>
            <tr><Td className="text-secondary">Legitimate reviewed</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{fmt.pct(s.legit_reviewed_pct)}</Td>)}</tr>
            <tr><Td className="text-secondary">Wrongful blocks</Td>{sides.map((s) => <Td key={s.name} className="tabular text-right">{fmt.int(s.legit_blocked)}</Td>)}</tr>
          </tbody>
        </Table>
        <p className="text-xs text-muted">
          Model minus rule, cost: {difference(t.cost_difference, signedMoney)}. PR-AUC: {difference(t.pr_auc_difference, (v) => fmt.signed(v))}.{' '}
          {costsLine(data)}
        </p>
        {t.review_costs.length > 0 && (
          <>
            <p className="text-[13px] text-secondary">
              IEEE-CIS amounts are small, so the price of a review matters. The same thresholds, with a review priced differently
              (the result above uses a review cost of {data.costs?.review ?? 1}):
            </p>
            <Table>
              <thead><tr><Th>Review cost</Th><Th className="text-right">Model cost</Th><Th className="text-right">Rule cost</Th><Th className="text-right">Model − rule [95% CI]</Th></tr></thead>
              <tbody>
                {t.review_costs.map((r) => (
                  <tr key={r.review_cost}>
                    <Td>{r.review_cost}</Td>
                    <Td className="tabular text-right">{fmt.money(r.challenger_total_cost)}</Td>
                    <Td className="tabular text-right">{fmt.money(r.incumbent_total_cost)}</Td>
                    <Td className="tabular text-right">{difference(r.challenger_minus_incumbent, signedMoney)}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </>
        )}
      </CardBody>
    </Card>
  )
}

function RechosenTable({ rows }: { rows: RechosenThresholds[] }) {
  return (
    <Table>
      <thead>
        <tr>
          <Th>Review cost</Th><Th className="text-right">Review from</Th><Th className="text-right">Block from</Th>
          <Th className="text-right">Test cost</Th><Th className="text-right">Block nothing</Th><Th className="text-right">Review everything</Th>
          <Th className="text-right">Let through</Th><Th className="text-right">Legitimate reviewed</Th><Th className="text-right">Wrongful blocks</Th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.review_cost}>
            <Td>{r.review_cost}</Td>
            <Td className="tabular text-right">{fmt.threshold(r.t_review)}</Td>
            <Td className="tabular text-right">{fmt.threshold(r.t_block)}</Td>
            <Td className="tabular text-right">{fmt.money(r.total_cost)}</Td>
            <Td className="tabular text-right">{fmt.money(r.block_nothing_cost)}</Td>
            <Td className="tabular text-right">{fmt.money(r.review_everything_cost)}</Td>
            <Td className="tabular text-right">{fmt.int(r.fraud_allowed)}</Td>
            <Td className="tabular text-right">{fmt.pct(r.legit_reviewed_pct)}</Td>
            <Td className="tabular text-right">{fmt.int(r.legit_blocked)}</Td>
          </tr>
        ))}
      </tbody>
    </Table>
  )
}

function AfterFinalTest({ data }: { data: DatasetSummary }) {
  const after = data.after_final_test
  if (!after) return null
  const t = data.final_test
  const models = [
    { name: t.challenger.name, pr_auc: t.challenger.pr_auc, roc_auc: t.challenger.roc_auc },
    { name: 'logistic regression', ...after.logistic_regression },
    { name: t.incumbent.name, pr_auc: t.incumbent.pr_auc, roc_auc: t.incumbent.roc_auc },
  ]
  const noReviewBand = after.rechosen_thresholds.filter((r) => r.t_review === r.t_block).map((r) => r.review_cost)
  return (
    <Card>
      <CardHeader title="Checks after the final test" description="Run once the test was over. None of them changes the result above." />
      <CardBody className="space-y-3 pt-2">
        <p className="text-[13px] text-secondary">PR-AUC and ROC-AUC on the test days, with logistic regression for reference:</p>
        <Table>
          <thead><tr><Th>Model</Th><Th className="text-right">PR-AUC [95% CI]</Th><Th className="text-right">ROC-AUC [95% CI]</Th></tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.name}>
                <Td>{m.name}</Td>
                <Td className="tabular text-right">{interval(m.pr_auc)}</Td>
                <Td className="tabular text-right">{interval(m.roc_auc)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
        <p className="text-[13px] text-secondary">
          Thresholds chosen again on the calibration days for each review cost, by the same procedure, then scored on the test days:
        </p>
        <RechosenTable rows={after.rechosen_thresholds} />
        {noReviewBand.length > 0 && (
          <p className="text-xs text-muted">
            At review cost {noReviewBand.join(' and ')} the two thresholds meet: nothing is reviewed and everything above the line is blocked,
            because a review then costs as much as a wrongful block or more. There is no limit on how many transactions can be reviewed.
          </p>
        )}
      </CardBody>
    </Card>
  )
}

function Models({ data }: { data: DatasetSummary }) {
  return (
    <Card>
      <CardHeader title={`Models on the calibration period (${dayRange(data, 'calibrate')})`}
        description={`Chosen: ${data.proposed}, calibrated with ${data.decisions.calibration}. Review from ${fmt.threshold(data.decisions.t_review)}, block from ${data.decisions.t_block}; on these days that reviews ${fmt.pct(data.decisions.legit_reviewed_pct)} of legitimate transactions.`} />
      <CardBody className="pt-2">
        <Table>
          <thead><tr><Th>Model</Th><Th className="text-right">PR-AUC [95% CI]</Th><Th className="text-right">ROC-AUC [95% CI]</Th><Th>Against the reference</Th></tr></thead>
          <tbody>
            {data.models.map((m) => (
              <tr key={m.key}>
                <Td>{m.label}</Td>
                <Td className="tabular text-right">{interval(m.pr_auc)}</Td>
                <Td className="tabular text-right">{interval(m.roc_auc)}</Td>
                <Td className="text-secondary">{m.verdict}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      </CardBody>
    </Card>
  )
}

function Inputs({ data }: { data: DatasetSummary }) {
  const card = data.card_id
  const cv = data.c_and_v_columns
  if (!card || !cv) return null
  const prAuc = (r: { pr_auc: { pr_auc: number } }) => r.pr_auc.pr_auc.toFixed(4)
  return (
    <Card>
      <CardHeader title={`Choices made on the tune period (${dayRange(data, 'tune')})`}
        description={`One fixed LightGBM setting, trained on ${dayRange(data, 'train')}. The test days were not loaded.`} />
      <CardBody className="space-y-2 pt-2 text-[13px]">
        <p>
          Card ID: card1–card6 + addr1 gave PR-AUC {prAuc(card.results.card_columns_and_address)}; card1 + addr1 + the card's first day
          gave {prAuc(card.results.card1_address_and_first_day)} (difference {difference(card.pr_auc_difference_first_day_minus_columns, (v) => fmt.signed(v))}).
          The higher one is used.
        </p>
        <p>
          Side note: adding Vesta's C and V columns would raise PR-AUC from {prAuc(cv.without)} to {prAuc(cv.with)}. They are left out of the
          tested model because their time windows are not documented, so they may use later transactions.
        </p>
      </CardBody>
    </Card>
  )
}

function GroupTable({ title, groups }: { title: string; groups: StudyGroup[] }) {
  return (
    <>
      <p className="text-[13px] text-secondary">{title}</p>
      <Table>
        <thead><tr><Th>Group</Th><Th className="text-right">Rows</Th><Th className="text-right">Fraud</Th><Th className="text-right">Caught</Th><Th className="text-right">Let through</Th><Th className="text-right">Review rate</Th><Th className="text-right">Wrongful blocks</Th></tr></thead>
        <tbody>
          {groups.map((g) => (
            <tr key={g.group}>
              <Td>{g.group}</Td>
              <Td className="tabular text-right">{fmt.int(g.n_rows)}</Td>
              <Td className="tabular text-right">{fmt.int(g.n_fraud)}</Td>
              <Td className="tabular text-right">{fmt.pct(g.recall, 1)}</Td>
              <Td className="tabular text-right">{fmt.int(g.fraud_allowed)}</Td>
              <Td className="tabular text-right">{fmt.pct(g.review_rate, 1)}</Td>
              <Td className="tabular text-right">{fmt.int(g.legit_blocked)}</Td>
            </tr>
          ))}
        </tbody>
      </Table>
    </>
  )
}

function Breakdown({ data }: { data: DatasetSummary }) {
  const b = data.breakdown
  if (!b) return null
  return (
    <Card>
      <CardHeader title="Where it catches fraud, and where it fails (test period)" />
      <CardBody className="space-y-3 pt-2">
        <GroupTable title="By product (ProductCD)" groups={b.by_type} />
        <GroupTable title="By amount quartile" groups={b.by_amount_quartile.map((q) => ({ ...q, group: `${q.group} (${fmt.money(q.amount_from)}–${fmt.money(q.amount_to)})` }))} />
        {b.by_card && <GroupTable title="By card: seen before the test period, or new in it" groups={b.by_card} />}
        <p className="text-xs text-muted">Review rate here counts every transaction in the group, fraud included.</p>
      </CardBody>
    </Card>
  )
}

export default function IeeeCisResults() {
  const query = useQuery({ queryKey: ['results-dataset', 'ieee_cis'], queryFn: () => api.datasetResults('ieee_cis'), staleTime: Infinity })
  return (
    <Async query={query} rows={6}>
      {(data) => !data.available
        ? <Note tone="warning">The IEEE-CIS results are not complete yet (missing: {data.missing_sections?.join(', ')}). Run fraud run --dataset ieee_cis --all.</Note>
        : (
          <div className="space-y-4">
            <Note>
              {data.title}: {fmt.int(data.data.n_rows)} labelled transactions, {fmt.pct(data.data.fraud_rate)} fraud. The same pipeline as PaySim, with
              features from earlier transactions only. There are no account balances, so PaySim's strongest signal does not exist here.
              Only summary numbers are shown: the data's licence forbids sharing its rows.
            </Note>
            <FinalTest data={data} />
            <AfterFinalTest data={data} />
            <Models data={data} />
            <Inputs data={data} />
            <Breakdown data={data} />
            <p className="text-xs text-muted">
              Every figure on this tab is read from results/ieee_cis/metrics.json. Sources: {Object.entries(data.sources).map(([section, source]) => `${section} (${source})`).join('; ')}.
            </p>
          </div>
        )}
    </Async>
  )
}
