import { useQuery } from '@tanstack/react-query'
import { ArrowUpCircle, MinusCircle } from 'lucide-react'
import { Async, EmptyState, Kpi, LevelBadge, Note, PageHeader } from '@/components/common'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type DriftReport, type Level, type ResultsSummary, type RetrainingGate } from '@/lib/api'
import { cn, fmt, sentence } from '@/lib/utils'

const CELL: Record<Level, string> = {
  ok: 'text-secondary',
  warning: 'bg-review-soft text-review-ink font-medium',
  alert: 'bg-block-soft text-block-ink font-semibold',
  unknown: 'text-muted',
}
const PERIOD_LABEL: Record<string, string> = { eval_1: 'Days 8–10', eval_2: 'Days 11–13', held_out: 'Days 14–16' }
const RATE_LABEL: Record<string, string> = {
  review_rate: 'Sent to review',
  block_rate: 'Blocked',
  novelty_share: 'Unusual transactions (novelty detector)',
}

// Features (rows) by period (columns). The number is always shown; the tint
// only repeats what the number and the threshold already say.
function PsiHeatmap({ reports }: { reports: DriftReport[] }) {
  const names = reports[0].psi.map((p) => p.name)
  const worst = (name: string) => Math.max(...reports.map((r) => r.psi.find((p) => p.name === name)?.psi ?? 0))
  const ordered = [...names].sort((a, b) => worst(b) - worst(a))
  const kind = (name: string) => reports[0].psi.find((p) => p.name === name)!.kind
  return (
    <Table>
      <thead>
        <tr><Th>Input</Th><Th>Kind</Th>{reports.map((r) => <Th key={r.period} className="text-right">{PERIOD_LABEL[r.period] ?? r.period}</Th>)}</tr>
      </thead>
      <tbody>
        {ordered.map((name) => (
          <tr key={name}>
            <Td className="font-mono text-xs">{name}</Td>
            <Td className="text-muted">{kind(name) === 'score' ? 'model output' : 'feature'}</Td>
            {reports.map((r) => {
              const cell = r.psi.find((p) => p.name === name)
              return (
                <Td key={r.period} className="p-1 text-right">
                  {cell ? <span className={cn('tabular inline-block min-w-16 rounded px-2 py-1', CELL[cell.level])}
                    title={`${name}, ${r.period}: PSI ${cell.psi.toFixed(4)} (${cell.level})`}>{cell.psi.toFixed(3)}</span> : '–'}
                </Td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </Table>
  )
}

function ChampionChallenger({ rolling }: { rolling: NonNullable<ResultsSummary['rolling']> }) {
  const delays = Object.keys(rolling.champion_challenger)
  return (
    <div className="space-y-4">
      {delays.map((delay) => {
        const policy = rolling.champion_challenger[delay]
        return (
          <div key={delay}>
            <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2 text-[13px]">
              <span className="font-medium">Label delay: {delay} {delay === '1' ? 'day' : 'days'}</span>
              <span className="tabular text-secondary">
                {policy.n_promotions} promotions · mean daily PR-AUC {policy.mean_daily_pr_auc.toFixed(4)} (retraining every day: {policy.always_retrain_mean_daily_pr_auc.toFixed(4)})
              </span>
            </div>
            <Table>
              <thead><tr><Th>Scoring day</Th><Th>Decision</Th><Th>Challenger trained through</Th><Th>Checked on</Th>
                <Th className="text-right">PR-AUC difference [95% CI]</Th><Th>Serving model</Th><Th className="text-right">PR-AUC that day</Th></tr></thead>
              <tbody>
                {policy.decisions.map((d) => (
                  <tr key={d.scoring_day}>
                    <Td className="tabular">Day {d.scoring_day}</Td>
                    <Td>
                      {d.decision === 'promote'
                        ? <span className="inline-flex items-center gap-1 font-medium text-accent"><ArrowUpCircle className="h-3.5 w-3.5" />Promote</span>
                        : <span className="inline-flex items-center gap-1 text-secondary"><MinusCircle className="h-3.5 w-3.5" />Keep</span>}
                    </Td>
                    <Td className="tabular text-secondary">day {d.challenger_trained_through_day}</Td>
                    <Td className="tabular text-secondary">day {d.validation_day}</Td>
                    <Td className="tabular text-right text-secondary">
                      {d.pr_auc_difference === undefined ? <span className="text-muted">{d.reason}</span>
                        : `${fmt.signed(d.pr_auc_difference)} [${fmt.signed(d.ci_low!)}, ${fmt.signed(d.ci_high!)}]`}
                    </Td>
                    <Td className="tabular text-secondary">trained through day {d.serving_model_trained_through_day}</Td>
                    <Td className="tabular text-right">{d.serving_pr_auc_on_scoring_day.toFixed(4)}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
        )
      })}
    </div>
  )
}

// The stress-test sentence, from the numbers rather than written by hand.
function stressSummary(stress: NonNullable<ResultsSummary['stress_test']>) {
  const failing = stress.scenarios.filter((s) => s.fraud_allowed > 0)
  if (!failing.length) return 'No shift tested lets fraud through.'
  const counts = failing.map((s) => s.fraud_allowed)
  const low = Math.min(...counts), high = Math.max(...counts)
  const smallest = Math.min(...failing.filter((s) => s.kind === 'add').map((s) => s.value))
  return `Adding ${fmt.int(smallest)} or more to both features lets ${low === high ? low : `${low} to ${high}`} frauds through that the unshifted model catches.`
}

const span = (days: number[]) => `days ${days[0]}–${days[days.length - 1]}`

function RetrainingCard({ gate }: { gate: RetrainingGate }) {
  const r = gate.latest
  const promote = r.decision === 'promote'
  const feedbackFound = r.feedback.feedback_labels_found
  return (
    <Card>
      <CardHeader title="Retraining gate: the latest run"
        description={`Run ${fmt.time(r.run_at)}, as if before day ${r.as_of_day}. ${sentence(gate.gate_rule)}.`} />
      <CardBody className="space-y-3 pt-2">
        <div className={cn('rounded-md border px-3 py-2 text-[13px] font-medium',
          promote ? 'border-allow/30 bg-allow-soft text-allow-ink' : 'border-review/40 bg-review-soft text-review-ink')}>
          Gate decision: {promote ? 'the challenger would replace the serving model' : `keep ${r.champion.version}`}. {sentence(r.reason)}.
          {promote && !r.registered_version && ' It was not registered: the job was run without --promote.'}
          {r.registered_version && ` Registered as ${r.registered_version}.`}
        </div>
        <dl className="grid gap-x-6 gap-y-3 text-[13px] md:grid-cols-3">
          <div><dt className="text-xs text-muted">Labels it could use</dt>
            <dd>{r.label_maturity_days}-day maturity, so labels up to day {r.last_fully_labelled_day}</dd>
            <dd className="text-secondary">
              {feedbackFound != null && <>{fmt.int(feedbackFound)} analyst labels in the database, </>}
              {fmt.int(r.feedback.matured_feedback_labels)} old enough to use
            </dd></div>
          <div><dt className="text-xs text-muted">Challenger</dt>
            <dd>{r.champion.version}'s settings, retrained on {span(r.train_days)}</dd>
            <dd className="text-secondary">{fmt.int(r.n_train_rows)} rows, {fmt.int(r.n_train_fraud)} fraud</dd></div>
          <div><dt className="text-xs text-muted">Judged on {span(r.validation_days)} (PR-AUC)</dt>
            <dd className="tabular">challenger {r.challenger.validation_pr_auc.toFixed(4)} · champion {r.champion.validation_pr_auc.toFixed(4)}</dd>
            <dd className="tabular text-secondary">difference {fmt.signed(r.pr_auc_difference)} ({fmt.signed(r.ci_low)} to {fmt.signed(r.ci_high)})</dd></div>
        </dl>
        <p className="text-xs text-muted">
          The champion is the serving model ({r.champion.name} {r.champion.version}, trained up to day {r.champion.trained_through_day}).
          Every run is appended to results/retraining_log.json ({gate.runs_in_log} so far); the latest is copied to results/metrics.json.
        </p>
      </CardBody>
    </Card>
  )
}

export default function Monitoring() {
  const drift = useQuery({ queryKey: ['drift'], queryFn: api.drift, refetchInterval: 30_000 })
  const summary = useQuery({ queryKey: ['summary'], queryFn: api.summary, staleTime: Infinity })
  const finalModel = useQuery({ queryKey: ['results-final-model'], queryFn: api.finalModel, staleTime: Infinity })

  return (
    <>
      <PageHeader title="Model monitoring"
        description="Is the data the model sees still like the data it was trained on, are its decisions arriving at the expected rates, and what happens when the inputs it depends on move." />
      <div className="space-y-4">
        <Async query={drift} rows={6}>
          {(data) => (
            <>
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                <Kpi label="Drift status" value={<LevelBadge level={data.status} />} hint={`${data.reports.length} period reports`} />
                <Kpi label="Review rate, live" value={fmt.pct(data.live.review_rate)} hint={`${fmt.int(data.live.assessments)} transactions scored by this service`} />
                <Kpi label="Block rate, live" value={fmt.pct(data.live.block_rate, 3)} />
                <Kpi label="Override rate, live" value={fmt.pct(data.live.override_rate, 1)}
                  hint={`${data.live.customer_decisions} customer decisions after a warning · alert above 30%`} />
              </div>

              <Card>
                <CardHeader title="Population Stability Index by period"
                  description="Each period compared with the training window (days 5–7). 0.10 to 0.25 is a warning; above 0.25 is an alert." />
                <CardBody className="pt-2">
                  {data.reports.length === 0
                    ? <EmptyState title="No drift reports yet" description="Run scripts/monitoring.py, then restart the service to import the reports." />
                    : <>
                      <PsiHeatmap reports={data.reports} />
                      <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-secondary">
                        <span className="inline-flex items-center gap-1.5"><span className="h-3 w-5 rounded bg-review-soft" />warning, 0.10 to 0.25</span>
                        <span className="inline-flex items-center gap-1.5"><span className="h-3 w-5 rounded bg-block-soft" />alert, above 0.25</span>
                      </div>
                      <div className="mt-3">
                        <Note>
                          Two recipient-activity counts drift steadily, while the model's own score barely moves. The model makes little use of
                          those two features, so these alerts are a prompt to look, not a sign the model is failing.
                        </Note>
                      </div>
                    </>}
                </CardBody>
              </Card>

              {data.reports.length > 0 && (
                <Card>
                  <CardHeader title="Operating rates by period"
                    description="Alert when a rate leaves 0.5× to 2× its expected value. Review and block rates are expected to match days 11–13, where the thresholds were set. The novelty detector (the autoencoder, used only for monitoring since model v3) flags the 1% most unusual transactions of its training days, so about 1% is expected." />
                  <CardBody className="pt-2">
                    <Table>
                      <thead><tr><Th>Period</Th><Th>Rate</Th><Th className="text-right">Observed</Th><Th className="text-right">Expected band</Th><Th /></tr></thead>
                      <tbody>
                        {data.reports.flatMap((r) => r.rates.map((rate) => (
                          <tr key={`${r.period}-${rate.name}`}>
                            <Td className="text-secondary">{PERIOD_LABEL[r.period] ?? r.period}</Td>
                            <Td>{RATE_LABEL[rate.name] ?? rate.name}</Td>
                            <Td className="tabular text-right">{fmt.pct(rate.observed, 3)}</Td>
                            <Td className="tabular text-right text-secondary">{rate.band_low === undefined ? '–' : `${fmt.pct(rate.band_low, 3)} to ${fmt.pct(rate.band_high, 3)}`}</Td>
                            <Td className="text-right"><LevelBadge level={rate.level} /></Td>
                          </tr>
                        )))}
                      </tbody>
                    </Table>
                  </CardBody>
                </Card>
              )}
            </>
          )}
        </Async>

        <Async query={summary} rows={5}>
          {(data) => !data.available ? <Note>Result files are missing: {data.missing_sections?.join(', ')}.</Note> : (
            <>
              {data.stress_test && (
                <Card>
                  <CardHeader title="Stress test: drift in the features the model relies on"
                    description="The two balance-error features are shifted on the held-out period and the deployed model re-scored with its thresholds unchanged." />
                  <CardBody className="pt-2">
                    <Table>
                      <thead><tr><Th>Scenario</Th><Th className="text-right">PR-AUC</Th><Th className="text-right">Total cost</Th><Th className="text-right">Frauds let through</Th>
                        <Th className="text-right">Legitimate reviewed</Th><Th>Would monitoring alert?</Th></tr></thead>
                      <tbody>
                        <tr>
                          <Td>No shift</Td><Td className="tabular text-right">{data.stress_test.baseline.pr_auc.toFixed(4)}</Td>
                          <Td className="tabular text-right">{fmt.int(data.stress_test.baseline.total_cost)}</Td>
                          <Td className="tabular text-right">{data.stress_test.baseline.fraud_allowed}</Td>
                          <Td className="tabular text-right">{fmt.pct(data.stress_test.baseline.legit_reviewed_pct)}</Td><Td className="text-muted">not applicable</Td>
                        </tr>
                        {data.stress_test.scenarios.map((s) => (
                          <tr key={`${s.kind}-${s.value}`}>
                            <Td>{s.kind === 'multiply' ? `Multiply both by ${s.value}` : `Add ${fmt.int(s.value)} to both`}</Td>
                            <Td className="tabular text-right">{s.pr_auc.toFixed(4)}</Td>
                            <Td className="tabular text-right">{fmt.int(s.total_cost)}</Td>
                            <Td className={cn('tabular text-right', s.fraud_allowed > 0 && 'font-semibold text-block-ink')}>{s.fraud_allowed}</Td>
                            <Td className="tabular text-right">{fmt.pct(s.legit_reviewed_pct)}</Td>
                            <Td>{s.would_alert ? <LevelBadge level="alert" label="Yes: PSI alert" /> : <span className="text-muted">No</span>}</Td>
                          </tr>
                        ))}
                      </tbody>
                    </Table>
                    <div className="mt-3">
                      <Note tone="warning">
                        {stressSummary(data.stress_test)} In every such scenario the PSI alert fires and the review rate
                        falls far below its band, so the failure would be visible here before it was visible in losses.
                      </Note>
                    </div>
                  </CardBody>
                </Card>
              )}
              {data.rolling && (
                <Card>
                  <CardHeader title="Champion / challenger history"
                    description="Replay of daily retraining on days 11–16. A retrained model replaces the serving one only when it is significantly better on the most recent fully labelled day. This study was run with the model v2 setup in October 2026 and was not repeated for model v3." />
                  <CardBody><ChampionChallenger rolling={data.rolling} /></CardBody>
                </Card>
              )}
              {finalModel.data?.retraining && <RetrainingCard gate={finalModel.data.retraining} />}
            </>
          )}
        </Async>
      </div>
    </>
  )
}
