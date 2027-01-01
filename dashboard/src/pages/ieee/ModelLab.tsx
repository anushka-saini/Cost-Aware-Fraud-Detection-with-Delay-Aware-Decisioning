import { useQuery } from '@tanstack/react-query'
import { Async, Note, PageHeader } from '@/components/common'
import { Tabs, type TabItem, useTab } from '@/components/Tabs'
import { Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type IeeeCisV2, type PrAuc, type RocAuc, type Test } from '@/lib/api'
import { cn, fmt, sentence } from '@/lib/utils'
import IeeeCisResults from '../IeeeCisResults'

const NAMES: Record<string, string> = {
  lightgbm: 'LightGBM', xgboost: 'XGBoost', catboost: 'CatBoost', logreg: 'Logistic regression', blend: 'Blend (registered v2)',
}
const name = (key: string) => NAMES[key] ?? key
const pr = (v: PrAuc) => `${fmt.score(v.pr_auc)} [${fmt.score(v.ci_low)}, ${fmt.score(v.ci_high)}]`
const roc = (v: RocAuc) => `${fmt.score(v.roc_auc)} [${fmt.score(v.ci_low)}, ${fmt.score(v.ci_high)}]`
const diff = (t: Test) => `${fmt.signed(t.difference)} [${fmt.signed(t.ci_low)}, ${fmt.signed(t.ci_high)}]${t.significant ? '' : ', not significant'}`
const days = (d: [number, number]) => `days ${d[0]}–${d[1]}`

function History({ data }: { data: IeeeCisV2 }) {
  const t = data.test_days
  const cap = `cap_${t.main_review_cap}`
  const costs = t.under_v2_costs[cap]
  const rows = [
    { version: 'v1', model: t.ranking.v1, cost: costs.v1,
      note: 'LightGBM on 104 features from earlier rows, chosen and tested under PaySim-style costs.' },
    { version: 'v2', model: t.ranking.v2, cost: costs.v2,
      note: 'LightGBM and XGBoost blend on 296 features, including Vesta\'s C and V columns and labels at least 30 days old.' },
  ]
  return (
    <Card>
      <CardHeader title="Version history: v1 → v2"
        description={`Both on ${days(t.days)}, under v2's costs at the ${fmt.pct(t.main_review_cap, 0)} review cap. v2 differs from v1 by ${diff(t.v2_minus_v1.pr_auc)} PR-AUC.`} />
      <div className="overflow-x-auto">
        <Table>
          <thead><tr><Th>Version</Th><Th className="text-right">PR-AUC [95% CI]</Th><Th className="text-right">ROC-AUC [95% CI]</Th>
            <Th className="text-right">Total cost</Th><Th className="text-right">Fraud caught</Th><Th className="text-right">Review rate</Th>
            <Th className="text-right">Wrongful blocks</Th><Th>What changed</Th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.version}>
                <Td className="font-medium">{r.version}</Td>
                <Td className="tabular whitespace-nowrap text-right">{pr(r.model.pr_auc)}</Td>
                <Td className="tabular whitespace-nowrap text-right">{roc(r.model.roc_auc)}</Td>
                <Td className="tabular text-right">{fmt.money(r.cost.total_cost)}</Td>
                <Td className="tabular whitespace-nowrap text-right">{fmt.int(r.cost.fraud_caught)} of {fmt.int(r.cost.n_fraud)}</Td>
                <Td className="tabular text-right">{fmt.pct(r.cost.review_rate)}</Td>
                <Td className="tabular text-right">{fmt.int(r.cost.legit_blocked)}</Td>
                <Td className="max-w-sm text-secondary">{r.note}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      </div>
      {data.kaggle && (
        <CardBody className="pt-2 text-xs text-secondary">
          On Kaggle&apos;s unlabelled test set, v2 scored ROC-AUC {data.kaggle.public_score} (public) and {data.kaggle.private_score} (private).
        </CardBody>
      )}
    </Card>
  )
}

function Leaderboard({ data }: { data: IeeeCisV2 }) {
  const m = data.models
  const keys = Object.keys(m.models).sort((a, b) => m.models[b].pr_auc.pr_auc - m.models[a].pr_auc.pr_auc)
  const tuning = data.tuning
  return (
    <Card>
      <CardHeader title={`Leaderboard: every model on the calibration days (${days(m.scored_on_days)})`}
        description={`Trained on ${days(m.trained_on_days)}; ${fmt.int(m.n_rows)} transactions, ${fmt.int(m.n_fraud)} fraud. Validation is the two months each family was tuned on.`} />
      <div className="overflow-x-auto">
        <Table>
          <thead><tr><Th>Model</Th><Th className="text-right">PR-AUC [95% CI]</Th><Th className="text-right">ROC-AUC [95% CI]</Th>
            <Th className="text-right">Validation PR-AUC</Th><Th className="text-right">Tuning trials</Th></tr></thead>
          <tbody>
            {keys.map((k) => {
              const family = tuning.families[k]
              return (
                <tr key={k} className={cn(k === m.proposed && 'bg-surface-2')}>
                  <Td className={cn(k === m.proposed && 'font-medium')}>{name(k)}</Td>
                  <Td className="tabular text-right">{pr(m.models[k].pr_auc)}</Td>
                  <Td className="tabular text-right">{roc(m.models[k].roc_auc)}</Td>
                  <Td className="tabular text-right">{family ? fmt.score(family.validation_pooled.pr_auc.pr_auc) : '–'}</Td>
                  <Td className="tabular text-right">{family?.trials_complete != null ? `${family.trials_complete} (+${family.trials_pruned ?? 0} stopped early)` : '–'}</Td>
                </tr>
              )
            })}
          </tbody>
        </Table>
      </div>
      <CardBody className="pt-2 text-xs text-secondary">
        Blend weights {Object.entries(tuning.blend.weights).map(([k, w]) => `${name(k)} ${w}`).join(', ')}, chosen on {days(tuning.blend.weights_chosen_on_validation_days)};
        on {days(tuning.blend.tested_on_validation_days)} the blend beat the best single model by {diff(tuning.blend.pr_auc_difference_blend_minus_best_single)} PR-AUC.
      </CardBody>
    </Card>
  )
}

const METHOD: Record<string, string> = { none: 'No calibration', isotonic: 'Isotonic', platt: 'Platt' }

function Calibration({ data }: { data: IeeeCisV2 }) {
  const c = data.decisions.calibration
  const rows = Object.entries(c.check_day_metrics)
  return (
    <Card>
      <CardHeader title="Are the probabilities honest?"
        description={`Each method fitted on days 122–144 and checked on 145–151; ${METHOD[c.method] ?? c.method} was chosen, then refitted on all of 122–151.`} />
      <div className="overflow-x-auto">
        <Table>
          <thead><tr><Th>Method, on days 145–151</Th><Th className="text-right">Mean predicted</Th><Th className="text-right">Actual fraud rate</Th>
            <Th className="text-right">Brier score</Th><Th className="text-right">Calibration error</Th></tr></thead>
          <tbody>
            {rows.map(([method, m]) => (
              <tr key={method} className={cn(method === c.method && 'bg-surface-2')}>
                <Td className={cn(method === c.method && 'font-medium')}>{METHOD[method] ?? method}</Td>
                <Td className="tabular text-right">{fmt.pct(m.mean_predicted)}</Td>
                <Td className="tabular text-right">{fmt.pct(m.base_rate)}</Td>
                <Td className="tabular text-right">{fmt.score(m.brier)}</Td>
                <Td className="tabular text-right">{fmt.score(m.ece)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      </div>
      <CardBody className="pt-2 text-xs text-secondary">
        After refitting, on days 122–151 (the days it was fitted on): mean predicted {fmt.pct(c.after.mean_predicted)} against {fmt.pct(c.after.base_rate)} fraud,
        Brier {fmt.score(c.after.brier)}, calibration error {fmt.score(c.after.ece)}. Thresholds: {data.decisions.threshold_rule}.
      </CardBody>
    </Card>
  )
}

function Ablation({ data }: { data: IeeeCisV2 }) {
  const a = data.feature_ablation
  const without = data.without_matured_labels?.test_days
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader title="Feature groups, added one at a time"
          description={`${sentence(a.rule)}. Validation: ${a.validation_days.map((d) => days(d)).join(' and ')}, ${fmt.int(a.n_validation_rows)} transactions.`} />
        <div className="overflow-x-auto">
          <Table>
            <thead><tr><Th>Group</Th><Th>Adds</Th><Th className="text-right">Inputs</Th><Th className="text-right">PR-AUC [95% CI]</Th>
              <Th className="text-right">Change</Th><Th>Kept</Th></tr></thead>
            <tbody>
              {a.rows.map((r) => (
                <tr key={r.group}>
                  <Td className="font-mono text-xs">{r.group}</Td>
                  <Td className="max-w-xs text-secondary">{r.added}</Td>
                  <Td className="tabular text-right">{fmt.int(r.n_features)}</Td>
                  <Td className="tabular text-right">{r.pr_auc ? pr(r.pr_auc) : '–'}</Td>
                  <Td className="tabular text-right">{r.pr_auc_difference_vs_without == null ? '–' : fmt.signed(r.pr_auc_difference_vs_without)}</Td>
                  <Td className={cn(r.kept ? 'text-allow-ink' : 'text-muted')}>{r.kept ? 'yes' : 'no'}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      </Card>

      {without && (
        <Card>
          <CardHeader title="Without the matured-label inputs"
            description="v2 retrained without the three inputs that count a card's confirmed frauds from 30 or more days ago. Report only: the registered v2 is unchanged." />
          <CardBody className="space-y-2 pt-2 text-[13px] text-secondary">
            <p>PR-AUC on days 152–182: {pr(without.pr_auc)}, against v2&apos;s {pr(data.test_days.ranking.v2.pr_auc)} ({diff(without.v2_minus_this)}).</p>
            <p>So {fmt.pct(without.share_of_v2_pr_auc_gain_over_v1_lost_without_them, 1)} of v2&apos;s gain over v1 rests on them. Part of that gain may come from how
              Vesta labels a card&apos;s later transactions after a confirmed fraud.</p>
          </CardBody>
        </Card>
      )}

      {data.label_delay && (
        <Card>
          <CardHeader title="If labels arrived later" description="Only the matured-label inputs change; the model and every other input stay as trained (30 days)." />
          <div className="overflow-x-auto">
            <Table>
              <thead><tr><Th>Label delay</Th><Th className="text-right">PR-AUC [95% CI]</Th><Th className="text-right">Rows with a matured label</Th></tr></thead>
              <tbody>
                {data.label_delay.delays.map((d) => (
                  <tr key={d.delay_days}>
                    <Td>{d.delay_days} days</Td>
                    <Td className="tabular text-right">{pr(d.pr_auc)}</Td>
                    <Td className="tabular text-right">{fmt.pct(d.share_of_rows_with_a_matured_label, 1)}</Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
        </Card>
      )}
    </div>
  )
}

function Explanations({ data }: { data: IeeeCisV2 }) {
  const e = data.test_days.explanations
  const top = e.top_features.slice(0, 15)
  const largest = top[0]?.mean_abs_shap || 1
  return (
    <Card>
      <CardHeader title="Which inputs matter most" description={`Mean absolute SHAP value on days 152–182, from the ${e.model}.`} />
      <CardBody className="space-y-1.5 pt-2">
        {top.map((f) => (
          <div key={f.feature} className="grid grid-cols-[minmax(0,16rem)_1fr_3.5rem] items-center gap-3 text-[13px]">
            <span className="truncate" title={f.feature}>{sentence(f.reason)}</span>
            <div className="h-3 rounded-[3px] bg-surface-2">
              <div className="h-3 rounded-[3px]" style={{ width: `${(f.mean_abs_shap / largest) * 100}%`, background: 'var(--series-1)' }} />
            </div>
            <span className="tabular text-right">{f.mean_abs_shap.toFixed(3)}</span>
          </div>
        ))}
      </CardBody>
    </Card>
  )
}

type LabTab = 'v2' | 'ablation' | 'explain' | 'v1'
const TABS: TabItem<LabTab>[] = [
  { id: 'v2', label: 'Model v2' },
  { id: 'ablation', label: 'Feature ablation' },
  { id: 'explain', label: 'Explanations' },
  { id: 'v1', label: 'Model v1' },
]

export default function IeeeModelLab() {
  const [view, setView] = useTab(TABS)
  const query = useQuery({ queryKey: ['ieee-cis-v2'], queryFn: api.ieeeCisV2, staleTime: Infinity })
  return (
    <>
      <PageHeader title="Model lab"
        description="How IEEE-CIS model v2 was built: which feature groups earned their place, how each model family did, and how v2 compares with v1." />
      <Tabs tabs={TABS} current={view} onChange={setView} label="Which results" />
      {view === 'v1' ? <IeeeCisResults /> : (
        <Async query={query} rows={8} loading="Loading model v2's results">
          {(data) => !data.available
            ? <Note tone="warning">Result sections are missing: {data.missing_sections?.join(', ')}.</Note>
            : (
              <div className="space-y-4">
                {view === 'v2' && <><History data={data} /><Leaderboard data={data} /><Calibration data={data} /></>}
                {view === 'ablation' && <Ablation data={data} />}
                {view === 'explain' && <Explanations data={data} />}
                <p className="text-xs text-muted">Read from results/ieee_cis/metrics.json. Sources: {Object.entries(data.sources).map(([s, src]) => `${s} (${src})`).join('; ')}.</p>
              </div>
            )}
        </Async>
      )}
    </>
  )
}
