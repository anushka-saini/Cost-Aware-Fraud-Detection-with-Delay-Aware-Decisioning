import type { ResultModel } from './results'

// Locally, requests go through the Vite proxy: /api -> the FastAPI service.
// A hosted dashboard (static files, e.g. on Vercel) calls the API directly:
// build it with VITE_API_URL=https://your-api.example.com
const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || '/api'
const TOKEN_KEY = 'fraud.token'
const HOSTED = BASE !== '/api'
const UNREACHABLE = HOSTED
  ? 'Could not reach the API. It may still be starting; try again in a minute.'
  : 'Could not reach the API. Is the service running on port 8000?'

export type Tier = 'ALLOW' | 'REVIEW' | 'BLOCK'
export type Role = 'analyst' | 'admin'
export type Level = 'ok' | 'warning' | 'alert' | 'unknown'

export interface Session { access_token: string; username: string; role: Role }

export interface DemoAccount { username: string; password: string; role: Role }
export interface ServiceStatus {
  status: 'ok' | 'degraded'
  checked_at: string
  api_version: string
  environment: string
  demo_mode: boolean
  uptime_seconds: number
  worker_pid: number
  model: { name: string; version: string; thresholds: { t_review: number; t_block: number }; feature_count: number; train_days: number[] | null; created_at: string | null }
  database: { ok: boolean; backend: string; latency_ms: number }
  monitoring: { period: string; status: string; checked_at: string } | null
  activity: { transactions_scored_last_24h: number; open_cases: number } | null
  demo_accounts: DemoAccount[] | null
  demo_reset: { every_hours: number; last_reset_at: string | null; next_reset_at: string | null } | null
}

export interface CaseRow {
  id: number; status: 'open' | 'approved' | 'declined' | 'escalated'; amount: number; fraud_probability: number
  anomaly_score: number | null; tier: Tier; fallback_applied: boolean; opened_at: string; closed_at: string | null
  decided_by: string | null; assessment_id: string; reasons: string[]; type: string | null; step: number | null
  name_orig: string | null; name_dest: string | null; age_seconds: number
}
export interface CaseList { total: number; limit: number; offset: number; counts_by_status: Record<string, number>; cases: CaseRow[] }

export interface Contribution { feature: string; label: string; feature_value: number | boolean | null; shap_value: number }
export interface Explanation { base_value: number; units: 'probability' | 'log-odds'; contributions: Contribution[] }
export interface AuditRow {
  id: number; at: string; actor: string; role: string; action: string; entity_type: string; entity_id: string
  detail: Record<string, unknown>; request_id: string | null
}
export interface CaseDetail extends CaseRow {
  transaction: null | {
    id: number; step: number; type: string; amount: number; name_orig: string | null; name_dest: string
    old_balance_orig: number | null; new_balance_orig: number | null; old_balance_dest: number | null; new_balance_dest: number | null
  }
  scores: {
    fraud_probability: number; raw_score: number; anomaly_score: number | null; t_review: number; t_block: number
    supervised_tier: Tier | null; fallback_applied: boolean; model_version: string; anomaly_review_threshold: number | null
  }
  features: Record<string, number | boolean>
  explanation: Explanation | null
  recipient_history: { transaction_id: number; step: number; type: string | null; amount: number; name_orig: string | null }[]
  similar_cases: { id: number; status: string; amount: number; fraud_probability: number; decided_by: string | null }[]
  notes: { author: string; note: string; created_at: string }[]
  decisions: { actor: string; role: string; action: string; note: string; created_at: string }[]
  audit_trail: AuditRow[]
}

export interface StreamEvent {
  event: 'transaction'; position: number; assessment_id: string; transaction_id: number; fraud_probability: number
  raw_score: number; anomaly_score: number | null; tier: Tier; reasons: string[]; amount: number; type: string; step: number
  name_orig: string; name_dest: string; actual_fraud: number; created_at: string
}

export type Outcome = 'approved' | 'blocked' | 'verified' | 'held'
export interface StreamedDecision {
  id: number; event_id: string; decision: Decision; outcome: Outcome; case_id: number | null; assessment_id: string
  fraud_probability: number; model_tier: Tier; rule_hits: string[]; summary: string; type: string; amount: number
  name_dest: string; step: number; actual_fraud: number | null; sent_at: string | null; stored_at: string
  send_to_stored_ms: number | null
}
export interface StreamSummary {
  total: number; last_stored_at: string | null; active: boolean; window_seconds: number
  window: {
    decisions: number; per_second: number; by_decision: Partial<Record<Decision, number>>; by_outcome: Partial<Record<Outcome, number>>
    fraud_seen: number; fraud_flagged: number; send_to_stored_ms: { p50: number | null; p95: number | null }
  }
}

export interface PsiRow { name: string; kind: 'feature' | 'score'; psi: number; level: Level }
export interface DriftReport {
  period: string; days: number[]; status: Level; n_rows: number; created_at: string
  psi: PsiRow[]
  rates: { name: string; observed: number; expected: number | null; band_low?: number; band_high?: number; level: Level }[]
  alerts: { type: string; name: string; level: Level; value: number }[]
  thresholds: { psi_warning: number; psi_alert: number }
}
export interface Drift {
  status: Level | 'no_reports'; reports: DriftReport[]
  live: { assessments: number; tier_counts: Record<Tier, number>; review_rate: number | null; block_rate: number | null
    customer_decisions: number; override_rate: number | null }
}

export interface Overview {
  kpis: {
    scored_last_24h: number; scored_total: number; block_rate: number | null; review_rate: number | null
    review_queue: number; escalated: number; oldest_open_case_seconds: number | null; override_rate: number | null
    active_model: { name: string; version: string }; drift_status: Level | 'no_reports'
  }
  scored_by_hour: number[]
  tier_mix: ({ from: number; to: number } & Record<Tier, number>)[]
  drift_alerts: { source: string; period: string; type: string; name: string; level: Level; value: number }[]
  recent_events: AuditRow[]
}

export interface SimulatorData {
  split: 'eval_2' | 'held_out'; days: number[]; model: { name: string; version: string }
  n_rows: number; n_fraud: number; n_legit: number
  deployed: { t_review: number; t_block: number; cost_false_block: number; cost_review: number; total_cost: number
    fraud_allowed: number; legit_reviewed: number; legit_reviewed_pct: number; legit_blocked: number
    block_precision: number; block_recall: number }
  fraud: [number, number][]
  legit_histogram: [number, number][]
  note: string
}

export interface ModelVersion {
  name: string; version: string; is_active: boolean; activated_at: string | null; activated_by: string | null
  created_at?: string; calibration?: string; thresholds?: { t_review: number; t_block: number }; train_days?: number[]
  metrics?: { eval_1_pr_auc?: number; eval_2_pr_auc?: number; held_out?: Record<string, number> }
  protocol?: Record<string, unknown>; git_hash?: string
}

export interface OperatingPoint {
  t_review: number; t_block: number; total_cost: number; fraud_allowed: number; legit_reviewed_pct: number
  legit_blocked: number; block_precision: number; block_recall: number; block_f1: number
}
export interface ModelSummary extends OperatingPoint {
  key: string; label: string; deployed: boolean; weight_name: string; weight: number | string; calibration: string
  pr_auc: number; ci_low: number; ci_high: number; seed_mean: number; seed_std: number; seed_values: number[]
  seed_costs: number[]; seed_fraud_allowed: number[]
  recall_by_amount_quartile: { quartile: string; n_fraud: number; recall_at_review: number; recall_at_block: number }[]
  old: null | (OperatingPoint & { pr_auc: number; ci_low: number; ci_high: number; weight: number; flaw: string; deployed: boolean })
}
export interface Interval { difference: number; ci_low: number; ci_high: number; significant: boolean }
export interface ResultsSummary {
  available: boolean; missing_sections?: string[]
  split: string; n_rows: number; n_fraud: number; protocol: string; features: string
  models: ModelSummary[]
  paired_tests: ({ a: string; b: string } & Interval)[]
  balance_ablation?: {
    removed_features: string[]
    with_balance_features: OperatingPoint & { pr_auc: number; ci_low: number; ci_high: number }
    without_balance_features: OperatingPoint & { pr_auc: number; ci_low: number; ci_high: number }
    pr_auc_difference_without_minus_with: Interval
  }
  deep_learning?: {
    autoencoder: { seed_42: { pr_auc: number; ci_low: number; ci_high: number; share_of_fraud_in_top_1pct: number
      share_of_fraud_in_top_5pct: number }; seeds: { values: number[]; mean: number; std: number }; base_rate: number }
    hybrid: OperatingPoint & { label: string; pr_auc: number; ci_low: number; ci_high: number; seed_mean: number; seed_std: number }
    hybrid_minus_supervised: Interval
    supervised_blind_spot: { n: number; in_top_1pct_most_anomalous: number; in_top_5pct_most_anomalous: number
      in_top_10pct_most_anomalous: number; amount: number }
  }
  rolling?: {
    by_delay: { delay_days: number
      supervised: { mean_daily_pr_auc: number; ci_low: number; ci_high: number }
      hybrid: { mean_daily_pr_auc: number; ci_low: number; ci_high: number }
      hybrid_minus_supervised: Interval }[]
    champion_challenger: Record<string, { n_promotions: number; mean_daily_pr_auc: number; always_retrain_mean_daily_pr_auc: number
      decisions: { scoring_day: number; validation_day: number; challenger_trained_through_day: number; decision: 'promote' | 'keep'
        reason: string; pr_auc_difference?: number; ci_low?: number; ci_high?: number; serving_model_trained_through_day: number
        serving_pr_auc_on_scoring_day: number }[] }>
  }
  stress_test?: {
    baseline: { pr_auc: number; total_cost: number; fraud_allowed: number; legit_reviewed_pct: number }
    scenarios: { kind: 'multiply' | 'add'; value: number; pr_auc: number; total_cost: number; fraud_allowed: number
      legit_reviewed_pct: number; would_alert: boolean }[]
  }
  latency?: { sequential: Record<string, { n: number; p50_ms: number; p95_ms: number } | null>
    concurrent: { clients: number; p50_ms: number; p95_ms: number; requests_per_second: number } }
}

// True once GET /health answers. A free hosting plan puts a sleeping API
// to work again on the first request, which can take up to a minute.
export async function serverAnswers(waitMs: number): Promise<boolean> {
  try {
    const response = await fetch(`${BASE}/health`, { signal: AbortSignal.timeout(waitMs) })
    return response.ok
  } catch {
    return false
  }
}

export class ApiError extends Error {
  constructor(public status: number, message: string, public requestId?: string) { super(message) }
}

export const getToken = () => { try { return localStorage.getItem(TOKEN_KEY) } catch { return null } }
export const setToken = (token: string | null) => {
  try { token ? localStorage.setItem(TOKEN_KEY, token) : localStorage.removeItem(TOKEN_KEY) } catch { /* private mode */ }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  let response: Response
  try {
    response = await fetch(BASE + path, { ...init, headers })
  } catch {
    throw new ApiError(0, UNREACHABLE)
  }
  if (!response.ok) {
    let detail = `The API returned HTTP ${response.status}.`
    let requestId: string | undefined
    try {
      const body = await response.json()
      requestId = body.request_id
      if (typeof body.detail === 'string') detail = body.detail
      if (Array.isArray(body.errors) && body.errors.length) {
        detail = body.errors.map((e: { field: string; message: string }) => `${e.field}: ${e.message}`).join('; ')
      }
    } catch { /* the Vite proxy answers 502/504 with no JSON when nothing is listening */
      if (response.status >= 500) detail = UNREACHABLE
    }
    if (response.status === 401 && token) {
      setToken(null)
      window.dispatchEvent(new Event('fraud:signed-out'))
    }
    throw new ApiError(response.status, detail, requestId)
  }
  return response.json() as Promise<T>
}

const query = (params: Record<string, string | number | undefined | null>) => {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) if (value !== undefined && value !== null && value !== '') search.set(key, String(value))
  const text = search.toString()
  return text ? `?${text}` : ''
}
const post = <T>(path: string, body: unknown) => request<T>(path, { method: 'POST', body: JSON.stringify(body) })

// Model v3 results for the Model lab page (GET /results/model_comparison).
export interface Ci { ci_low: number; ci_high: number; n_bootstrap: number }
export interface Test { difference: number; ci_low: number; ci_high: number; significant: boolean; p_holm?: number; significant_after_holm?: boolean }
export type Verdict = 'reference' | 'significantly better' | 'significantly worse' | 'comparable'

export interface Interval { value: number; ci_low: number; ci_high: number }
export interface StudySide {
  name: string; pr_auc: Interval; roc_auc: Interval
  total_cost: number; fraud_allowed: number; legit_reviewed_pct: number; legit_blocked: number
}
export interface StudyGroup {
  group: string; n_rows: number; n_fraud: number; recall: number | null; fraud_allowed: number
  review_rate: number; block_rate: number; legit_blocked: number
}
export interface RechosenThresholds {
  review_cost: number; t_review: number; t_block: number; calibration_days_cost: number
  total_cost: number; fraud_allowed: number; legit_reviewed_pct: number; legit_blocked: number
  block_nothing_cost: number; review_everything_cost: number
}
export interface InputRun { pr_auc: { pr_auc: number; ci_low: number; ci_high: number }; roc_auc: { roc_auc: number }; n_features: number }
export interface DatasetSummary {
  available: boolean; dataset: string; missing_sections?: string[]
  title: string; licence: string | null
  data: { n_rows: number; n_fraud: number; fraud_rate: number }
  periods: Record<string, [number, number]>
  costs: { missed_fraud: string; false_block: number; review: number } | null
  models: { key: string; label: string; pr_auc: Interval; roc_auc: Interval; verdict: Verdict }[]
  proposed: string; best_rule: string
  decisions: { calibration: string; t_review: number; t_block: number; legit_reviewed_pct: number }
  final_test: {
    days: [number, number]; n_rows: number; n_fraud: number; rule: string; verdict: string; replace_incumbent: boolean
    challenger: StudySide; incumbent: StudySide; cost_difference: Test; pr_auc_difference: Test
    review_costs: { review_cost: number; challenger_total_cost: number; incumbent_total_cost: number; challenger_minus_incumbent: Test }[]
  }
  after_final_test: {
    logistic_regression: { pr_auc: Interval; roc_auc: Interval }
    rechosen_thresholds: RechosenThresholds[]
  } | null
  card_id: { chosen: string; results: Record<string, InputRun>; pr_auc_difference_first_day_minus_columns: Test } | null
  c_and_v_columns: { with: InputRun; without: InputRun; pr_auc_difference_with_minus_without: Test } | null
  breakdown: { by_type: StudyGroup[]; by_amount_quartile: (StudyGroup & { amount_from: number; amount_to: number })[]; by_card?: StudyGroup[] } | null
  top_features: { feature: string; fraud_mean_abs: number }[]
  registered: boolean | null
  sources: Record<string, string>
}
export interface LeaderboardRow {
  key: string; label: string; kind: string; tests_on: string
  pr_auc: ({ pr_auc: number } & Ci) | null; roc_auc: ({ roc_auc: number } & Ci) | null
  seed_mean: number | null; seed_std: number | null
  day_13_pr_auc: ({ pr_auc: number } & Ci) | null; day_13_cost: number | null; day_13_fraud_allowed: number | null
  day_13_cost_vs_v2: Test | null; vs_v3: Test | null; vs_v2: Test | null
  verdict_vs_v3: Verdict; verdict_vs_v2: Verdict
}
export interface HeldOutSide {
  pr_auc: { pr_auc: number } & Ci; roc_auc: { roc_auc: number } & Ci
  t_review: number; t_block: number; total_cost: number; fraud_allowed: number; legit_reviewed_pct: number
  legit_blocked: number; block_precision: number; block_recall: number
}
export interface HistoryRow {
  version: string; model: string; pr_auc: number; ci_low: number; ci_high: number; total_cost: number
  fraud_allowed: number; legit_blocked: number; honest: boolean; note: string; source: string
}
// The latest run of the retraining job (scripts/retrain.py).
export interface RetrainingGate {
  gate_rule: string; runs_in_log: number
  latest: {
    run_at: string; as_of_day: number; label_maturity_days: number; last_fully_labelled_day: number
    train_days: number[]; validation_days: number[]; n_train_rows: number; n_train_fraud: number
    feedback: { feedback_labels_found?: number; matured_feedback_labels: number; labels_changed: number }
    champion: { name: string; version: string; trained_through_day: number; validation_pr_auc: number }
    challenger: { validation_pr_auc: number; calibration: string; t_review: number; t_block: number }
    pr_auc_difference: number; ci_low: number; ci_high: number
    decision: 'promote' | 'keep'; reason: string; registered_version: string | null
  }
}
export interface CalibrationBin { from: number; to: number; n: number; n_fraud: number; mean_predicted: number; observed_rate: number }
// Rule baselines (scripts/rule_baselines.py): one block of measures per set of days.
export interface RuleResult {
  n_rows: number; n_fraud: number; recall: number | null; precision: number | null; total_cost: number
  fraud_allowed: number; fraud_allowed_amount: number; review_rate: number; block_rate: number
  legit_blocked: number; legit_reviewed_pct: number
}
export interface RuleRow {
  key: string; label: string; description: string; tier: string
  design_days: RuleResult; days_11_13: RuleResult; days_14_16: RuleResult
}
export interface RuleBaselines {
  design_days: number[]; how_rules_were_made: string; tier_rule: string
  cut_off_search: { cut_off: number; candidate_rule: string }
  rules: RuleRow[]; best_rule: string; best_rule_chosen_by: string; caveat: string
  v3: { days_11_13: RuleResult & { note: string }; days_14_16: RuleResult & { note: string } }
}
export interface FinalModelSummary {
  available: boolean; missing_sections?: string[]
  final_model_key: string
  validation: { evaluated_on: string; significance_rule: string; stacking_note: string; leaderboard: LeaderboardRow[] }
  decisions: {
    calibration: string; isotonic_rejected_because: string | null; threshold_rule: string
    point: Omit<HeldOutSide, 'pr_auc' | 'roc_auc'>; odds_factor_to_cliff: number; baselines: Record<string, number>
  }
  held_out: {
    days: number[]; n_rows: number; n_fraud: number; decision_rule: string; verdict: string; deploy_v3: boolean
    v3: HeldOutSide; v2: HeldOutSide; difference: { pr_auc: Test; roc_auc: Test; cost: Test }; baselines: Record<string, number>
  }
  history: HistoryRow[]
  curves: null | {
    curves_on: string; calibration_on: string; pr_note: string; roc_note: string
    curves: Record<string, { label: string; pr: { recall: number; precision: number }[]; roc: { fpr: number; tpr: number }[] }>
    calibration: Record<string, { label: string; bins: CalibrationBin[]; brier: number; ece: number; mean_predicted: number; base_rate: number }>
  }
  rules: RuleBaselines | null
  retraining: RetrainingGate | null
  sources: Record<string, string>
}

// Explainability page (GET /ops/results/explainability) and POST /ops/explain.
export interface FeatureImportance { feature: string; fraud_mean_abs: number; fraud_mean: number; legit_mean_abs: number; legit_mean: number }
export interface Scenario {
  id: string; title: string; rule: string; group_size: number; actual_fraud: number; expected_tier: Tier
  transaction: { step: number; type: string; nameOrig: string; nameDest: string; amount: number
    oldbalanceOrg: number; newbalanceOrig: number; oldbalanceDest: number; newbalanceDest: number }
  features: Record<string, number | boolean>
}
export interface BreakdownRow {
  group: string; n_rows: number; n_fraud: number; recall: number | null; block_recall: number | null
  fraud_allowed: number; review_rate: number; block_rate: number; legit_blocked: number
  amount_from?: number; amount_to?: number
}
export interface ExplainabilityData {
  global: null | { _source: string; days: number[]; n_fraud: number; n_legit_sample: number; units: string; model: { name: string; version: string }; features: FeatureImportance[] }
  breakdown: null | { _source: string; days: number[]; n_rows: number; n_fraud: number; what_this_is: string; check: string
    quartiles_of: string; by_type: BreakdownRow[]; by_amount_quartile: BreakdownRow[] }
  scenarios: Scenario[]; scenarios_source: string | null
}
export type ExplainResult = Explanation & { fraud_probability: number; raw_score: number }

// Decisions API, policy, batch scoring and business KPIs (/v1), and the stage reports.
export type Decision = 'APPROVE' | 'STEP_UP' | 'BLOCK'
export interface KpiValue { value: number | null; unit: string; definition: string; count?: number; of?: number }
export interface BusinessKpis {
  fraud_loss_prevented: KpiValue
  money_at_risk_in_queue: KpiValue & { cases: number }
  step_up_rate: KpiValue
  step_up_outcomes: { value: Record<string, number>; settled: number; pass_rate: number | null }
  false_block_rate: KpiValue & { blocked: number }
  analyst_workload: KpiValue & { decided_last_24h: number; analysts_active_last_24h: number; per_analyst_last_24h: number | null }
  p95_decision_ms: KpiValue & { window: string }
  decisions_api: { count: number; by_decision: Partial<Record<Decision, number>> }
  scored_payments: number
}
export interface RuleTest { field: string; op: string; value: unknown }
export interface Rule { id: string; description: string; action: 'STEP_UP' | 'BLOCK'; enabled?: boolean; when: { all?: RuleTest[]; any?: RuleTest[] } }
export interface Policy {
  costs: { missed_fraud: 'amount'; false_block: number; step_up: number }
  lists: Record<string, string[]>
  rules: Rule[]
}
export interface PolicyEffect {
  counts: Record<Decision, number>
  fraud: { total: number; blocked: number; stepped_up: number; approved: number; amount_approved: number }
  legitimate: { total: number; blocked: number; stepped_up: number }
  rule_matches: Record<string, number>
  cost: number
}
export interface PolicyPreview {
  rows: number; fraud_rows: number; source: string; model_version: string; note: string
  active: PolicyEffect; proposed: PolicyEffect; change: Record<Decision, number> & { cost: number }
}
export interface PolicyVersion {
  version: number; status: 'proposed' | 'active' | 'superseded' | 'rejected' | 'withdrawn'; summary: string
  based_on: number | null; policy: Policy; preview: PolicyPreview | null; proposed_by: string; proposed_at: string
  reviewed_by: string | null; reviewed_at: string | null; review_note: string; activated_at: string | null
}
export interface PolicyState {
  active: PolicyVersion; pending: PolicyVersion[]
  thresholds: { step_up: number; block: number; model: string; editable: false; note: string }
  fields: Record<string, 'text' | 'number' | 'bool'>; operators: string[]; actions: string[]
}
export interface BatchJob {
  batch_id: string; submitted_by: string; filename: string; rows: number; policy_version: number; model_version: string
  created_at: string; results_url: string
  summary: {
    rows: number; label_column: string | null
    decisions: Record<Decision, { count: number; amount: number }>
    rule_matches: Record<string, number>
    with_labels?: { fraud: number; fraud_blocked: number; fraud_stepped_up: number; fraud_approved: number
      fraud_amount_approved: number; legitimate_blocked: number; legitimate_stepped_up: number; cost: number }
  }
}
export interface ApiClient {
  id: number; name: string; key_prefix: string; rate_limit_per_minute: number; is_active: boolean; created_by: string
  created_at: string; revoked_at: string | null; last_used_at: string | null
}
export interface ReportList { datasets: { dataset: string; reports: { name: string; title: string }[] }[] }
export interface Report { dataset: string; name: string; title: string; markdown: string; updated_at: number }

// Results page (GET /ops/results/compare): PaySim v3, IEEE-CIS v1 and v2 on their test days.
export type { ResultModel }
export interface PrAuc { pr_auc: number; ci_low: number; ci_high: number }
export interface RocAuc { roc_auc: number; ci_low: number; ci_high: number }
export interface CardAgeGroup {
  group: string; n_rows: number; n_fraud: number; pr_auc: PrAuc
  fraud_caught: number; recall: number; review_rate: number; legit_blocked: number; total_cost: number
}
export interface ResultsComparison {
  available: boolean; missing_sections?: string[]
  models: ResultModel[]; pr_note: string
  v1_under_v2_costs: { total_cost: number; fraud_caught: number; review_rate: number; legit_blocked: number }
  card_age: { review_cap: number; rule: string; groups: Record<'v2' | 'v1', CardAgeGroup[]> }
  without_matured_labels: { pr_auc: Interval; share_of_gain: number } | null
  kaggle: { public_score: number; private_score: number; reported_on: string } | null
  paysim_balance: { with: number; without: number }
  sources: Record<string, string>
}

// IEEE-CIS model v2's recorded sections (GET /ops/results/datasets/ieee_cis/v2), as recorded.
export interface CapPoint {
  total_cost: number; n_fraud: number; fraud_caught: number; recall: number; review_rate: number; legit_blocked: number
  t_review: number; t_block: number
}
export interface IeeeCisDay {
  day: number; n_rows: number; n_fraud: number; approve: number; review: number; block: number
  fraud_caught: number; legit_blocked: number; review_rate: number; total_cost: number
}
export interface AblationRow {
  group: string; added?: string; n_features?: number; kept?: boolean; pr_auc?: PrAuc; roc_auc?: RocAuc
  pr_auc_difference_vs_without?: number
}
export interface IeeeCisV2 {
  available: boolean; missing_sections?: string[]
  features: {
    card_identity_separation_days_1_121: { n_cards: number; n_rows: number; share_of_repeated_cards_with_one_label: number }
    v_reduction: { n_columns: number; n_groups: number; n_kept: number }
  }
  feature_ablation: {
    rule: string; validation_days: [number, number][]; n_validation_rows: number; n_validation_fraud: number
    n_features_chosen: number; rows: AblationRow[]
  }
  tuning: {
    proposed: string; best_single_model: string
    families: Record<string, { trials_complete?: number; trials_pruned?: number; validation_pooled: { pr_auc: PrAuc; roc_auc: RocAuc } }>
    blend: { weights: Record<string, number>; kept: boolean; pr_auc_difference_blend_minus_best_single: Test
      weights_chosen_on_validation_days: [number, number]; tested_on_validation_days: [number, number] }
  }
  models: {
    trained_on_days: [number, number]; scored_on_days: [number, number]; n_rows: number; n_fraud: number; proposed: string
    models: Record<string, { pr_auc: PrAuc; roc_auc: RocAuc }>
    v1: { model: string; pr_auc: PrAuc; roc_auc: RocAuc }
    proposed_minus_v1: { pr_auc: Test }
  }
  decisions: {
    days: [number, number]; costs: { false_block: { at_least: number; share_of_amount: number }; review: number }
    threshold_rule: string; main_review_cap: number
    calibration: { method: string
      check_day_metrics: Record<string, { brier: number; ece: number; mean_predicted: number; base_rate: number }>
      after: { brier: number; ece: number; mean_predicted: number; base_rate: number } }
    v2: Record<string, CapPoint>; v1: { calibration: string; points: Record<string, CapPoint> }
  }
  test_days: {
    days: [number, number]; n_rows: number; n_fraud: number; note: string; main_review_cap: number; best_rule: string
    ranking: Record<string, { pr_auc: PrAuc; roc_auc: RocAuc }>
    v2_minus_v1: { pr_auc: Test; roc_auc: Test }
    under_v2_costs: Record<string, Record<string, CapPoint>>
    pr_auc_by_week: { days: [number, number]; n_rows: number; n_fraud: number; v2_pr_auc: number; v1_pr_auc: number }[]
    drift_top_features: {
      reference_days: [number, number]
      features: { feature: string; psi_of_present_values: number; missing_share_reference: number; missing_share_test: number }[]
    }
    explanations: { model: string; top_features: { feature: string; mean_abs_shap: number; reason: string }[] }
    registration: { conditions: Record<string, boolean>; registered: string | null }
  }
  test_day_curves: { by_day: IeeeCisDay[]; review_cap: number; thresholds: { t_review: number; t_block: number } }
  by_card_age: Record<'v2' | 'v1', Record<string, CardAgeGroup>>
  without_matured_labels?: {
    test_days: { pr_auc: PrAuc; share_of_v2_pr_auc_gain_over_v1_lost_without_them: number; v2_minus_this: Test }
  }
  label_delay?: { delays: { delay_days: number; pr_auc: PrAuc; share_of_rows_with_a_matured_label: number }[] }
  kaggle?: { public_score: number; private_score: number; reported_on: string }
  sources: Record<string, string>
}

// IEEE-CIS replay on this computer (/ops/ieee-cis), refused in the public demo.
export type IeeeTier = 'approve' | 'review' | 'block'
export interface IeeeEvent {
  position: number; transaction_id: number; fraud_probability: number; tier: IeeeTier; actual_fraud: number
  scored_at: string; day: number; amount: number; product: string; card: string
}
export interface IeeeCounts {
  n: number; fraud: number; approve: number; review: number; block: number; caught: number; missed: number; wrongful_blocks: number
}
export interface IeeeLocalStatus { available: boolean; reason?: string; loaded?: boolean }
export interface IeeeReplayState {
  model: string; thresholds: { t_review: number; t_block: number }; review_cap: number; days: [number, number]
  n_rows: number; n_fraud: number; replayed: IeeeCounts; events: IeeeEvent[]
}
export interface IeeeCase extends IeeeEvent {
  thresholds: { t_review: number; t_block: number }; model: string
  explanation: { base_value: number; units: 'log-odds'; model: string
    contributions: { feature: string; label: string; shap_value: number; feature_value: number | null }[] }
  card_history: { transaction_id: number; day: number; amount: number; product: string; label: string }[]
  similar_cases: { transaction_id: number; day: number; amount: number; fraud_probability: number; label: string }[]
  decisions: { id: number; action: string; note: string; actor: string; role: string; created_at: string }[]
}
export interface IeeeSimulatorData {
  days: [number, number]; model: string; thresholds: { t_review: number; t_block: number }; review_cap: number
  costs: { false_block: { at_least: number; share_of_amount: number }; review: number }
  probability: number[]; label: number[]; amount: number[]
}

export const reportFigureUrl = (dataset: string, file: string) => `${BASE}/ops/reports/${dataset}/${file}`

async function download(path: string) {
  const response = await fetch(BASE + path, { headers: { Authorization: `Bearer ${getToken()}` } })
  if (!response.ok) throw new ApiError(response.status, 'Could not download the file.')
  return response.blob()
}

export const api = {
  login: (username: string, password: string) => post<Session>('/ops/auth/login', { username, password }),
  me: () => request<{ username: string; role: Role }>('/ops/auth/me'),
  status: () => request<ServiceStatus>('/ops/status'),
  overview: () => request<Overview>('/ops/overview'),
  cases: (params: { status?: string; sort?: string; q?: string; type?: string; min_amount?: number; limit?: number; offset?: number }) =>
    request<CaseList>(`/ops/cases${query(params)}`),
  caseDetail: (id: number) => request<CaseDetail>(`/ops/cases/${id}`),
  decide: (id: number, action: string, note: string) => post<{ status: string }>(`/ops/cases/${id}/decision`, { action, note }),
  decideMany: (case_ids: number[], action: string, note: string) =>
    post<{ decided: number[]; failed: { case_id: number; error: string }[] }>('/ops/cases/bulk-decision', { case_ids, action, note }),
  addNote: (id: number, note: string) => post<{ status: string }>(`/ops/cases/${id}/notes`, { note }),
  drift: () => request<Drift>('/ops/monitoring/drift'),
  simulator: (split: string) => request<SimulatorData>(`/ops/simulator/scores${query({ split })}`),
  propose: (body: Record<string, unknown>) => post<{ status: string; applied: boolean }>('/ops/thresholds/proposals', body),
  models: () => request<{ active: string; versions: ModelVersion[] }>('/ops/models'),
  rollback: (version: string | null, reason: string) => post<{ active: string; from: string }>('/ops/models/rollback', { version, reason }),
  summary: () => request<ResultsSummary>('/ops/results/summary'),
  finalModel: () => request<FinalModelSummary>('/ops/results/model_comparison'),
  datasetResults: (dataset: string) => request<DatasetSummary>(`/ops/results/datasets/${dataset}`),
  explainability: () => request<ExplainabilityData>('/ops/results/explainability'),
  explain: (body: Record<string, unknown>) => post<ExplainResult>('/ops/explain', body),
  audit: (params: { actor?: string; action?: string; entity_type?: string; q?: string; limit?: number; offset?: number }) =>
    request<{ total: number; limit: number; offset: number; actions: string[]; rows: AuditRow[] }>(`/ops/audit${query(params)}`),
  kpis: () => request<BusinessKpis>('/ops/kpis'),
  streamedDecisions: (after?: number, limit = 100) => request<{ decisions: StreamedDecision[]; last_id: number | null }>(
    `/ops/stream/decisions${query({ after, limit })}`),
  streamSummary: (window = 60) => request<StreamSummary>(`/ops/stream/summary${query({ window })}`),
  policy: () => request<PolicyState>('/ops/policy'),
  policyVersions: () => request<{ versions: PolicyVersion[] }>('/ops/policy/versions'),
  previewPolicy: (policy: Policy) => post<PolicyPreview>('/ops/policy/preview', { policy }),
  proposePolicy: (policy: Policy, summary: string) => post<PolicyVersion>('/ops/policy/proposals', { policy, summary }),
  approvePolicy: (version: number, note: string) => post<PolicyVersion>(`/ops/policy/proposals/${version}/approve`, { note }),
  rejectPolicy: (version: number, note: string) => post<PolicyVersion>(`/ops/policy/proposals/${version}/reject`, { note }),
  rollbackPolicy: (version: number, reason: string) => post<PolicyVersion>('/ops/policy/rollback', { version, reason }),
  policyYaml: () => download('/ops/policy/active.yaml'),
  batches: () => request<{ batches: BatchJob[] }>('/ops/batch'),
  submitBatch: (csv: string, filename: string) =>
    request<BatchJob>(`/ops/batch${query({ filename })}`, { method: 'POST', body: csv, headers: { 'Content-Type': 'text/csv' } }),
  batchCsv: (job: BatchJob) => download(job.results_url),
  clients: () => request<{ clients: ApiClient[] }>('/ops/api-keys'),
  createClient: (name: string, rate_limit_per_minute?: number) =>
    post<ApiClient & { api_key: string }>('/ops/api-keys', { name, rate_limit_per_minute }),
  rotateClient: (id: number) => post<ApiClient & { api_key: string }>(`/ops/api-keys/${id}/rotate`, {}),
  revokeClient: (id: number) => post<ApiClient>(`/ops/api-keys/${id}/revoke`, {}),
  compare: () => request<ResultsComparison>('/ops/results/compare'),
  ieeeCisV2: () => request<IeeeCisV2>('/ops/results/datasets/ieee_cis/v2'),
  ieeeLocalStatus: () => request<IeeeLocalStatus>('/ops/ieee-cis/status'),
  ieeeReplay: () => request<IeeeReplayState>('/ops/ieee-cis/replay'),
  ieeeReplayNext: (count: number) =>
    post<{ events: IeeeEvent[]; replayed: IeeeCounts; finished: boolean }>(`/ops/ieee-cis/replay/next${query({ count })}`, {}),
  ieeeReplayReset: () => post<{ replayed: IeeeCounts }>('/ops/ieee-cis/replay/reset', {}),
  ieeeQueue: () => request<{ cases: IeeeEvent[]; replayed: IeeeCounts }>('/ops/ieee-cis/queue'),
  ieeeCase: (id: number) => request<IeeeCase>(`/ops/ieee-cis/cases/${id}`),
  ieeeDecide: (id: number, action: string, note: string) =>
    post<{ decisions: IeeeCase['decisions'] }>(`/ops/ieee-cis/cases/${id}/decision`, { action, note }),
  ieeeSimulator: () => request<IeeeSimulatorData>('/ops/ieee-cis/simulator'),
  reports: () => request<ReportList>('/ops/reports'),
  report: (dataset: string, name: string) => request<Report>(`/ops/reports/${dataset}/${name}`),
  auditCsv: async (params: { actor?: string; action?: string; q?: string }) => {
    const response = await fetch(`${BASE}/ops/audit/export.csv${query(params)}`, { headers: { Authorization: `Bearer ${getToken()}` } })
    if (!response.ok) throw new ApiError(response.status, 'Could not export the audit log.')
    return response.blob()
  },
}

export function streamUrl(speed: number, restart: boolean) {
  const params = query({ token: getToken() ?? '', speed, restart: restart ? 'true' : undefined })
  if (BASE.startsWith('http')) {
    // The API is on another host: same address, WebSocket scheme.
    return `${BASE.replace(/^http/, 'ws')}/ops/stream${params}`
  }
  const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${protocol}://${window.location.host}${BASE}/ops/stream${params}`
}
