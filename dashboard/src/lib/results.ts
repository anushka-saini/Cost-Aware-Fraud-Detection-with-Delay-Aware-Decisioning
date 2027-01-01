// The Results page's numbers: what it shows for each model, worked out from the API's recorded values.
// Plain functions with no React, so they can be tested on their own.

export interface Interval { value: number; ci_low: number; ci_high: number }
export interface PrPoint { recall: number; precision: number }
export interface ModelCosts { missed_fraud: string; false_block: string; review: number }

export interface ResultModel {
  key: string; label: string; dataset: 'paysim' | 'ieee_cis'; days: [number, number]
  n_rows: number; n_fraud: number; pr_auc: Interval; roc_auc: Interval
  costs: ModelCosts; review_cap: number | null
  total_cost: number; best_rule: { label: string; total_cost: number }
  fraud_caught: number; review_rate: number; legit_blocked: number
  pr_curve: PrPoint[]
}

const four = (v: number) => v.toFixed(4)

export const intervalText = (i: Interval) => `${four(i.value)} [${four(i.ci_low)}, ${four(i.ci_high)}]`

export const savedVsRule = (m: ResultModel) => m.best_rule.total_cost - m.total_cost

export const caughtShare = (m: ResultModel) => (m.n_fraud ? m.fraud_caught / m.n_fraud : null)

export function costsText(m: ResultModel): string {
  const review = m.costs.review % 1 === 0 ? m.costs.review.toFixed(0) : String(m.costs.review)
  const cap = m.review_cap == null ? 'no review cap' : `review cap ${Math.round(m.review_cap * 100)}%`
  return `missed fraud ${m.costs.missed_fraud}, wrongful block ${m.costs.false_block}, review ${review}, ${cap}`
}

// One row per recall value, one column per model, for a line chart of precision against recall.
export type PrRow = Record<string, number>

export function prChartRows(models: ResultModel[]): PrRow[] {
  const byRecall = new Map<number, PrRow>()
  for (const model of models) {
    for (const point of model.pr_curve) {
      const row = byRecall.get(point.recall) ?? { recall: point.recall }
      row[model.key] = point.precision
      byRecall.set(point.recall, row)
    }
  }
  return [...byRecall.values()].sort((a, b) => a.recall - b.recall)
}
