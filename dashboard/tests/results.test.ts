import assert from 'node:assert/strict'
import { test } from 'node:test'
import { caughtShare, costsText, intervalText, prChartRows, type ResultModel, savedVsRule } from '../src/lib/results.ts'

const model = (over: Partial<ResultModel>): ResultModel => ({
  key: 'm', label: 'M', dataset: 'ieee_cis', days: [152, 182], n_rows: 100, n_fraud: 10,
  pr_auc: { value: 0.65420861, ci_low: 0.6395706, ci_high: 0.67057408 }, roc_auc: { value: 0.9, ci_low: 0.89, ci_high: 0.91 },
  costs: { missed_fraud: 'its amount', false_block: 'the larger of 25 or 10% of the amount', review: 3 }, review_cap: 0.1,
  total_cost: 114629.208, best_rule: { label: 'Rule engine', total_cost: 240718.488 },
  fraud_caught: 7, review_rate: 0.1165, legit_blocked: 49, pr_curve: [], ...over,
})

test('intervals show four decimals, as everywhere else on the dashboard', () => {
  assert.equal(intervalText(model({}).pr_auc), '0.6542 [0.6396, 0.6706]')
})

test('money saved is the best rule\'s cost minus the model\'s', () => {
  assert.equal(savedVsRule(model({})).toFixed(2), '126089.28')
  assert.equal(savedVsRule(model({ total_cost: 32586, best_rule: { label: 'r', total_cost: 196675 } })), 164089)
})

test('fraud caught is a share of the fraud on the test days', () => {
  assert.equal(caughtShare(model({})), 0.7)
  assert.equal(caughtShare(model({ n_fraud: 0 })), null)
})

test('the costs line names every price and the review cap', () => {
  assert.equal(costsText(model({})),
    'missed fraud its amount, wrongful block the larger of 25 or 10% of the amount, review 3, review cap 10%')
  assert.equal(costsText(model({ costs: { missed_fraud: 'its amount', false_block: '5', review: 1 }, review_cap: null })),
    'missed fraud its amount, wrongful block 5, review 1, no review cap')
})

test('PR curves of several models share one row per recall value', () => {
  const a = model({ key: 'a', pr_curve: [{ recall: 0, precision: 1 }, { recall: 0.5, precision: 0.8 }] })
  const b = model({ key: 'b', pr_curve: [{ recall: 0.5, precision: 0.4 }, { recall: 0, precision: 0.9 }] })
  assert.deepEqual(prChartRows([a, b]), [{ recall: 0, a: 1, b: 0.9 }, { recall: 0.5, a: 0.8, b: 0.4 }])
})
