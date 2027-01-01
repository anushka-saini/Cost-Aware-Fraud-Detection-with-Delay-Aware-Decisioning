import assert from 'node:assert/strict'
import { test } from 'node:test'
import { ExactCosts, raiseToCap } from '../src/lib/exactCosts.ts'

// Six transactions: two frauds (amounts 100 and 40), four legitimate (amounts 10, 300, 20, 500).
const probability = [0.9, 0.2, 0.05, 0.7, 0.3, 0.01]
const label = [1, 1, 0, 0, 0, 0]
const amount = [100, 40, 10, 300, 20, 500]
const costs = new ExactCosts(probability, label, amount, { at_least: 25, share_of_amount: 0.1 })

test('each tier costs what the Python rule says', () => {
  // Review from 0.25, block from 0.8: 0.9 blocked (fraud), 0.7 and 0.3 reviewed, the rest approved.
  const o = costs.outcome(0.25, 0.8, 3)
  assert.equal(o.fraudAllowed, 1)
  assert.equal(o.fraudAllowedAmount, 40)
  assert.equal(o.reviewed, 2)
  assert.equal(o.legitBlocked, 0)
  assert.equal(o.totalCost, 40 + 2 * 3)
  assert.equal(o.reviewRate, 2 / 6)
})

test('a wrongful block costs the larger of the floor and the share of the amount', () => {
  // Block from 0.25: the 300 legitimate one costs 30, the 20 one costs the floor of 25.
  const o = costs.outcome(0.25, 0.25, 1)
  assert.equal(o.legitBlocked, 2)
  assert.equal(o.totalCost, 40 + 30 + 25)
  assert.equal(o.fraudCaught, 1)
})

test('a threshold equal to a probability counts that transaction as flagged', () => {
  assert.equal(costs.outcome(0.2, 2, 1).fraudAllowed, 0)
  assert.equal(costs.outcome(0.2000001, 2, 1).fraudAllowed, 1)
})

test('the review cap raises the review threshold only as far as needed', () => {
  const rate = (p: number) => costs.outcome(p, 0.8, 1).reviewRate
  assert.equal(raiseToCap(0.1, 0.8, (p) => rate(p) <= 1), 0.1)
  const raised = raiseToCap(0.1, 0.8, (p) => rate(p) <= 2 / 6)
  assert.ok(raised > 0.2 && raised <= 0.3 + 1e-9, String(raised))
})
