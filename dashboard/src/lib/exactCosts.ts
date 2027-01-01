// IEEE-CIS model v2's costs, worked out exactly in the browser from every test-day transaction.
//
// Same rule as src/fraud/capped_thresholds.py: a fraud that is approved costs its amount, a legitimate
// transaction that is blocked costs max(at_least, share_of_amount x amount), every review costs `review`.

export interface BlockCost { at_least: number; share_of_amount: number }
export interface ExactOutcome {
  totalCost: number; nFraud: number; fraudCaught: number; fraudAllowed: number; fraudAllowedAmount: number
  reviewed: number; reviewRate: number; legitBlocked: number; recall: number
}

// First index whose value is >= target (values ascending).
function lowerBound(values: Float64Array, target: number) {
  let lo = 0, hi = values.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (values[mid] < target) lo = mid + 1
    else hi = mid
  }
  return lo
}

export class ExactCosts {
  readonly n: number
  readonly nFraud: number
  private probs: Float64Array
  private fraudBelow: Float64Array        // frauds among the first i, ascending by probability
  private fraudAmountBelow: Float64Array
  private legitBlockCostFrom: Float64Array
  private legitFrom: Float64Array

  constructor(probability: number[], label: number[], amount: number[], block: BlockCost) {
    const order = probability.map((_, i) => i).sort((a, b) => probability[a] - probability[b])
    this.n = order.length
    this.probs = Float64Array.from(order, (i) => probability[i])
    this.fraudBelow = new Float64Array(this.n + 1)
    this.fraudAmountBelow = new Float64Array(this.n + 1)
    order.forEach((row, k) => {
      const fraud = label[row] === 1
      this.fraudBelow[k + 1] = this.fraudBelow[k] + (fraud ? 1 : 0)
      this.fraudAmountBelow[k + 1] = this.fraudAmountBelow[k] + (fraud ? amount[row] : 0)
    })
    this.nFraud = this.fraudBelow[this.n]
    this.legitBlockCostFrom = new Float64Array(this.n + 1)
    this.legitFrom = new Float64Array(this.n + 1)
    for (let k = this.n - 1; k >= 0; k--) {
      const row = order[k]
      const legit = label[row] !== 1
      this.legitFrom[k] = this.legitFrom[k + 1] + (legit ? 1 : 0)
      this.legitBlockCostFrom[k] = this.legitBlockCostFrom[k + 1] + (legit ? Math.max(block.at_least, block.share_of_amount * amount[row]) : 0)
    }
  }

  outcome(tReview: number, tBlock: number, reviewCost: number): ExactOutcome {
    const block = Math.max(tBlock, tReview)
    const firstReviewed = lowerBound(this.probs, tReview)
    const firstBlocked = lowerBound(this.probs, block)
    const fraudAllowed = this.fraudBelow[firstReviewed]
    const fraudAllowedAmount = this.fraudAmountBelow[firstReviewed]
    const reviewed = firstBlocked - firstReviewed
    const legitBlocked = this.legitFrom[firstBlocked]
    return {
      totalCost: fraudAllowedAmount + this.legitBlockCostFrom[firstBlocked] + reviewCost * reviewed,
      nFraud: this.nFraud, fraudCaught: this.nFraud - fraudAllowed, fraudAllowed, fraudAllowedAmount,
      reviewed, reviewRate: this.n ? reviewed / this.n : 0, legitBlocked,
      recall: this.nFraud ? (this.nFraud - fraudAllowed) / this.nFraud : 0,
    }
  }
}

// The lowest slider position from `start` up to `end` whose review rate fits under the cap. The rate
// falls as the review threshold rises, so a bisection finds it. Returns `start` when it already fits.
export function raiseToCap(start: number, end: number, fits: (position: number) => boolean): number {
  if (fits(start) || start >= end) return start
  let lo = start, hi = end
  for (let i = 0; i < 50; i++) {
    const mid = (lo + hi) / 2
    if (fits(mid)) hi = mid
    else lo = mid
  }
  return hi
}
