import { fmt } from '@/lib/utils'

// Where a score sits between 0 and its thresholds, on a log scale so that a
// probability of 0.0002 and one of 0.6 are both visible.
export function ScoreScale({ value, tReview, tBlock }: { value: number; tReview: number; tBlock: number }) {
  const floor = Math.min(tReview / 100, 1e-6)
  const x = (v: number) => (Math.log10(Math.max(v, floor)) - Math.log10(floor)) / (0 - Math.log10(floor)) * 100
  return (
    <div className="mt-3">
      <div className="relative h-2 rounded-full bg-surface-2">
        <span className="absolute inset-y-0 rounded-l-full bg-allow/50" style={{ left: 0, width: `${x(tReview)}%` }} />
        <span className="absolute inset-y-0 bg-review/60" style={{ left: `${x(tReview)}%`, width: `${x(tBlock) - x(tReview)}%` }} />
        <span className="absolute inset-y-0 rounded-r-full bg-block/60" style={{ left: `${x(tBlock)}%`, right: 0 }} />
        <span className="absolute -top-1 h-4 w-1 -translate-x-1/2 rounded bg-text ring-2 ring-surface" style={{ left: `${x(value)}%` }} />
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-muted">
        <span>allow below {fmt.threshold(tReview)}</span><span>block from {fmt.threshold(tBlock)}</span>
      </div>
    </div>
  )
}
