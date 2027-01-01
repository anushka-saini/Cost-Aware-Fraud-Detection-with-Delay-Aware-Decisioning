import { useQuery } from '@tanstack/react-query'
import { RotateCcw } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Async, Legend, Note, PageHeader } from '@/components/common'
import { LocalOnly } from '@/components/LocalOnly'
import { Button, Card, CardBody, CardHeader, Slider } from '@/components/ui'
import { api, type IeeeSimulatorData } from '@/lib/api'
import { ExactCosts, raiseToCap } from '@/lib/exactCosts'
import { LOG_MIN, toPosition, toThreshold } from '@/lib/simulator'
import { cn, fmt } from '@/lib/utils'

const logTick = (position: number) => (position >= 0 ? '1' : `1e${Math.round(position)}`)
const NO_CAP = 0.5 // the slider's right end: no cap

function Control({ label, value, hint, children }: { label: string; value: string; hint: string; children: ReactNode }) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium">{label}</span>
        <span className="tabular font-mono text-[13px]">{value}</span>
      </div>
      {children}
      <div className="mt-1 text-xs text-muted">{hint}</div>
    </div>
  )
}

function Figure({ label, value, delta, sub, format = fmt.compact }: {
  label: string; value: string; delta: number; sub?: string; format?: (v: number) => string
}) {
  const changed = Math.abs(delta) > 1e-9
  return (
    <Card className="p-4">
      <div className="text-xs font-medium text-muted">{label}</div>
      <div className="tabular mt-1 text-2xl font-semibold tracking-tight">{value}</div>
      <div className={cn('tabular mt-1 text-xs', !changed ? 'text-muted' : delta < 0 ? 'text-allow-ink' : 'text-block-ink')}>
        {sub ?? (changed ? `${delta > 0 ? '▲' : '▼'} ${format(Math.abs(delta))} vs registered` : 'same as registered')}
      </div>
    </Card>
  )
}

function Workbench({ data }: { data: IeeeSimulatorData }) {
  const start = { review: toPosition(data.thresholds.t_review), block: data.thresholds.t_block,
    atLeast: data.costs.false_block.at_least, share: data.costs.false_block.share_of_amount, reviewCost: data.costs.review, cap: NO_CAP }
  const [review, setReview] = useState(start.review)
  const [block, setBlock] = useState(start.block)
  const [atLeast, setAtLeast] = useState(start.atLeast)
  const [share, setShare] = useState(start.share)
  const [reviewCost, setReviewCost] = useState(start.reviewCost)
  const [cap, setCap] = useState(start.cap)
  const reset = () => { setReview(start.review); setBlock(start.block); setAtLeast(start.atLeast); setShare(start.share); setReviewCost(start.reviewCost); setCap(start.cap) }

  const model = useMemo(() => new ExactCosts(data.probability, data.label, data.amount, { at_least: atLeast, share_of_amount: share }),
    [data, atLeast, share])
  const tBlock = Math.max(block, toThreshold(review))
  const fits = (position: number) => cap >= NO_CAP || model.outcome(toThreshold(position), tBlock, reviewCost).reviewRate <= cap
  const effective = raiseToCap(review, toPosition(tBlock), fits)
  const capped = effective > review + 1e-9
  const tReview = toThreshold(effective)
  const now = model.outcome(tReview, tBlock, reviewCost)
  const base = model.outcome(data.thresholds.t_review, data.thresholds.t_block, reviewCost)

  const curve = useMemo(() => {
    const top = toPosition(tBlock)
    return Array.from({ length: 161 }, (_, i) => {
      const position = LOG_MIN + ((top - LOG_MIN) * i) / 160
      const o = model.outcome(toThreshold(position), tBlock, reviewCost)
      return { position, cost: Math.max(o.totalCost, 1), withinCap: cap >= NO_CAP || o.reviewRate <= cap, reviewRate: o.reviewRate, caught: o.fraudCaught }
    })
  }, [model, tBlock, reviewCost, cap])
  const allowed = curve.filter((p) => p.withinCap)
  const cheapest = allowed.reduce((best, p) => (p.cost < best.cost ? p : best), allowed[0] ?? curve[curve.length - 1])

  return (
    <div className="grid gap-4 xl:grid-cols-[20rem_1fr]">
      <Card className="self-start">
        <CardHeader title="Settings" action={<Button size="sm" variant="ghost" onClick={reset}><RotateCcw className="h-3.5 w-3.5" />Reset</Button>} />
        <CardBody className="space-y-5">
          <Control label="Review threshold" value={fmt.threshold(toThreshold(review))} hint="Below this a transaction is approved. Logarithmic scale.">
            <Slider aria-label="Review threshold" min={LOG_MIN} max={0} step={0.01} value={[review]} onValueChange={([v]) => setReview(v)} />
          </Control>
          <Control label="Block threshold" value={tBlock.toFixed(3)} hint="At or above this a transaction is blocked automatically.">
            <Slider aria-label="Block threshold" min={0.05} max={1} step={0.005} value={[block]} onValueChange={([v]) => setBlock(v)} />
          </Control>
          <Control label="Review cap" value={cap >= NO_CAP ? 'none' : fmt.pct(cap, 1)}
            hint={capped ? `Applied: review threshold raised to ${fmt.threshold(tReview)}.`
              : `Most transactions the team can review, as a share of all; right end: no cap. The registered thresholds kept to ${fmt.pct(data.review_cap, 0)} on days 122–151.`}>
            <Slider aria-label="Review cap" min={0.01} max={NO_CAP} step={0.005} value={[cap]} onValueChange={([v]) => setCap(v)} />
          </Control>
          <div className="border-t pt-4">
            <div className="mb-3 text-xs font-medium tracking-wide text-muted uppercase">Cost assumptions</div>
            <div className="space-y-5">
              <Control label="Wrongful block, at least" value={fmt.money(atLeast)} hint="A blocked legitimate payment costs this or the share below, whichever is larger.">
                <Slider aria-label="Smallest cost of a wrongful block" min={1} max={100} step={1} value={[atLeast]} onValueChange={([v]) => setAtLeast(v)} />
              </Control>
              <Control label="Wrongful block, share of the amount" value={fmt.pct(share, 0)} hint="For larger payments the loss grows with the amount.">
                <Slider aria-label="Wrongful block cost as a share of the amount" min={0} max={0.5} step={0.01} value={[share]} onValueChange={([v]) => setShare(v)} />
              </Control>
              <Control label="Review" value={fmt.money(reviewCost)} hint="Per transaction sent to review. A missed fraud always costs its amount.">
                <Slider aria-label="Cost of a review" min={0.5} max={20} step={0.5} value={[reviewCost]} onValueChange={([v]) => setReviewCost(v)} />
              </Control>
            </div>
          </div>
        </CardBody>
      </Card>

      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Figure label="Total cost" value={fmt.money(now.totalCost)} delta={now.totalCost - base.totalCost} format={fmt.money} />
          <Figure label="Fraud caught" value={`${fmt.int(now.fraudCaught)} of ${fmt.int(now.nFraud)}`} delta={base.fraudCaught - now.fraudCaught}
            sub={`${fmt.pct(now.recall, 1)}; ${fmt.money(now.fraudAllowedAmount)} let through`} />
          <Figure label="Review rate" value={fmt.pct(now.reviewRate)} delta={now.reviewRate - base.reviewRate}
            sub={`${fmt.int(now.reviewed)} transactions`} />
          <Figure label="Wrongful blocks" value={fmt.int(now.legitBlocked)} delta={now.legitBlocked - base.legitBlocked} format={fmt.int} />
        </div>

        <Card>
          <CardHeader title="Total cost against the review threshold"
            description="Block threshold held where it is. Points to the left of the cap line send more than the cap to review."
            action={<Legend items={[{ label: 'Total cost', color: 'var(--series-1)' }]} />} />
          <CardBody>
            <div className="h-80">
              <ResponsiveContainer>
                <LineChart data={curve} margin={{ top: 24, right: 24, bottom: 4, left: 8 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="position" type="number" domain={[LOG_MIN, 0]} ticks={[-7, -6, -5, -4, -3, -2, -1, 0]} tickFormatter={logTick}
                    tickLine={false} axisLine={false} label={{ value: 'Review threshold (calibrated probability)', position: 'insideBottom', offset: -2, fontSize: 11 }} height={36} />
                  <YAxis scale="log" domain={['auto', 'auto']} tickFormatter={(v) => fmt.compact(v)} tickLine={false} axisLine={false} width={52} allowDataOverflow
                    label={{ value: 'Total cost', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                  <Tooltip cursor={{ stroke: 'var(--text-muted)', strokeDasharray: '3 3' }} content={({ active, payload }) => {
                    if (!active || !payload?.length) return null
                    const p = payload[0].payload as (typeof curve)[number]
                    return (
                      <div className="rounded-md border bg-surface px-2.5 py-2 text-xs shadow-md">
                        <div className="mb-1 font-medium">Review from {fmt.threshold(toThreshold(p.position))}</div>
                        <div className="tabular">Total cost {fmt.money(p.cost)}</div>
                        <div className="tabular text-secondary">{fmt.int(p.caught)} frauds caught</div>
                        <div className="tabular text-secondary">{fmt.pct(p.reviewRate)} sent to review{p.withinCap ? '' : ', over the cap'}</div>
                      </div>
                    )
                  }} />
                  <ReferenceLine x={start.review} stroke="var(--text-muted)" strokeDasharray="4 3" label={{ value: 'Registered', position: 'top', fontSize: 11 }} />
                  {cap < NO_CAP && allowed[0] && (
                    <ReferenceLine x={allowed[0].position} stroke="var(--review)" strokeDasharray="2 3" label={{ value: 'Cap', position: 'insideTopLeft', fontSize: 11 }} />
                  )}
                  <Line dataKey="cost" name="Total cost" type="stepAfter" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <ReferenceDot x={cheapest.position} y={cheapest.cost} r={4} fill="var(--surface)" stroke="var(--series-1)" strokeWidth={2}
                    label={{ value: cap >= NO_CAP ? 'Cheapest' : 'Cheapest within the cap', position: 'left', fontSize: 11 }} />
                  <ReferenceDot x={effective} y={Math.max(now.totalCost, 1)} r={6} fill="var(--text)" stroke="var(--surface)" strokeWidth={2}
                    label={{ value: 'Your setting', position: 'top', fontSize: 11 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </CardBody>
        </Card>

        <Note>
          Days {data.days[0]}–{data.days[1]} are the test days: use them to check a setting, not to choose one. The registered thresholds were chosen on days 122–151.
          Every figure here is exact, from all {fmt.int(model.n)} transactions.
        </Note>
      </div>
    </div>
  )
}

function Loaded() {
  const query = useQuery({ queryKey: ['ieee-simulator'], queryFn: api.ieeeSimulator, staleTime: Infinity })
  return (
    <Async query={query} rows={8} loading="Loading v2's scores for every transaction on days 152–182">
      {(data) => (
        <>
          <PageHeader title="Threshold simulator"
            description={`Move the thresholds, the review cap and the costs, and see what ${data.model} would have cost on days ${data.days[0]}–${data.days[1]}. Recomputed in the browser from every transaction's score.`} />
          <Workbench data={data} />
        </>
      )}
    </Async>
  )
}

export default function IeeeSimulator() {
  return <LocalOnly title="Threshold simulator"><Loaded /></LocalOnly>
}
