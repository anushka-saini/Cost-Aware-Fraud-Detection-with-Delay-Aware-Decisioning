import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Async, EmptyState, Kpi, Note, PageHeader } from '@/components/common'
import { LOADING_NOTE, LocalOnly } from '@/components/LocalOnly'
import { Button, Card, Select, Table, Td, Th } from '@/components/ui'
import { api, type IeeeEvent, type IeeeReplayState } from '@/lib/api'
import { IeeeTierBadge, TruthCell } from '@/lib/ieeeTier'
import { cn, fmt } from '@/lib/utils'

const SPEEDS = [1, 2, 5, 10]
const MAX_ROWS = 200

function Feed({ state }: { state: IeeeReplayState }) {
  const client = useQueryClient()
  const navigate = useNavigate()
  const [speed, setSpeed] = useState(2)
  const [running, setRunning] = useState(false)
  const [rows, setRows] = useState<IeeeEvent[]>(state.events)
  const [counts, setCounts] = useState(state.replayed)
  const [error, setError] = useState<string | null>(null)
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => {
    if (!running) return
    let cancelled = false
    const tick = async () => {
      const started = performance.now()
      try {
        const next = await api.ieeeReplayNext(speed)
        if (cancelled) return
        setRows((old) => [...next.events.slice().reverse(), ...old].slice(0, MAX_ROWS))
        setCounts(next.replayed)
        if (next.finished) { setRunning(false); return }
        client.invalidateQueries({ queryKey: ['ieee-queue'] })
      } catch (e) {
        setError(e instanceof Error ? e.message : 'The replay stopped')
        setRunning(false)
        return
      }
      timer.current = window.setTimeout(tick, Math.max(0, 1000 - (performance.now() - started)))
    }
    tick()
    return () => { cancelled = true; window.clearTimeout(timer.current) }
  }, [running, speed, client])

  const reset = useMutation({
    mutationFn: api.ieeeReplayReset,
    onSuccess: (r) => { setRunning(false); setRows([]); setCounts(r.replayed); client.invalidateQueries({ queryKey: ['ieee-queue'] }) },
  })

  const share = (n: number) => (counts.n ? fmt.pct(n / counts.n, 1) : undefined)
  const position = counts.n

  return (
    <>
      <PageHeader title="Live feed"
        description={`Days ${state.days[0]}–${state.days[1]} replayed in time order, one transaction at a time, through ${state.model}: features, blend, calibration, tier. Review from ${fmt.threshold(state.thresholds.t_review)}, block from ${fmt.threshold(state.thresholds.t_block)}.`}
        actions={<>
          <Select aria-label="Replay speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} disabled={running} className="w-36">
            {SPEEDS.map((s) => <option key={s} value={s}>{s} per second</option>)}
          </Select>
          {running
            ? <Button onClick={() => setRunning(false)}><Pause className="h-4 w-4" />Pause</Button>
            : <Button variant="primary" disabled={position >= state.n_rows} onClick={() => { setError(null); setRunning(true) }}>
                <Play className="h-4 w-4" />{position ? 'Continue' : 'Start'}</Button>}
          <Button onClick={() => reset.mutate()} disabled={reset.isPending}><RotateCcw className="h-4 w-4" />Restart</Button>
        </>} />

      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-6">
        <Kpi label="Replayed" value={fmt.int(position)} hint={`of ${fmt.int(state.n_rows)} on days ${state.days[0]}–${state.days[1]}`} />
        <Kpi label="Approved" value={fmt.int(counts.approve)} hint={share(counts.approve)} />
        <Kpi label="Sent to review" value={fmt.int(counts.review)} hint={share(counts.review)} />
        <Kpi label="Blocked" value={fmt.int(counts.block)} hint={share(counts.block)} />
        <Kpi label="Fraud caught" value={`${fmt.int(counts.caught)} of ${fmt.int(counts.fraud)}`} hint={`${fmt.int(counts.missed)} missed`} />
        <Kpi label="Wrongful blocks" value={fmt.int(counts.wrongful_blocks)} hint="legitimate transactions blocked" />
      </div>

      {error && <div className="mb-3"><Note tone="warning">{error}</Note></div>}

      <Card>
        <div className="flex items-center justify-between border-b px-4 py-2 text-xs text-secondary">
          <span className="inline-flex items-center gap-2">
            <span className={cn('h-2 w-2 rounded-full', running ? 'animate-pulse bg-allow' : 'bg-muted')} />
            {running ? 'Replaying' : position >= state.n_rows ? 'Replay finished' : position ? 'Paused' : 'Stopped'}
          </span>
          <span>Newest first · showing the last {MAX_ROWS} · click a row to open its case</span>
        </div>
        {rows.length === 0 ? (
          <EmptyState title="Nothing replayed yet" description="Press Start. Transactions sent to review join the review queue as they are scored." />
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <thead>
                <tr><Th>#</Th><Th>Decision</Th><Th className="text-right">Probability</Th><Th>Product</Th>
                  <Th className="text-right">Amount</Th><Th>Card</Th><Th className="text-right">Day</Th><Th>Truth</Th></tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.position} onClick={() => navigate(`/ieee-cis/cases/${row.transaction_id}`)} className="cursor-pointer hover:bg-surface-2">
                    <Td className="tabular text-muted">{fmt.int(row.position + 1)}</Td>
                    <Td><IeeeTierBadge tier={row.tier} /></Td>
                    <Td className="tabular text-right">{fmt.probability(row.fraud_probability)}</Td>
                    <Td className="text-secondary">{row.product}</Td>
                    <Td className="tabular text-right">{fmt.money(row.amount)}</Td>
                    <Td className="font-mono text-xs text-secondary">{row.card}</Td>
                    <Td className="tabular text-right text-secondary">{row.day}</Td>
                    <Td><TruthCell fraud={row.actual_fraud} /></Td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
        )}
      </Card>
    </>
  )
}

function Loaded() {
  const state = useQuery({ queryKey: ['ieee-replay'], queryFn: api.ieeeReplay, staleTime: 0, gcTime: 0 })
  return (
    <Async query={state} rows={6} loading={LOADING_NOTE}>
      {(s) => <Feed state={s} />}
    </Async>
  )
}

export default function IeeeLiveFeed() {
  return (
    <LocalOnly title="Live feed">
      <Loaded />
    </LocalOnly>
  )
}
