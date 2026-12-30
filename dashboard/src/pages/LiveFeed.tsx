import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Pause, Play, RotateCcw, Square, TriangleAlert } from 'lucide-react'
import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { EmptyState, Kpi, LoadingState, Note, PageHeader, TierBadge } from '@/components/common'
import { Button, Card, Select, Table, Td, Th } from '@/components/ui'
import { api, type Decision, type Outcome, streamUrl, type StreamedDecision, type StreamEvent, type Tier } from '@/lib/api'
import { cn, fmt, sentence } from '@/lib/utils'

type Status = 'idle' | 'connecting' | 'live' | 'paused' | 'ended' | 'error'
const MAX_ROWS = 250
const ACTIVE_HINT = '30 s'   // the API counts traffic as live for this long after the newest decision
const SPEEDS = [1, 5, 20, 60]

type Mode = 'company' | 'replay'
const POLL_MS = 1000

export default function LiveFeed() {
  const summary = useQuery({ queryKey: ['stream-summary'], queryFn: () => api.streamSummary(), refetchInterval: 2000, retry: false })
  const [chosen, setChosen] = useState<Mode | null>(null)
  // Company traffic when the streaming workers have stored anything; otherwise the replay (free hosting runs no broker).
  const mode: Mode | null = chosen ?? (summary.isError ? 'replay' : summary.data ? (summary.data.total > 0 ? 'company' : 'replay') : null)
  if (mode === null) return <><PageHeader title="Live feed" /><LoadingState /></>

  const modeSwitch = (
    <div role="group" aria-label="Feed" className="inline-flex rounded-md border p-0.5">
      {(['company', 'replay'] as const).map((m) => (
        <button key={m} type="button" onClick={() => setChosen(m)} aria-pressed={mode === m}
          className={cn('rounded px-2.5 py-1 text-xs font-medium', mode === m ? 'bg-surface-2 text-primary' : 'text-secondary hover:text-primary')}>
          {m === 'company' ? 'Company traffic' : 'Demo replay'}
        </button>
      ))}
    </div>
  )
  return mode === 'company' ? <CompanyTraffic modeSwitch={modeSwitch} /> : <ReplayFeed modeSwitch={modeSwitch} />
}

const DECISION_TONE: Record<Decision, string> = {
  APPROVE: 'bg-allow-soft text-allow-ink border-allow/30',
  STEP_UP: 'bg-review-soft text-review-ink border-review/40',
  BLOCK: 'bg-block-soft text-block-ink border-block/30',
}
const OUTCOME_LABEL: Record<Outcome, string> = {
  approved: 'Approved', blocked: 'Blocked', verified: 'Customer verified', held: 'Held, case opened',
}

const DecisionBadge = ({ decision }: { decision: Decision }) => (
  <span className={cn('inline-flex rounded-md border px-1.5 py-0.5 text-xs font-semibold tracking-wide', DECISION_TONE[decision])}>
    {decision === 'STEP_UP' ? 'STEP-UP' : decision}
  </span>
)

const ms = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v)} ms`)

// Decisions the streaming workers stored in the database: the whole company's traffic, not this browser's.
function CompanyTraffic({ modeSwitch }: { modeSwitch: ReactNode }) {
  const summary = useQuery({ queryKey: ['stream-summary'], queryFn: () => api.streamSummary(), refetchInterval: 2000, retry: false })
  const [rows, setRows] = useState<StreamedDecision[]>([])
  const [paused, setPaused] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const lastId = useRef<number | undefined>(undefined)
  const navigate = useNavigate()

  useEffect(() => {
    if (paused) return
    let cancelled = false
    const poll = async () => {
      try {
        const page = await api.streamedDecisions(lastId.current, 200)
        if (cancelled) return
        setError(null)
        if (page.decisions.length) {
          lastId.current = page.last_id ?? lastId.current
          setRows((current) => [...page.decisions, ...current].slice(0, MAX_ROWS))
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : 'Could not read the streamed decisions.')
      }
    }
    poll()
    const timer = setInterval(poll, POLL_MS)
    return () => { cancelled = true; clearInterval(timer) }
  }, [paused])

  const s = summary.data
  const w = s?.window
  const count = (d: Decision) => w?.by_decision[d] ?? 0
  const share = (n: number) => (w?.decisions ? fmt.pct(n / w.decisions, 1) : undefined)
  const live = s?.active && !paused
  return (
    <>
      <PageHeader title="Live feed"
        description="Every decision the streaming pipeline made, read from the database: traffic generator → transactions topic → scoring worker (same rules, model and thresholds as POST /v1/decisions) → decisions topic → sink worker."
        actions={<>
          {modeSwitch}
          <Button onClick={() => setPaused((p) => !p)}>
            {paused ? <><Play className="h-4 w-4" />Resume</> : <><Pause className="h-4 w-4" />Pause</>}</Button>
        </>} />

      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-6">
        <Kpi label="Per second" value={w ? w.per_second.toFixed(1) : '–'} hint={`last ${s?.window_seconds ?? 60} s`} />
        <Kpi label="Approved" value={fmt.int(count('APPROVE'))} hint={share(count('APPROVE'))} />
        <Kpi label="Stepped up" value={fmt.int(count('STEP_UP'))}
          hint={w ? `${fmt.int(w.by_outcome.held ?? 0)} held for review` : undefined} />
        <Kpi label="Blocked" value={fmt.int(count('BLOCK'))} hint={share(count('BLOCK'))} />
        <Kpi label="Send to stored" value={ms(w?.send_to_stored_ms.p50)} hint={`p95 ${ms(w?.send_to_stored_ms.p95)}`} />
        <Kpi label="Real fraud flagged" value={w ? `${w.fraud_seen ? w.fraud_flagged : 0} of ${w.fraud_seen}` : '–'}
          hint="replayed data: fraud is oversampled to about 1.2%" />
      </div>

      {(error || summary.isError) && <div className="mb-3"><Note tone="warning">{error ?? 'The stream summary is unavailable.'}</Note></div>}

      <Card>
        <div className="flex items-center justify-between border-b px-4 py-2 text-xs text-secondary">
          <span className="inline-flex items-center gap-2">
            <span className={cn('h-2 w-2 rounded-full', live ? 'animate-pulse bg-allow' : paused ? 'bg-review' : 'bg-muted')} />
            {paused ? 'Paused' : s?.active ? 'Live' : s?.last_stored_at ? `No traffic for ${ACTIVE_HINT}; last decision ${fmt.time(s.last_stored_at)}` : 'No traffic yet'}
            {s && <span className="text-muted">· {fmt.int(s.total)} stored in all</span>}
          </span>
          <span>Newest first · showing the last {MAX_ROWS} · click a held row to open its case</span>
        </div>
        {rows.length === 0 ? (
          <EmptyState title="No streamed decisions yet"
            description="docker compose up starts Redpanda, the traffic generator and both workers; decisions appear here within a second." />
        ) : (
          <Table>
            <thead>
              <tr><Th>Decision</Th><Th>Outcome</Th><Th className="text-right">Probability</Th><Th>Type</Th><Th className="text-right">Amount</Th>
                <Th>Recipient</Th><Th>When (data time)</Th><Th>Truth</Th><Th>Rules</Th><Th className="text-right">Send to stored</Th></tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id} onClick={() => row.case_id && navigate(`/cases/${row.case_id}`)}
                  className={cn(row.case_id && 'cursor-pointer hover:bg-surface-2')} title={row.summary}>
                  <Td><DecisionBadge decision={row.decision} /></Td>
                  <Td className="text-secondary">{OUTCOME_LABEL[row.outcome]}</Td>
                  <Td className="tabular text-right">{fmt.probability(row.fraud_probability)}</Td>
                  <Td className="text-secondary">{row.type}</Td>
                  <Td className="tabular text-right">{fmt.money(row.amount)}</Td>
                  <Td className="font-mono text-xs text-secondary">{row.name_dest}</Td>
                  <Td className="tabular whitespace-nowrap text-secondary">{fmt.step(row.step)}</Td>
                  <Td>{row.actual_fraud == null ? <span className="text-muted">–</span>
                    : row.actual_fraud ? <span className="font-medium text-block-ink">Fraud</span> : <span className="text-muted">Legitimate</span>}</Td>
                  <Td className="max-w-[14rem] truncate font-mono text-xs text-secondary">{row.rule_hits.join(', ')}</Td>
                  <Td className="tabular text-right text-secondary">{ms(row.send_to_stored_ms)}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </>
  )
}


// Held-out transactions replayed through the scoring path over a WebSocket: the feed where no broker runs.
function ReplayFeed({ modeSwitch }: { modeSwitch: ReactNode }) {
  const [status, setStatus] = useState<Status>('idle')
  const [rows, setRows] = useState<StreamEvent[]>([])
  const [counts, setCounts] = useState<Record<Tier, number>>({ ALLOW: 0, REVIEW: 0, BLOCK: 0 })
  const [fraud, setFraud] = useState({ seen: 0, flagged: 0 })
  const [progress, setProgress] = useState({ position: 0, total: 0 })
  const [speed, setSpeed] = useState(5)
  // The public demo replays more slowly than asked; the server says how fast.
  const [servedSpeed, setServedSpeed] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const socket = useRef<WebSocket | null>(null)
  const paused = useRef(false)
  const buffer = useRef<StreamEvent[]>([])
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  const take = useCallback((event: StreamEvent) => {
    setRows((current) => [event, ...current].slice(0, MAX_ROWS))
    setCounts((c) => ({ ...c, [event.tier]: c[event.tier] + 1 }))
    if (event.actual_fraud) setFraud((f) => ({ seen: f.seen + 1, flagged: f.flagged + (event.tier === 'ALLOW' ? 0 : 1) }))
    setProgress((p) => ({ ...p, position: event.position }))
  }, [])

  const stop = useCallback(() => {
    socket.current?.close()
    socket.current = null
  }, [])

  const start = useCallback((restart: boolean) => {
    stop()
    setError(null)
    setStatus('connecting')
    paused.current = false
    buffer.current = []
    if (restart) {
      setRows([])
      setCounts({ ALLOW: 0, REVIEW: 0, BLOCK: 0 })
      setFraud({ seen: 0, flagged: 0 })
    }
    const ws = new WebSocket(streamUrl(speed, restart))
    socket.current = ws
    ws.onmessage = (message) => {
      const event = JSON.parse(message.data)
      if (event.event === 'start') {
        setStatus('live')
        setProgress({ position: event.offset, total: event.total })
        setServedSpeed(event.speed < speed ? event.speed : null)
      } else if (event.event === 'transaction') {
        // While paused the server keeps scoring; rows wait here until resumed.
        if (paused.current) buffer.current.push(event)
        else take(event)
      } else if (event.event === 'end') {
        setStatus('ended')
      } else if (event.event === 'error') {
        setError(event.detail)
        setStatus('error')
      }
    }
    ws.onerror = () => { setError('The live feed connection failed. Is the API running?'); setStatus('error') }
    ws.onclose = (close) => {
      if (close.code === 4401) { setError('Your session has expired. Sign in again.'); setStatus('error') }
      setStatus((s) => (s === 'live' || s === 'paused' || s === 'connecting' ? 'idle' : s))
      queryClient.invalidateQueries({ queryKey: ['overview'] })
      queryClient.invalidateQueries({ queryKey: ['cases'] })
    }
  }, [speed, stop, take, queryClient])

  useEffect(() => stop, [stop])

  const togglePause = () => {
    if (status === 'live') { paused.current = true; setStatus('paused') }
    else if (status === 'paused') {
      paused.current = false
      buffer.current.forEach(take)
      buffer.current = []
      setStatus('live')
    }
  }

  // Clicking a REVIEW row opens its case.
  async function open(event: StreamEvent) {
    if (event.tier !== 'REVIEW') return
    const list = await api.cases({ status: 'all', q: event.assessment_id, limit: 1 })
    if (list.cases[0]) navigate(`/cases/${list.cases[0].id}`)
  }

  const running = status === 'live' || status === 'paused' || status === 'connecting'
  const total = counts.ALLOW + counts.REVIEW + counts.BLOCK

  // Model v3 has no anomaly detector in the scoring path (the autoencoder only feeds monitoring),
  // so the column is shown only when the serving model sends a score.
  const showAnomaly = rows.some((row) => row.anomaly_score != null)
  return (
    <>
      <PageHeader title="Live feed"
        description="Held-out transactions (days 14 to 16) replayed in time order. Each one goes through the real scoring path: feature store lookup, model, calibration, tier."
        actions={<>
          {modeSwitch}
          <Select aria-label="Replay speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} disabled={running} className="w-36">
            {SPEEDS.map((s) => <option key={s} value={s}>{s} per second</option>)}
          </Select>
          {!running && <Button variant="primary" onClick={() => start(false)}><Play className="h-4 w-4" />{progress.position ? 'Continue' : 'Start'}</Button>}
          {running && <Button onClick={togglePause} disabled={status === 'connecting'}>
            {status === 'paused' ? <><Play className="h-4 w-4" />Resume</> : <><Pause className="h-4 w-4" />Pause</>}</Button>}
          {running && <Button onClick={stop}><Square className="h-4 w-4" />Stop</Button>}
          <Button onClick={() => start(true)} disabled={status === 'connecting'}><RotateCcw className="h-4 w-4" />Restart</Button>
        </>} />

      <div role="note" className="mb-4 flex items-start gap-2.5 rounded-md border border-review/40 bg-review-soft px-3 py-2.5 text-review-ink">
        <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        <div className="text-[13px]">
          <div className="font-semibold">Demo replay: fraud oversampled; rates are not real-world.</div>
          <div>About 1.2% of replayed rows are fraud, against 0.07% on the real held-out days, so a short demo contains some fraud. The review, block and catch rates below describe this replay, not live traffic.</div>
        </div>
      </div>

      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Kpi label="Scored in this session" value={fmt.int(total)}
          hint={progress.total ? `position ${fmt.int(progress.position)} of ${fmt.int(progress.total)}` : 'not started'} />
        <Kpi label="Allowed" value={fmt.int(counts.ALLOW)} hint={total ? fmt.pct(counts.ALLOW / total, 1) : undefined} />
        <Kpi label="Sent to review" value={fmt.int(counts.REVIEW)} hint={total ? fmt.pct(counts.REVIEW / total, 1) : undefined} />
        <Kpi label="Blocked" value={fmt.int(counts.BLOCK)} hint={total ? fmt.pct(counts.BLOCK / total, 1) : undefined} />
        <Kpi label="Real fraud caught" value={`${fraud.flagged} of ${fraud.seen}`} hint="known only because this is a replay" />
      </div>

      {error && <div className="mb-3"><Note tone="warning">{error}</Note></div>}
      {servedSpeed !== null && <div className="mb-3"><Note>The public demo replays at most {servedSpeed} per second.</Note></div>}

      <Card>
        <div className="flex items-center justify-between border-b px-4 py-2 text-xs text-secondary">
          <span className="inline-flex items-center gap-2">
            <span className={cn('h-2 w-2 rounded-full', status === 'live' ? 'animate-pulse bg-allow' : status === 'paused' ? 'bg-review' : 'bg-muted')} />
            {{ idle: 'Stopped', connecting: 'Connecting…', live: 'Live', paused: `Paused, ${buffer.current.length} waiting`, ended: 'Replay finished', error: 'Error' }[status]}
          </span>
          <span>Newest first · showing the last {MAX_ROWS} · click a review row to open its case</span>
        </div>
        {rows.length === 0 ? (
          <EmptyState title="No transactions yet" description="Press Start to begin the replay. Transactions sent to review appear in the review queue as they arrive." />
        ) : (
          <Table>
            <thead>
              <tr><Th>#</Th><Th>Decision</Th><Th className="text-right">Probability</Th>{showAnomaly && <Th className="text-right">Anomaly</Th>}<Th>Type</Th>
                <Th className="text-right">Amount</Th><Th>Recipient</Th><Th>When (data time)</Th><Th>Truth</Th><Th>Main reason</Th></tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.assessment_id} onClick={() => open(row)}
                  className={cn(row.tier === 'REVIEW' && 'cursor-pointer hover:bg-surface-2')}>
                  <Td className="tabular text-muted">{row.position}</Td>
                  <Td><TierBadge tier={row.tier} /></Td>
                  <Td className="tabular text-right">{fmt.probability(row.fraud_probability)}</Td>
                  {showAnomaly && <Td className="tabular text-right text-secondary">{row.anomaly_score == null ? '–' : row.anomaly_score.toFixed(3)}</Td>}
                  <Td className="text-secondary">{row.type}</Td>
                  <Td className="tabular text-right">{fmt.money(row.amount)}</Td>
                  <Td className="font-mono text-xs text-secondary">{row.name_dest}</Td>
                  <Td className="tabular whitespace-nowrap text-secondary">{fmt.step(row.step)}</Td>
                  <Td>{row.actual_fraud ? <span className="font-medium text-block-ink">Fraud</span> : <span className="text-muted">Legitimate</span>}</Td>
                  <Td className="max-w-xs truncate text-secondary">{row.reasons[0] ? sentence(row.reasons[0]) : ''}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </>
  )
}
