import { LoaderCircle, ShieldCheck } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { Button, Card } from '@/components/ui'
import { serverAnswers } from '@/lib/api'

// A waking API on a free plan may hold a request until it is up. One health
// check waits this long, then the next one starts.
const CHECK_WAIT_MS = 30_000
const SHOW_MESSAGE_AFTER_MS = 1_500
const RETRY_EVERY_MS = 3_000
const GIVE_UP_AFTER_MS = 300_000

type State = 'checking' | 'starting' | 'ready' | 'unreachable'

// Holds the app back until the API answers, so a sleeping server shows a
// short message instead of a page full of errors.
export default function ServerGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>('checking')
  const [round, setRound] = useState(0)

  useEffect(() => {
    let cancelled = false
    const startedAt = Date.now()
    const slow = setTimeout(() => setState((s) => (s === 'checking' ? 'starting' : s)), SHOW_MESSAGE_AFTER_MS)

    async function waitForServer() {
      while (!cancelled) {
        if (await serverAnswers(CHECK_WAIT_MS)) {
          if (!cancelled) setState('ready')
          return
        }
        if (cancelled) return
        if (Date.now() - startedAt > GIVE_UP_AFTER_MS) {
          setState('unreachable')
          return
        }
        setState('starting')
        await new Promise((resolve) => setTimeout(resolve, RETRY_EVERY_MS))
      }
    }

    waitForServer()
    return () => {
      cancelled = true
      clearTimeout(slow)
    }
  }, [round])

  if (state === 'ready') return <>{children}</>
  if (state === 'checking') return null

  const retry = () => {
    setState('checking')
    setRound((r) => r + 1)
  }
  return (
    <div className="flex min-h-screen items-center justify-center p-6">
      <Card className="w-full max-w-sm p-5" role="status">
        <div className="mb-3 flex items-center gap-2">
          <ShieldCheck className="h-5 w-5 text-accent" aria-hidden="true" />
          <div className="text-sm font-semibold">Fraud Operations</div>
        </div>
        {state === 'starting' ? (
          <div className="flex items-start gap-2 text-[13px] text-secondary">
            <LoaderCircle className="mt-0.5 h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
            <p>Starting the server, this can take up to a minute.</p>
          </div>
        ) : (
          <div className="space-y-3 text-[13px] text-secondary">
            <p>The server did not answer. It may be down for a moment.</p>
            <Button variant="primary" onClick={retry}>Try again</Button>
          </div>
        )}
      </Card>
    </div>
  )
}
