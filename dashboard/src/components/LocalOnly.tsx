import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import type { ReactNode } from 'react'
import { api } from '@/lib/api'
import { Async, EmptyState, PageHeader } from './common'
import { Card } from './ui'

// IEEE-CIS pages that work on rows. They run only where the data is, never in the public demo.
export function LocalOnly({ title, children }: { title: string; children: ReactNode }) {
  const status = useQuery({ queryKey: ['ieee-local-status'], queryFn: api.ieeeLocalStatus, staleTime: 60_000 })
  return (
    <Async query={status} rows={3} loading="Checking whether IEEE-CIS's data is on this computer">
      {(s) => s.available ? <>{children}</> : (
        <>
          <PageHeader title={title} />
          <Card>
            <EmptyState title="Not available here" description={s.reason}
              action={<Link to="/results" className="text-[13px] text-accent hover:underline">See IEEE-CIS's results</Link>} />
          </Card>
        </>
      )}
    </Async>
  )
}

export const LOADING_NOTE = 'Loading IEEE-CIS model v2 and days 152–182. The first time takes about ten seconds.'
