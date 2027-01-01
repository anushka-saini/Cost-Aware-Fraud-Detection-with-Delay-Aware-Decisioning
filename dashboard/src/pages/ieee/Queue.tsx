import { useQuery } from '@tanstack/react-query'
import { Link, useNavigate } from 'react-router-dom'
import { Async, EmptyState, PageHeader } from '@/components/common'
import { LOADING_NOTE, LocalOnly } from '@/components/LocalOnly'
import { Card, Table, Td, Th } from '@/components/ui'
import { api } from '@/lib/api'
import { IeeeTierBadge } from '@/lib/ieeeTier'
import { fmt } from '@/lib/utils'

function Queue() {
  const navigate = useNavigate()
  const query = useQuery({ queryKey: ['ieee-queue'], queryFn: api.ieeeQueue, refetchInterval: 5000 })
  return (
    <Async query={query} rows={6} loading={LOADING_NOTE}>
      {({ cases, replayed }) => (
        <>
          <PageHeader title="Review queue"
            description={`IEEE-CIS transactions the replay sent to review and nobody has approved or declined yet, highest probability first. ${fmt.int(replayed.n)} replayed so far.`} />
          <Card>
            {cases.length === 0 ? (
              <EmptyState title="Nothing waiting for review"
                description={replayed.n ? 'Every transaction sent to review has a decision.' : 'Nothing has been replayed yet.'}
                action={<Link to="/live" className="text-[13px] text-accent hover:underline">Open the live feed</Link>} />
            ) : (
              <div className="overflow-x-auto">
                <Table>
                  <thead>
                    <tr><Th>Transaction</Th><Th>Decision</Th><Th className="text-right">Probability</Th><Th>Product</Th>
                      <Th className="text-right">Amount</Th><Th>Card</Th><Th className="text-right">Day</Th></tr>
                  </thead>
                  <tbody>
                    {cases.map((c) => (
                      <tr key={c.transaction_id} onClick={() => navigate(`/ieee-cis/cases/${c.transaction_id}`)} className="cursor-pointer hover:bg-surface-2">
                        <Td className="tabular">{c.transaction_id}</Td>
                        <Td><IeeeTierBadge tier={c.tier} /></Td>
                        <Td className="tabular text-right">{fmt.probability(c.fraud_probability)}</Td>
                        <Td className="text-secondary">{c.product}</Td>
                        <Td className="tabular text-right">{fmt.money(c.amount)}</Td>
                        <Td className="font-mono text-xs text-secondary">{c.card}</Td>
                        <Td className="tabular text-right text-secondary">{c.day}</Td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              </div>
            )}
          </Card>
        </>
      )}
    </Async>
  )
}

export default function IeeeQueue() {
  return <LocalOnly title="Review queue"><Queue /></LocalOnly>
}
