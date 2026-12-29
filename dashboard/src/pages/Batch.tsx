import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import { Async, EmptyState, Kpi, PageHeader } from '@/components/common'
import { Button, Card, CardBody, CardHeader, Table, Td, Th } from '@/components/ui'
import { api, type BatchJob } from '@/lib/api'
import { useToast } from '@/lib/toast'
import { fmt } from '@/lib/utils'

const COLUMNS = 'step, type, amount, nameOrig, nameDest, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest'
const MAX_BYTES = 5_000_000

function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = Object.assign(document.createElement('a'), { href: url, download: filename })
  a.click()
  URL.revokeObjectURL(url)
}

function Summary({ job }: { job: BatchJob }) {
  const toast = useToast()
  const download = useMutation({ mutationFn: () => api.batchCsv(job), onSuccess: (b) => saveBlob(b, `${job.batch_id}.csv`),
    onError: () => toast('Could not download the results', 'error') })
  const { decisions, with_labels: labelled } = job.summary
  return (
    <Card>
      <CardHeader title={`${job.filename}: ${fmt.int(job.rows)} rows`}
        description={`Scored ${fmt.time(job.created_at)} by ${job.submitted_by}, model ${job.model_version}, policy version ${job.policy_version}.`}
        action={<Button onClick={() => download.mutate()}><Download className="h-4 w-4" />Results CSV</Button>} />
      <CardBody className="space-y-4 pt-0">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <Kpi label="Approve" value={fmt.int(decisions.APPROVE.count)} hint={`amount ${fmt.money(decisions.APPROVE.amount)}`} />
          <Kpi label="Step-up" value={fmt.int(decisions.STEP_UP.count)} hint={`amount ${fmt.money(decisions.STEP_UP.amount)}`} />
          <Kpi label="Block" value={fmt.int(decisions.BLOCK.count)} hint={`amount ${fmt.money(decisions.BLOCK.amount)}`} />
        </div>
        {labelled && (
          <Table>
            <thead><tr><Th>Against the file's {job.summary.label_column} column</Th><Th className="text-right">Count</Th></tr></thead>
            <tbody>
              <tr><Td>Fraud in the file</Td><Td className="tabular text-right">{fmt.int(labelled.fraud)}</Td></tr>
              <tr><Td>Fraud blocked</Td><Td className="tabular text-right">{fmt.int(labelled.fraud_blocked)}</Td></tr>
              <tr><Td>Fraud stepped up</Td><Td className="tabular text-right">{fmt.int(labelled.fraud_stepped_up)}</Td></tr>
              <tr><Td>Fraud approved (amount {fmt.money(labelled.fraud_amount_approved)})</Td><Td className="tabular text-right">{fmt.int(labelled.fraud_approved)}</Td></tr>
              <tr><Td>Legitimate payments blocked</Td><Td className="tabular text-right">{fmt.int(labelled.legitimate_blocked)}</Td></tr>
              <tr><Td>Legitimate payments stepped up</Td><Td className="tabular text-right">{fmt.int(labelled.legitimate_stepped_up)}</Td></tr>
              <tr><Td>Cost under the policy's assumptions</Td><Td className="tabular text-right">{fmt.money(labelled.cost)}</Td></tr>
            </tbody>
          </Table>
        )}
        {Object.keys(job.summary.rule_matches).length > 0 && (
          <div className="text-[13px] text-secondary">Rules matched: {Object.entries(job.summary.rule_matches).map(([r, n]) => `${r} (${n})`).join(', ')}</div>
        )}
      </CardBody>
    </Card>
  )
}

export default function Batch() {
  const toast = useToast()
  const queryClient = useQueryClient()
  const input = useRef<HTMLInputElement>(null)
  const [latest, setLatest] = useState<BatchJob | null>(null)
  const history = useQuery({ queryKey: ['batches'], queryFn: api.batches })
  const submit = useMutation({
    mutationFn: async (file: File) => {
      if (file.size > MAX_BYTES) throw new Error('The file is larger than 5 MB')
      return api.submitBatch(await file.text(), file.name)
    },
    onSuccess: (job) => { setLatest(job); queryClient.invalidateQueries({ queryKey: ['batches'] }) },
    onError: (e) => toast(e instanceof Error ? e.message : 'Could not score the file', 'error'),
  })

  return (
    <>
      <PageHeader title="Batch scoring"
        description="Upload a CSV of transactions and get a decision and the reasons for every row, using the policy and model in force. Nothing in the file is stored as history and no cases are opened."
        actions={<>
          <input ref={input} type="file" accept=".csv,text/csv" className="hidden" aria-label="CSV file"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) submit.mutate(f); e.target.value = '' }} />
          <Button variant="primary" disabled={submit.isPending} onClick={() => input.current?.click()}>
            <Upload className="h-4 w-4" />{submit.isPending ? 'Scoring…' : 'Upload CSV'}
          </Button>
        </>} />
      <div className="space-y-4">
        <Card>
          <CardBody className="text-[13px] text-secondary">
            Columns: <code className="text-[12px]">{COLUMNS}</code> (nameOrig optional). Add an <code>isFraud</code> or <code>actual_fraud</code> column
            (0 or 1) to see how many frauds the decisions would have stopped. Up to 10,000 rows. Client applications can send the same file to{' '}
            <code>POST /ops/batch</code> with their API key.
          </CardBody>
        </Card>
        {latest && <Summary job={latest} />}
        <Card>
          <CardHeader title="Earlier batches" />
          <Async query={history} rows={3}>
            {({ batches }) => batches.length === 0 ? <EmptyState title="No batches yet" description="Upload a CSV to score it." /> : (
              <div className="overflow-x-auto">
                <Table>
                  <thead><tr><Th>File</Th><Th className="text-right">Rows</Th><Th className="text-right">Approve</Th><Th className="text-right">Step-up</Th><Th className="text-right">Block</Th><Th>By</Th><Th>When</Th><Th /></tr></thead>
                  <tbody>
                    {batches.map((b) => (
                      <tr key={b.batch_id}>
                        <Td>{b.filename}</Td>
                        <Td className="tabular text-right">{fmt.int(b.rows)}</Td>
                        <Td className="tabular text-right">{fmt.int(b.summary.decisions.APPROVE.count)}</Td>
                        <Td className="tabular text-right">{fmt.int(b.summary.decisions.STEP_UP.count)}</Td>
                        <Td className="tabular text-right">{fmt.int(b.summary.decisions.BLOCK.count)}</Td>
                        <Td>{b.submitted_by}</Td>
                        <Td className="whitespace-nowrap">{fmt.time(b.created_at)}</Td>
                        <Td><Button size="sm" variant="ghost" onClick={() => setLatest(b)}>Open</Button></Td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              </div>
            )}
          </Async>
        </Card>
      </div>
    </>
  )
}
