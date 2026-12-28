import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Copy, KeyRound } from 'lucide-react'
import { useState } from 'react'
import { Async, Note, PageHeader } from '@/components/common'
import { Button, Card, CardBody, CardHeader, Input, Label, Table, Td, Th } from '@/components/ui'
import { api, type ApiClient } from '@/lib/api'
import { useToast } from '@/lib/toast'
import { fmt } from '@/lib/utils'

// Client applications (a checkout, a wallet app) that call POST /v1/decisions.
// A key is shown once, when it is created or rotated; only its hash is stored.
export default function ApiKeys() {
  const toast = useToast()
  const queryClient = useQueryClient()
  const clients = useQuery({ queryKey: ['clients'], queryFn: api.clients })
  // The public demo refuses key changes, so the buttons are off there.
  const demo = useQuery({ queryKey: ['status'], queryFn: api.status }).data?.demo_mode ?? false
  const [name, setName] = useState('')
  const [limit, setLimit] = useState('')
  const [shown, setShown] = useState<{ name: string; key: string } | null>(null)

  const done = (client: ApiClient & { api_key?: string }, message: string) => {
    if (client.api_key) setShown({ name: client.name, key: client.api_key })
    toast(message)
    queryClient.invalidateQueries({ queryKey: ['clients'] })
  }
  const fail = (e: unknown) => toast(e instanceof Error ? e.message : 'Could not save', 'error')
  const create = useMutation({ mutationFn: () => api.createClient(name, limit ? Number(limit) : undefined),
    onSuccess: (c) => { setName(''); setLimit(''); done(c, `Created ${c.name}`) }, onError: fail })
  const rotate = useMutation({ mutationFn: api.rotateClient, onSuccess: (c) => done(c, `New key for ${c.name}; the old one no longer works`), onError: fail })
  const revoke = useMutation({ mutationFn: api.revokeClient, onSuccess: (c) => done(c, `Revoked ${c.name}`), onError: fail })

  return (
    <>
      <PageHeader title="API keys"
        description="The applications allowed to ask for payment decisions. Each has its own key and rate limit; a key is shown once and only its hash is stored." />
      <div className="space-y-4">
        {shown && (
          <Card className="border-accent/50">
            <CardBody className="space-y-2">
              <div className="text-sm font-medium">Key for {shown.name}: copy it now, it will not be shown again</div>
              <div className="flex flex-wrap items-center gap-2">
                <code className="rounded bg-surface-2 px-2 py-1 font-mono text-[12px] break-all">{shown.key}</code>
                <Button size="sm" onClick={() => navigator.clipboard?.writeText(shown.key).then(() => toast('Copied'))}><Copy className="h-3.5 w-3.5" />Copy</Button>
                <Button size="sm" variant="ghost" onClick={() => setShown(null)}>Done</Button>
              </div>
            </CardBody>
          </Card>
        )}
        <Card>
          <CardHeader title="Clients" />
          <Async query={clients} rows={3}>
            {({ clients: rows }) => (
              <div className="overflow-x-auto">
                <Table>
                  <thead><tr><Th>Name</Th><Th>Key starts</Th><Th className="text-right">Requests per minute</Th><Th>Status</Th><Th>Last used</Th><Th>Created</Th><Th /></tr></thead>
                  <tbody>
                    {rows.map((c) => (
                      <tr key={c.id}>
                        <Td className="font-medium">{c.name}</Td>
                        <Td><code className="text-[12px]">{c.key_prefix}…</code></Td>
                        <Td className="tabular text-right">{fmt.int(c.rate_limit_per_minute)}</Td>
                        <Td>{c.is_active ? 'active' : <span className="text-block-ink">revoked {c.revoked_at && fmt.time(c.revoked_at)}</span>}</Td>
                        <Td className="whitespace-nowrap">{c.last_used_at ? fmt.time(c.last_used_at) : 'never'}</Td>
                        <Td className="whitespace-nowrap">{fmt.time(c.created_at)}<div className="text-[11px] text-muted">by {c.created_by}</div></Td>
                        <Td className="whitespace-nowrap">
                          {c.is_active && <>
                            <Button size="sm" variant="ghost" disabled={demo || rotate.isPending} onClick={() => rotate.mutate(c.id)}>Rotate</Button>
                            <Button size="sm" variant="ghost" disabled={demo || revoke.isPending} onClick={() => revoke.mutate(c.id)}>Revoke</Button>
                          </>}
                        </Td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              </div>
            )}
          </Async>
        </Card>
        <Card>
          <CardHeader title="Add a client" />
          <CardBody className="flex flex-wrap items-end gap-3 pt-0">
            <div className="space-y-1">
              <Label htmlFor="client-name">Name (lower case, digits and hyphens)</Label>
              <Input id="client-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="checkout-web" className="w-64" />
            </div>
            <div className="space-y-1">
              <Label htmlFor="client-limit">Requests per minute</Label>
              <Input id="client-limit" type="number" min={1} value={limit} onChange={(e) => setLimit(e.target.value)} placeholder="600" className="w-36" />
            </div>
            <Button variant="primary" disabled={demo || name.trim().length < 3 || create.isPending} onClick={() => create.mutate()}>
              <KeyRound className="h-4 w-4" />Create key
            </Button>
          </CardBody>
        </Card>
        {demo && <Note>This is the public demo, so keys cannot be created, rotated or revoked here.</Note>}
        <Note>Send the key in the <code>X-API-Key</code> header and a unique <code>Idempotency-Key</code> per payment to <code>POST /v1/decisions</code>.
          The full request and response are in the API documentation at <code>/docs</code>.</Note>
      </div>
    </>
  )
}
