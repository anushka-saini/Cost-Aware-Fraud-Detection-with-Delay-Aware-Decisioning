import { useQuery } from '@tanstack/react-query'
import { FileText } from 'lucide-react'
import { useEffect } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import Markdown from '@/components/Markdown'
import { Async, EmptyState, PageHeader } from '@/components/common'
import { Card, CardBody, Select } from '@/components/ui'
import { api, reportFigureUrl } from '@/lib/api'
import { cn } from '@/lib/utils'

// The analysis pipeline's reports (reports/<dataset>/), written by
// `fraud run` / `fraud report`. One page per stage, plus the summary and the
// model card.
export default function Reports() {
  const { dataset, name } = useParams()
  const navigate = useNavigate()
  const list = useQuery({ queryKey: ['reports'], queryFn: api.reports, staleTime: 60_000 })
  const datasets = list.data?.datasets ?? []
  const current = datasets.find((d) => d.dataset === dataset) ?? datasets[0]
  const reportName = name ?? current?.reports[0]?.name

  useEffect(() => {
    if (current && (!dataset || !name)) navigate(`/reports/${current.dataset}/${current.reports[0].name}`, { replace: true })
  }, [current, dataset, name, navigate])

  const report = useQuery({
    queryKey: ['report', current?.dataset, reportName],
    queryFn: () => api.report(current!.dataset, reportName!),
    enabled: Boolean(current && reportName),
  })

  return (
    <>
      <PageHeader title="Reports"
        description="What each stage of the analysis pipeline found, as it wrote it. Every number comes from results/<dataset>/metrics.json."
        actions={datasets.length > 1 && (
          <Select aria-label="Dataset" value={current?.dataset} onChange={(e) => {
            const next = datasets.find((d) => d.dataset === e.target.value)
            if (next) navigate(`/reports/${next.dataset}/${next.reports[0].name}`)
          }}>
            {datasets.map((d) => <option key={d.dataset} value={d.dataset}>{d.dataset}</option>)}
          </Select>
        )} />
      <Async query={list} rows={6}>
        {() => !current ? (
          <Card><EmptyState title="No reports yet" description="Run the pipeline (fraud run --dataset paysim) to write them." /></Card>
        ) : (
          <div className="grid gap-4 lg:grid-cols-[220px_minmax(0,1fr)]">
            <nav aria-label="Reports" className="lg:sticky lg:top-16 lg:self-start">
              <Card className="p-1.5">
                {current.reports.map((r) => (
                  <Link key={r.name} to={`/reports/${current.dataset}/${r.name}`}
                    aria-current={r.name === reportName ? 'page' : undefined}
                    className={cn('flex items-start gap-2 rounded-md px-2 py-1.5 text-[13px]',
                      r.name === reportName ? 'bg-surface-2 font-medium' : 'text-secondary hover:bg-surface-2')}>
                    <FileText className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>{r.title}</span>
                  </Link>
                ))}
              </Card>
            </nav>
            <Card>
              <CardBody className="p-5">
                <Async query={report} rows={10}>
                  {(r) => (
                    <>
                      <Markdown text={r.markdown}
                        resolve={(src) => /^https?:/.test(src) ? src : reportFigureUrl(r.dataset, src)}
                        linkTo={(href) => {
                          const target = /^([A-Za-z0-9_-]+)\.md$/.exec(href)
                          return target && current.reports.some((x) => x.name === target[1]) ? `/reports/${r.dataset}/${target[1]}` : null
                        }} />
                      <div className="mt-6 border-t pt-3 text-[11px] text-muted">
                        reports/{r.dataset}/{r.name}.md, written {new Date(r.updated_at * 1000).toLocaleString()}
                      </div>
                    </>
                  )}
                </Async>
              </CardBody>
            </Card>
          </div>
        )}
      </Async>
    </>
  )
}
