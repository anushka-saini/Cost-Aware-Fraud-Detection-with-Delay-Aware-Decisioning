import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { Table, Td, Th } from '@/components/ui'

// Renders the Markdown the analysis pipeline writes (reports/<dataset>/*.md):
// headings, paragraphs, lists, tables, quotes, code blocks, images and links,
// with bold, italic and inline code. It builds React elements, never raw
// HTML, so nothing in a report can run as script.

type Resolve = (src: string) => string
// Where a relative link (another report) should go inside the dashboard, or null.
type LinkTo = (href: string) => string | null
interface Context { resolve: Resolve; linkTo: LinkTo }

const INLINE = /(!\[[^\]]*\]\([^)]+\)|\[[^\]]+\]\([^)]+\)|`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|_[^_\s][^_]*_)/g

function inline(text: string, ctx: Context, keyPrefix = ''): ReactNode[] {
  const parts: ReactNode[] = []
  let last = 0
  let i = 0
  for (const match of text.matchAll(INLINE)) {
    const token = match[0]
    const start = match.index ?? 0
    if (start > last) parts.push(text.slice(last, start))
    const key = `${keyPrefix}${i++}`
    if (token.startsWith('![')) {
      const [, alt, src] = /!\[([^\]]*)\]\(([^)]+)\)/.exec(token)!
      parts.push(<img key={key} src={ctx.resolve(src)} alt={alt} loading="lazy" className="my-2 max-h-96 rounded-md border bg-white" />)
    } else if (token.startsWith('[')) {
      const [, label, href] = /\[([^\]]+)\]\(([^)]+)\)/.exec(token)!
      const internal = /^https?:\/\//.test(href) ? null : ctx.linkTo(href)
      parts.push(/^https?:\/\//.test(href)
        ? <a key={key} href={href} target="_blank" rel="noreferrer" className="text-accent hover:underline">{label}</a>
        : internal ? <Link key={key} to={internal} className="text-accent hover:underline">{label}</Link>
          : <span key={key} className="text-accent">{label}</span>)
    } else if (token.startsWith('`')) {
      parts.push(<code key={key} className="rounded bg-surface-2 px-1 py-0.5 font-mono text-[12px]">{token.slice(1, -1)}</code>)
    } else if (token.startsWith('**')) {
      parts.push(<strong key={key}>{inline(token.slice(2, -2), ctx, `${key}-`)}</strong>)
    } else {
      parts.push(<em key={key}>{inline(token.slice(1, -1), ctx, `${key}-`)}</em>)
    }
    last = start + token.length
  }
  if (last < text.length) parts.push(text.slice(last))
  return parts
}

const cells = (row: string) => row.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim())
const isTableSeparator = (line: string) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line)

export default function Markdown({ text, resolve = (s) => s, linkTo = () => null }: { text: string; resolve?: Resolve; linkTo?: LinkTo }) {
  const ctx: Context = { resolve, linkTo }
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const blocks: ReactNode[] = []
  let i = 0
  const key = () => `b${blocks.length}`

  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) { i++; continue }

    if (line.startsWith('```')) {
      const body: string[] = []
      i++
      while (i < lines.length && !lines[i].startsWith('```')) body.push(lines[i++])
      i++
      blocks.push(<pre key={key()} className="my-3 overflow-x-auto rounded-md bg-surface-2 p-3 font-mono text-[12px]">{body.join('\n')}</pre>)
      continue
    }
    const heading = /^(#{1,4})\s+(.*)$/.exec(line)
    if (heading) {
      const level = heading[1].length
      const size = ['text-xl', 'text-lg', 'text-base', 'text-sm'][level - 1]
      const Tag = (`h${level + 1}` as 'h2' | 'h3' | 'h4' | 'h5')
      blocks.push(<Tag key={key()} className={`${size} mt-5 mb-2 font-semibold tracking-tight first:mt-0`}>{inline(heading[2], ctx)}</Tag>)
      i++
      continue
    }
    if (/^(-{3,}|\*{3,})\s*$/.test(line)) { blocks.push(<hr key={key()} className="my-4" />); i++; continue }

    if (line.trim().startsWith('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const header = cells(line)
      const rows: string[][] = []
      i += 2
      while (i < lines.length && lines[i].trim().startsWith('|')) rows.push(cells(lines[i++]))
      blocks.push(
        <div key={key()} className="my-3 overflow-x-auto rounded-md border">
          <Table>
            <thead><tr>{header.map((h, c) => <Th key={c}>{inline(h, ctx)}</Th>)}</tr></thead>
            <tbody>{rows.map((r, n) => <tr key={n}>{r.map((v, c) => <Td key={c} className="tabular">{inline(v, ctx)}</Td>)}</tr>)}</tbody>
          </Table>
        </div>)
      continue
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line)
      const items: string[] = []
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        let item = lines[i++].replace(/^\s*([-*]|\d+\.)\s+/, '')
        while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*([-*]|\d+\.)\s+/.test(lines[i])) item += ` ${lines[i++].trim()}`
        items.push(item)
      }
      const List = ordered ? 'ol' : 'ul'
      blocks.push(<List key={key()} className={`my-2 space-y-1 pl-5 ${ordered ? 'list-decimal' : 'list-disc'}`}>
        {items.map((item, n) => <li key={n}>{inline(item, ctx)}</li>)}</List>)
      continue
    }
    if (line.startsWith('>')) {
      const quote: string[] = []
      while (i < lines.length && lines[i].startsWith('>')) quote.push(lines[i++].replace(/^>\s?/, ''))
      blocks.push(<blockquote key={key()} className="my-3 border-l-2 border-accent/50 pl-3 text-secondary">{inline(quote.join(' '), ctx)}</blockquote>)
      continue
    }
    const paragraph: string[] = []
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|>|\s*([-*]|\d+\.)\s+|\s*\|)/.test(lines[i])) paragraph.push(lines[i++].trim())
    if (!paragraph.length) paragraph.push(lines[i++].trim())
    blocks.push(<p key={key()} className="my-2 leading-relaxed">{inline(paragraph.join(' '), ctx)}</p>)
  }
  return <div className="text-[13px]">{blocks}</div>
}
