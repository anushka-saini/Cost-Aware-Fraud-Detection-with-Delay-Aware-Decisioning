import { useSearchParams } from 'react-router-dom'
import { cn } from '@/lib/utils'

export interface TabItem<T extends string> { id: T; label: string }

// Tabs kept in the address (?view=...), so a tab can be linked to and survives a reload.
export function useTab<T extends string>(tabs: TabItem<T>[], param = 'view'): [T, (next: T) => void] {
  const [params, setParams] = useSearchParams()
  const requested = params.get(param)
  const current = tabs.find((t) => t.id === requested)?.id ?? tabs[0].id
  const choose = (next: T) => {
    const updated = new URLSearchParams(params)
    if (next === tabs[0].id) updated.delete(param)
    else updated.set(param, next)
    setParams(updated, { replace: true })
  }
  return [current, choose]
}

export function Tabs<T extends string>({ tabs, current, onChange, label }: {
  tabs: TabItem<T>[]; current: T; onChange: (next: T) => void; label: string
}) {
  return (
    <div className="mb-4 inline-flex flex-wrap rounded-md border bg-surface p-0.5" role="tablist" aria-label={label}>
      {tabs.map((tab) => (
        <button key={tab.id} type="button" role="tab" aria-selected={current === tab.id} onClick={() => onChange(tab.id)}
          className={cn('rounded px-3 py-1 text-[13px]', current === tab.id ? 'bg-surface-2 font-medium' : 'text-secondary hover:text-text')}>
          {tab.label}
        </button>
      ))}
    </div>
  )
}
