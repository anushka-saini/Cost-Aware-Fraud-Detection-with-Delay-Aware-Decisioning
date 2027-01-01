import { createContext, type ReactNode, useCallback, useContext, useMemo, useState } from 'react'
import { DATASETS, type DatasetKey, initialDataset, STORAGE_KEY } from './datasetChoice'

interface DatasetState { dataset: DatasetKey; setDataset: (next: DatasetKey) => void; label: string }

const DatasetContext = createContext<DatasetState | null>(null)

function stored(): string | null {
  try { return localStorage.getItem(STORAGE_KEY) } catch { return null }
}

export function DatasetProvider({ children }: { children: ReactNode }) {
  const [dataset, setState] = useState<DatasetKey>(() => initialDataset(window.location.search, stored()))
  const setDataset = useCallback((next: DatasetKey) => {
    setState(next)
    try { localStorage.setItem(STORAGE_KEY, next) } catch { /* private mode */ }
  }, [])
  const value = useMemo(() => ({ dataset, setDataset, label: DATASETS[dataset].label }), [dataset, setDataset])
  return <DatasetContext.Provider value={value}>{children}</DatasetContext.Provider>
}

export function useDataset(): DatasetState {
  const state = useContext(DatasetContext)
  if (!state) throw new Error('useDataset needs a DatasetProvider')
  return state
}
