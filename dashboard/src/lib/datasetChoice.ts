// Which dataset the dashboard shows. Plain functions with no React, so they can be tested on their own.

export type DatasetKey = 'paysim' | 'ieee_cis'

export interface DatasetInfo {
  label: string
  model: string
  description: string
}

export const DATASETS: Record<DatasetKey, DatasetInfo> = {
  paysim: { label: 'PaySim', model: 'fraud_scorer/v3', description: 'Simulated mobile-money transfers' },
  ieee_cis: { label: 'IEEE-CIS', model: 'fraud_scorer/ieee_cis/v2', description: 'Real card-not-present payments (Vesta)' },
}

export const DATASET_KEYS = Object.keys(DATASETS) as DatasetKey[]
export const DEFAULT_DATASET: DatasetKey = 'paysim'
export const STORAGE_KEY = 'fraud:dataset'

export function isDataset(value: unknown): value is DatasetKey {
  return typeof value === 'string' && value in DATASETS
}

// A link may name the dataset (?dataset=ieee_cis); otherwise the last choice; otherwise PaySim.
export function initialDataset(search: string, stored: string | null): DatasetKey {
  const fromLink = new URLSearchParams(search).get('dataset')
  if (isDataset(fromLink)) return fromLink
  if (isDataset(stored)) return stored
  return DEFAULT_DATASET
}

// IEEE-CIS pages that work on rows run only on a computer with the data (Kaggle's rules).
const ROW_LEVEL_PAGES = new Set(['live', 'queue', 'case', 'simulator'])

export function needsLocalData(dataset: DatasetKey, page: string): boolean {
  return dataset === 'ieee_cis' && ROW_LEVEL_PAGES.has(page)
}

// The model label in the top bar. PaySim follows the version the service is serving.
export function modelLabel(dataset: DatasetKey, servingVersion: string | null | undefined): string {
  if (dataset === 'paysim' && servingVersion) return `fraud_scorer/${servingVersion}`
  return DATASETS[dataset].model
}
