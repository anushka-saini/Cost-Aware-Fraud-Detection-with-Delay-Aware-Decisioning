import { TierBadge } from '@/components/common'
import type { IeeeTier } from './api'

// IEEE-CIS's tiers are approve, review and block; on the dashboard they wear PaySim's badges.
const AS_TIER = { approve: 'ALLOW', review: 'REVIEW', block: 'BLOCK' } as const

export const IeeeTierBadge = ({ tier }: { tier: IeeeTier }) => <TierBadge tier={AS_TIER[tier]} />

export const TruthCell = ({ fraud }: { fraud: number }) =>
  fraud ? <span className="font-medium text-block-ink">Fraud</span> : <span className="text-muted">Legitimate</span>
