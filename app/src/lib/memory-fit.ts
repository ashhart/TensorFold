// Deterministic hardware memory-fit classification and KV exactness metadata for local models.

export const MEMORY_FIT_TIGHT_RATIO = 0.85
export const MAX_MEMORY_BYTES = Number.MAX_SAFE_INTEGER
export const EXACTNESS_BADGE_LABEL = '100% Exact (FP16/BF16 KV)'

export type MemoryFitTier = 'fits' | 'tight' | 'spills' | 'unknown'
export type MemoryFitTone = 'ok' | 'warn' | 'bad' | 'muted'

export const MEMORY_FIT_LABELS: Readonly<Record<MemoryFitTier, string>> = {
  fits: 'Fits VRAM/Unified',
  tight: 'Tight — Reduce Context',
  spills: 'Spills to SSD Tier',
  unknown: 'Memory Fit Unverified',
}

export interface MemoryFitStatus {
  tier: MemoryFitTier
  label: string
  tone: MemoryFitTone
  ratio: number | null
  usagePercent: number | null
  headroomBytes: number | null
  exactnessLabel: string
  kvExact: true
}

function isValidByteCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 && value <= MAX_MEMORY_BYTES
}

function unknownStatus(): MemoryFitStatus {
  return {
    tier: 'unknown',
    label: MEMORY_FIT_LABELS.unknown,
    tone: 'muted',
    ratio: null,
    usagePercent: null,
    headroomBytes: null,
    exactnessLabel: EXACTNESS_BADGE_LABEL,
    kvExact: true,
  }
}

export function resolveAvailableMemoryBytes(
  status: { memoryLimitBytes?: number | null; totalMemoryBytes?: number | null } | null | undefined,
): number | null {
  if (!status) return null
  if (isValidByteCount(status.memoryLimitBytes)) return status.memoryLimitBytes
  if (isValidByteCount(status.totalMemoryBytes)) return status.totalMemoryBytes
  return null
}

// Classify hardware residency tier from model footprint, available memory, and KV headroom.
export function memoryFitStatus(
  modelBytes: number | null | undefined,
  availableBytes: number | null | undefined,
  hasKvHeadroom: boolean | null | undefined = true,
): MemoryFitStatus {
  if (!isValidByteCount(modelBytes) || !isValidByteCount(availableBytes)) return unknownStatus()
  const ratio = modelBytes / availableBytes
  const headroomBytes = availableBytes - modelBytes
  if (!Number.isFinite(ratio) || !Number.isFinite(headroomBytes)) return unknownStatus()
  const scaledPercent = ratio * 100
  const usagePercent = Number.isFinite(scaledPercent)
    ? Math.min(MAX_MEMORY_BYTES, Math.max(0, Math.round(scaledPercent)))
    : MAX_MEMORY_BYTES
  const kvHeadroomOk = hasKvHeadroom !== false
  if (modelBytes > availableBytes || ratio > 1) {
    return {
      tier: 'spills',
      label: MEMORY_FIT_LABELS.spills,
      tone: 'bad',
      ratio,
      usagePercent,
      headroomBytes,
      exactnessLabel: EXACTNESS_BADGE_LABEL,
      kvExact: true,
    }
  }
  if (!kvHeadroomOk || ratio > MEMORY_FIT_TIGHT_RATIO) {
    return {
      tier: 'tight',
      label: MEMORY_FIT_LABELS.tight,
      tone: 'warn',
      ratio,
      usagePercent,
      headroomBytes,
      exactnessLabel: EXACTNESS_BADGE_LABEL,
      kvExact: true,
    }
  }
  return {
    tier: 'fits',
    label: MEMORY_FIT_LABELS.fits,
    tone: 'ok',
    ratio,
    usagePercent,
    headroomBytes,
    exactnessLabel: EXACTNESS_BADGE_LABEL,
    kvExact: true,
  }
}
