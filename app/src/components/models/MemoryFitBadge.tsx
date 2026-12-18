import clsx from 'clsx'
import { formatBytes } from '../../lib/engine-format'
import { memoryFitStatus, type MemoryFitStatus, type MemoryFitTone } from '../../lib/memory-fit'

// Hardware memory-fit and KV exactness pills for model cards, inspector, and composer picker.

const FIT_TONES: Readonly<Record<MemoryFitTone, string>> = {
  ok: 'bg-positive/10 text-ink',
  warn: 'bg-warn/10 text-ink',
  bad: 'bg-danger/10 text-danger',
  muted: 'bg-ink-5 text-ink-2',
}

const DOT_TONES: Readonly<Record<MemoryFitTone, string>> = {
  ok: 'bg-positive',
  warn: 'bg-warn',
  bad: 'bg-danger',
  muted: 'bg-ink-4',
}

export interface MemoryFitBadgeProps {
  modelBytes?: number | null
  availableBytes?: number | null
  hasKvHeadroom?: boolean | null
  fit?: MemoryFitStatus | null
  compact?: boolean
  showExactness?: boolean
  hideUnknownFit?: boolean
}

function isPositiveFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 && value <= Number.MAX_SAFE_INTEGER
}

export function MemoryFitBadge({
  modelBytes,
  availableBytes,
  hasKvHeadroom = true,
  fit,
  compact = false,
  showExactness = true,
  hideUnknownFit = false,
}: MemoryFitBadgeProps) {
  const resolved = fit ?? memoryFitStatus(modelBytes, availableBytes, hasKvHeadroom)
  const showFit = !hideUnknownFit || resolved.tier !== 'unknown'
  if (!showFit && !showExactness) return null
  const sizeClass = compact ? 'px-1.5 py-px text-[11px] leading-4' : 'px-1.5 py-0.5 text-[12px]'
  const hasByteDetail = isPositiveFinite(modelBytes) && isPositiveFinite(availableBytes)
  const fitTitle = resolved.tier === 'unknown'
    ? 'Hardware memory budget unavailable; fit is checked on load.'
    : hasByteDetail && resolved.usagePercent != null
      ? `${resolved.label} (${formatBytes(modelBytes)} / ${formatBytes(availableBytes)}, ${resolved.usagePercent}%)`
      : resolved.usagePercent != null
        ? `${resolved.label} (${resolved.usagePercent}%)`
        : resolved.label
  return (
    <span data-testid="memory-fit-group" className="inline-flex flex-wrap items-center gap-1.5">
      {showFit && (
        <span
          data-testid="memory-fit-badge"
          data-fit-tier={resolved.tier}
          title={fitTitle}
          className={clsx('inline-flex shrink-0 items-center gap-1.5 rounded-md font-medium', sizeClass, FIT_TONES[resolved.tone])}
        >
          <span aria-hidden="true" className={clsx('h-1.5 w-1.5 shrink-0 rounded-full', DOT_TONES[resolved.tone])} />
          {resolved.label}
        </span>
      )}
      {showExactness && (
        <span
          data-testid="exactness-badge"
          title="Verified FP16/BF16 KV-cache exactness without lossy KV quantization."
          className={clsx('inline-flex shrink-0 items-center rounded-md border border-line bg-card-2 font-medium text-ink-2', sizeClass)}
        >
          {resolved.exactnessLabel}
        </span>
      )}
    </span>
  )
}
