export type DominantTtftPhase = 'cache_restore' | 'prefill_compute' | 'queue_wait' | 'none'

export type TierPressure = 'ok' | 'tight' | 'critical' | 'idle'

export type ExactnessSealStatus = 'bit_exact' | 'opt_in_guarded' | 'unsealed' | 'unknown'

export type LiveHudPayload = {
  schema_version?: number
  model?: string
  quant_format?: string
  ttft?: {
    cache_restore_ms?: number
    prefill_compute_ms?: number
    queue_wait_ms?: number
    first_decode_ms?: number
    total_ttft_ms?: number
    cached_tokens?: number
    computed_tokens?: number
    cache_hit_pct?: number
    dominant_phase?: string
  } | null
  residency?: {
    vram_bytes?: number
    vram_budget_bytes?: number
    vram_headroom_bytes?: number
    ram_bytes?: number
    ram_budget_bytes?: number
    ram_headroom_bytes?: number
    nvme_bytes?: number
    nvme_budget_bytes?: number
    nvme_headroom_bytes?: number
    vram_hits?: number
    ram_hits?: number
    nvme_hits?: number
  } | null
  exactness?: {
    exactness_sealed?: boolean
    bit_exact?: boolean
    status?: string
    profile_prefix?: string | null
    auto_tune_speedup_pct?: number | null
    auto_tune_refused?: boolean
  } | null
  decode_tok_s?: number | null
  spec_accept_ratio?: number | null
}

export type LiveTelemetryFallback = {
  model?: string | null
  decodeTps?: number | null
  tierBytes?: { vram?: number; ram?: number; nvme?: number } | null
}

export type SplitTtftModel = {
  available: boolean
  cacheRestoreMs: number
  prefillComputeMs: number
  queueWaitMs: number
  firstDecodeMs: number
  totalMs: number
  cacheRestorePct: number
  prefillComputePct: number
  queueWaitPct: number
  cacheHitPct: number | null
  dominantPhase: DominantTtftPhase
  barAriaLabel: string
}

export type TierMeterRow = {
  id: 'vram' | 'ram' | 'nvme'
  label: 'VRAM' | 'Host RAM' | 'NVMe'
  usedBytes: number
  budgetBytes: number
  headroomBytes: number
  usagePct: number
  headroomPct: number
  overBudget: boolean
  hasBudget: boolean
  usedLabel: string
  budgetLabel: string
  headroomLabel: string
  pressure: TierPressure
  ariaLabel: string
}

export type ResidencyMeterModel = {
  available: boolean
  tiers: TierMeterRow[]
}

export type ExactnessPillModel = {
  available: boolean
  sealed: boolean
  bitExact: boolean
  status: ExactnessSealStatus
  sealLabel: string
  sealTone: 'good' | 'warn' | 'muted'
  profilePrefix: string | null
  showAutoTuneBadge: boolean
  autoTuneSpeedupPct: number | null
  autoTuneLabel: string | null
  autoTuneRefused: boolean
}

export type DecodePillModel = {
  available: boolean
  tokPerSec: number | null
  label: string
  specAcceptPct: string | null
}

export type LiveHudModel = {
  available: boolean
  fallbackNote: string
  modelLabel: string
  quantLabel: string
  ttft: SplitTtftModel
  residency: ResidencyMeterModel
  exactness: ExactnessPillModel
  decode: DecodePillModel
}

const GIB = 1024 ** 3
const MIB = 1024 ** 2
const NS_PER_MS = 1_000_000
const HEX_PREFIX = /^[0-9a-fA-F]{8}$/
const TFQ_VARIANT = /^tf[qp]\d+/i
const SEALED_STATUSES = new Set(['', 'bit_exact_default', 'bit_exact', 'sealed', 'verified'])
const BIT_EXACT_STATUSES = new Set(['bit_exact_default', 'bit_exact'])

function isRecord(v: unknown): v is Record<string, unknown> {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v))
}

function hasOwn(obj: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key)
}

function clampNonNegNumber(v: unknown): number | null {
  if (typeof v !== 'number') return null
  if (!Number.isFinite(v) || v <= 0) return 0
  return v
}

function clampNonNegInt(v: unknown): number | null {
  const n = clampNonNegNumber(v)
  return n === null ? null : Math.floor(n)
}

function cleanText(v: unknown, limit = 128): string {
  return typeof v === 'string' ? v.trim().slice(0, limit) : ''
}

export function normalizeQuantFormat(v: unknown): string {
  const text = cleanText(v, 32)
  return TFQ_VARIANT.test(text) ? 'TFQ' : text
}

export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

export function formatDurationMs(ms: number): string {
  const clean = clampNonNegNumber(ms) ?? 0
  if (clean >= 1000) return `${(clean / 1000).toFixed(2)} s`
  if (clean >= 100) return `${Math.round(clean)} ms`
  return `${clean.toFixed(1)} ms`
}

export function formatBytesCompact(bytes: number): string {
  const n = clampNonNegNumber(bytes) ?? 0
  if (n >= GIB) return `${(n / GIB).toFixed(1)} GiB`
  if (n >= MIB) return `${(n / MIB).toFixed(1)} MiB`
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KiB`
  return `${Math.round(n)} B`
}

export function formatSpeedTps(tps: number | null | undefined): string {
  if (typeof tps !== 'number' || !Number.isFinite(tps) || tps < 0) return '—'
  return tps >= 100 ? `${Math.round(tps)} tok/s` : `${tps.toFixed(1)} tok/s`
}

export function formatSpeedupPct(pct: number): string {
  const clean = clampNonNegNumber(pct) ?? 0
  return `Auto-tuned +${clean.toFixed(1)}%`
}

function proportionalTenths(values: [number, number, number]): [number, number, number] {
  const maxVal = Math.max(values[0], values[1], values[2])
  if (!Number.isFinite(maxVal) || maxVal <= 0) return [0, 0, 0]
  const scaled = values.map((v) => v / maxVal)
  const sum = scaled[0] + scaled[1] + scaled[2]
  if (!Number.isFinite(sum) || sum <= 0) return [0, 0, 0]
  const exact = scaled.map((v) => (v / sum) * 1000)
  const floors = exact.map((e) => Math.floor(e))
  let rem = 1000 - (floors[0] + floors[1] + floors[2])
  const order = [0, 1, 2].sort((a, b) => (exact[b] - floors[b]) - (exact[a] - floors[a]))
  for (let i = 0; i < order.length && rem > 0; i++) {
    floors[order[i]] += 1
    rem -= 1
  }
  return [floors[0] / 10, floors[1] / 10, floors[2] / 10]
}

function readMsField(node: Record<string, unknown>, msKey: string, nsKey: string): number | null {
  if (msKey in node && node[msKey] !== undefined && node[msKey] !== null) {
    return clampNonNegNumber(node[msKey])
  }
  if (nsKey in node && node[nsKey] !== undefined && node[nsKey] !== null) {
    const ns = clampNonNegNumber(node[nsKey])
    return ns === null ? null : ns / NS_PER_MS
  }
  return null
}

function parseTtft(src: Record<string, unknown>): SplitTtftModel {
  const node = isRecord(src.ttft) ? src.ttft : src
  const cacheMs = readMsField(node, 'cache_restore_ms', 'cache_restore_ns')
  const prefillMs = readMsField(node, 'prefill_compute_ms', 'prefill_compute_ns')
  const queueMs = readMsField(node, 'queue_wait_ms', 'queue_wait_ns')
  const decodeMs = readMsField(node, 'first_decode_ms', 'first_decode_ns')
  const reportedTotal = readMsField(node, 'total_ttft_ms', 'total_ttft_ns')
  if (cacheMs === null && prefillMs === null && queueMs === null) {
    return {
      available: false,
      cacheRestoreMs: 0,
      prefillComputeMs: 0,
      queueWaitMs: 0,
      firstDecodeMs: 0,
      totalMs: 0,
      cacheRestorePct: 0,
      prefillComputePct: 0,
      queueWaitPct: 0,
      cacheHitPct: null,
      dominantPhase: 'none',
      barAriaLabel: 'Split TTFT telemetry unavailable',
    }
  }
  const c = cacheMs ?? 0
  const p = prefillMs ?? 0
  const q = queueMs ?? 0
  const d = decodeMs ?? 0
  const partsSum = c + p + q + d
  const safeSum = Number.isFinite(partsSum) ? partsSum : Number.MAX_VALUE
  const rawTotal = Math.max(reportedTotal ?? 0, safeSum)
  const totalMs = Number.isFinite(rawTotal) ? rawTotal : Number.MAX_VALUE
  const [cPct, pPct, qPct] = proportionalTenths([c, p, q])
  const phaseMax = Math.max(c, p, q)
  let dominantPhase: DominantTtftPhase = 'none'
  if (phaseMax > 0) {
    dominantPhase = 'queue_wait'
    let best = q
    if (c > best) { best = c; dominantPhase = 'cache_restore' }
    if (p > best) dominantPhase = 'prefill_compute'
  }
  const cachedTok = clampNonNegInt(node.cached_tokens) ?? 0
  const computedTok = clampNonNegInt(node.computed_tokens) ?? 0
  const tokenMax = Math.max(cachedTok, computedTok)
  let cacheHitPct: number | null = null
  const rawHit = clampNonNegNumber(node.cache_hit_pct)
  if (rawHit !== null) {
    cacheHitPct = Math.min(100, rawHit)
  } else if (tokenMax > 0) {
    const ratio = (cachedTok / tokenMax) / ((cachedTok / tokenMax) + (computedTok / tokenMax))
    cacheHitPct = Number.isFinite(ratio) ? Math.min(100, Math.max(0, ratio * 100)) : 0
  }
  const barAriaLabel = `Split TTFT ${formatDurationMs(totalMs)}: Cache Restore ${formatDurationMs(c)} (${cPct.toFixed(1)}%), Prefill Compute ${formatDurationMs(p)} (${pPct.toFixed(1)}%), Queue Wait ${formatDurationMs(q)} (${qPct.toFixed(1)}%)`
  return {
    available: true,
    cacheRestoreMs: c,
    prefillComputeMs: p,
    queueWaitMs: q,
    firstDecodeMs: d,
    totalMs,
    cacheRestorePct: cPct,
    prefillComputePct: pPct,
    queueWaitPct: qPct,
    cacheHitPct,
    dominantPhase,
    barAriaLabel,
  }
}

function firstInt(node: Record<string, unknown>, keys: readonly string[]): number | null {
  for (const key of keys) {
    if (key in node && node[key] !== undefined && node[key] !== null) {
      const val = clampNonNegInt(node[key])
      if (val !== null) return val
    }
  }
  return null
}

function buildTierRow(
  id: 'vram' | 'ram' | 'nvme',
  label: 'VRAM' | 'Host RAM' | 'NVMe',
  usedIn: number | null,
  budgetIn: number | null,
  headroomIn: number | null,
): { present: boolean; row: TierMeterRow } {
  const present = usedIn !== null || budgetIn !== null || headroomIn !== null
  const usedBytes = usedIn ?? 0
  const derivedBudget = headroomIn !== null ? usedBytes + headroomIn : 0
  const budgetBytes = budgetIn !== null
    ? budgetIn
    : (headroomIn !== null && Number.isFinite(derivedBudget) ? derivedBudget : 0)
  const hasBudget = budgetBytes > 0
  const overBudget = hasBudget && usedBytes > budgetBytes
  const headroomBytes = hasBudget ? Math.max(0, budgetBytes - usedBytes) : (headroomIn ?? 0)
  const rawUsage = !hasBudget
    ? 0
    : usedBytes >= budgetBytes
      ? 100
      : Math.round((usedBytes / budgetBytes) * 1000) / 10
  const usagePct = hasBudget && Number.isFinite(rawUsage) ? Math.min(100, Math.max(0, rawUsage)) : 0
  const headroomPct = hasBudget ? Math.max(0, Math.round((100 - usagePct) * 10) / 10) : 0
  const pressure: TierPressure = !hasBudget
    ? 'idle'
    : (overBudget || usagePct >= 95)
      ? 'critical'
      : usagePct >= 80
        ? 'tight'
        : 'ok'
  const usedLabel = formatBytesCompact(usedBytes)
  const budgetLabel = hasBudget ? formatBytesCompact(budgetBytes) : '—'
  const headroomLabel = hasBudget || headroomIn !== null ? `${formatBytesCompact(headroomBytes)} free` : 'no budget'
  const ariaLabel = hasBudget
    ? `${label}: ${usedLabel} of ${budgetLabel} used (${usagePct.toFixed(1)}%), ${formatBytesCompact(headroomBytes)} headroom`
    : `${label}: ${usedLabel} used`
  return {
    present,
    row: {
      id,
      label,
      usedBytes,
      budgetBytes,
      headroomBytes,
      usagePct,
      headroomPct,
      overBudget,
      hasBudget,
      usedLabel,
      budgetLabel,
      headroomLabel,
      pressure,
      ariaLabel,
    },
  }
}

function parseResidency(src: Record<string, unknown>, fallback?: LiveTelemetryFallback): ResidencyMeterModel {
  const node = isRecord(src.residency) ? src.residency : src
  const v = buildTierRow(
    'vram',
    'VRAM',
    firstInt(node, ['vram_used_bytes', 'vram_bytes']) ?? clampNonNegInt(fallback?.tierBytes?.vram),
    firstInt(node, ['vram_budget_bytes', 'vram_cap_bytes']),
    firstInt(node, ['vram_headroom_bytes']),
  )
  const r = buildTierRow(
    'ram',
    'Host RAM',
    firstInt(node, ['ram_used_bytes', 'ram_bytes']) ?? clampNonNegInt(fallback?.tierBytes?.ram),
    firstInt(node, ['ram_budget_bytes', 'ram_cap_bytes']),
    firstInt(node, ['ram_headroom_bytes']),
  )
  const n = buildTierRow(
    'nvme',
    'NVMe',
    firstInt(node, ['nvme_used_bytes', 'nvme_bytes', 'ssd_bytes']) ?? clampNonNegInt(fallback?.tierBytes?.nvme),
    firstInt(node, ['nvme_budget_bytes', 'nvme_cap_bytes', 'ssd_budget_bytes', 'ssd_cap_bytes']),
    firstInt(node, ['nvme_headroom_bytes']),
  )
  return { available: v.present || r.present || n.present, tiers: [v.row, r.row, n.row] }
}

function parseExactness(src: Record<string, unknown>): ExactnessPillModel {
  const ex = isRecord(src.exactness) ? src.exactness : {}
  const at = isRecord(src.auto_tune) ? src.auto_tune : {}
  const hasSignal =
    'exactness_sealed' in src ||
    'auto_tune_speedup_pct' in src ||
    'auto_tune_gain_pct' in src ||
    Object.keys(ex).length > 0 ||
    Object.keys(at).length > 0
  if (!hasSignal) {
    return {
      available: false,
      sealed: false,
      bitExact: false,
      status: 'unknown',
      sealLabel: 'Seal n/a',
      sealTone: 'muted',
      profilePrefix: null,
      showAutoTuneBadge: false,
      autoTuneSpeedupPct: null,
      autoTuneLabel: null,
      autoTuneRefused: false,
    }
  }
  const malformedStatus = hasOwn(ex, 'status') && typeof ex.status !== 'string'
  const rawStatus = malformedStatus ? 'unsealed' : cleanText(ex.status, 32).toLowerCase()
  const rawPrefix = cleanText(ex.profile_prefix, 16)
  const profilePrefix = HEX_PREFIX.test(rawPrefix) ? rawPrefix.toLowerCase() : null
  const explicit: unknown[] = []
  if (hasOwn(src, 'exactness_sealed')) explicit.push(src.exactness_sealed)
  if (hasOwn(ex, 'sealed')) explicit.push(ex.sealed)
  if (hasOwn(ex, 'exactness_sealed')) explicit.push(ex.exactness_sealed)
  // Fail closed via allowlist: only verified/exact or absent status may seal when explicit booleans are true.
  const statusAllowed = !malformedStatus && SEALED_STATUSES.has(rawStatus)
  const sealed = statusAllowed && explicit.length > 0 && explicit.every((v) => v === true)
  const bitExact = sealed || (!malformedStatus && explicit.length === 0 && BIT_EXACT_STATUSES.has(rawStatus))
  let speedupPct: number | null = null
  for (const candidate of [
    src.auto_tune_speedup_pct,
    src.auto_tune_gain_pct,
    ex.auto_tune_speedup_pct,
    at.speedup_pct,
    at.gain_pct,
  ]) {
    if (candidate !== undefined && candidate !== null) {
      const parsed = clampNonNegNumber(candidate)
      speedupPct = parsed !== null && Number.isFinite(parsed) ? parsed : null
      break
    }
  }
  if (speedupPct === null && at.speedup_ratio !== undefined && at.speedup_ratio !== null) {
    const ratio = clampNonNegNumber(at.speedup_ratio)
    if (ratio !== null && Number.isFinite(ratio) && ratio > 1) {
      const derived = (ratio - 1) * 100
      if (Number.isFinite(derived) && derived > 0) speedupPct = derived
    }
  }
  const hasPositiveSpeedup = speedupPct !== null && Number.isFinite(speedupPct) && speedupPct > 0
  const verifiedOk =
    (!hasOwn(at, 'verified') || at.verified === true) &&
    (!hasOwn(src, 'verified') || src.verified === true) &&
    (!hasOwn(src, 'auto_tune_verified') || src.auto_tune_verified === true)
  const showAutoTuneBadge = sealed && verifiedOk && hasPositiveSpeedup
  const autoTuneRefused = Boolean(ex.auto_tune_refused) || (hasPositiveSpeedup && !showAutoTuneBadge)
  let status: ExactnessSealStatus = 'unknown'
  if (rawStatus === 'opt_in_guarded') status = 'opt_in_guarded'
  else if (bitExact) status = 'bit_exact'
  else if (explicit.length > 0 || rawStatus !== '' || malformedStatus) status = 'unsealed'
  const sealLabel = status === 'bit_exact'
    ? 'Bit-Exact'
    : status === 'opt_in_guarded'
      ? (profilePrefix ? `Opt-in ${profilePrefix}` : 'Opt-in Guarded')
      : status === 'unsealed'
        ? 'Unsealed'
        : 'Seal n/a'
  const sealTone: 'good' | 'warn' | 'muted' = status === 'bit_exact' ? 'good' : status === 'unknown' ? 'muted' : 'warn'
  return {
    available: true,
    sealed,
    bitExact,
    status,
    sealLabel,
    sealTone,
    profilePrefix,
    showAutoTuneBadge,
    autoTuneSpeedupPct: showAutoTuneBadge ? speedupPct : null,
    autoTuneLabel: showAutoTuneBadge && speedupPct !== null ? formatSpeedupPct(speedupPct) : null,
    autoTuneRefused,
  }
}

function parseDecode(src: Record<string, unknown>, fallback?: LiveTelemetryFallback): DecodePillModel {
  const dec = isRecord(src.decode) ? src.decode : {}
  const live = isRecord(src.live) ? src.live : {}
  let tokPerSec: number | null = null
  for (const candidate of [
    dec.tok_s,
    src.decode_tok_s,
    src.decode_tps,
    live.decode_tokens_per_second,
    fallback?.decodeTps,
  ]) {
    if (candidate !== undefined && candidate !== null) {
      const n = clampNonNegNumber(candidate)
      if (n !== null) {
        tokPerSec = n
        break
      }
    }
  }
  let specAcceptPct: string | null = null
  const rawSpec = 'spec_accept_ratio' in dec ? dec.spec_accept_ratio : src.spec_accept_ratio
  if (rawSpec !== undefined && rawSpec !== null) {
    const ratio = clampNonNegNumber(rawSpec)
    if (ratio !== null) specAcceptPct = `${(Math.min(1, ratio) * 100).toFixed(0)}% spec`
  }
  return {
    available: tokPerSec !== null,
    tokPerSec,
    label: formatSpeedTps(tokPerSec),
    specAcceptPct,
  }
}

export function buildLiveHudModel(raw: unknown, fallback?: LiveTelemetryFallback): LiveHudModel {
  const obj = isRecord(raw) ? raw : {}
  const src = isRecord(obj.live_hud) ? obj.live_hud : isRecord(obj.tier_hud) ? obj.tier_hud : obj
  const ttft = parseTtft(src)
  const residency = parseResidency(src, fallback)
  const exactness = parseExactness(src)
  const decode = parseDecode(src, fallback)
  const available = ttft.available || residency.available || exactness.available
  const modelLabel = cleanText(src.model || obj.model || fallback?.model, 128)
  const quantLabel = normalizeQuantFormat(src.quant_format)
  return {
    available,
    fallbackNote: available
      ? ''
      : 'Live split-TTFT, residency, and exactness telemetry is not reported by this engine response.',
    modelLabel,
    quantLabel,
    ttft,
    residency,
    exactness,
    decode,
  }
}

export function renderLiveHudHtml(raw: unknown, fallback?: LiveTelemetryFallback): string {
  const hud = buildLiveHudModel(raw, fallback)
  if (!hud.available) {
    const note = escapeHtml(hud.fallbackNote)
    const speedPill = hud.decode.available
      ? `<span class="live-hud-pill muted" data-hud-speed>${escapeHtml(hud.decode.label)}</span>`
      : ''
    return `<section class="card live-hud live-hud-idle" data-hud="live-telemetry" data-exactness-sealed="false"><div class="live-hud-head"><b>Live Inference Telemetry</b><div class="live-hud-pills">${speedPill}<span class="live-hud-pill muted">Unavailable</span></div></div><p class="small muted">${note}</p></section>`
  }
  const modelTag = hud.modelLabel ? `<span class="live-hud-tag">${escapeHtml(hud.modelLabel)}</span>` : ''
  const quantTag = hud.quantLabel ? `<span class="live-hud-tag mono">${escapeHtml(hud.quantLabel)}</span>` : ''
  const sealPill = `<span class="live-hud-pill ${hud.exactness.sealTone}" data-hud-seal="${hud.exactness.status}">${escapeHtml(hud.exactness.sealLabel)}</span>`
  const autoTunePill = hud.exactness.showAutoTuneBadge && hud.exactness.autoTuneLabel
    ? `<span class="live-hud-pill accent" data-auto-tune-badge="true">${escapeHtml(hud.exactness.autoTuneLabel)}</span>`
    : ''
  const speedPill = hud.decode.available
    ? `<span class="live-hud-pill mono" data-hud-speed>${escapeHtml(hud.decode.label)}</span>`
    : ''
  const ttftHtml = hud.ttft.available
    ? `<div class="live-hud-block" data-hud-section="ttft"><div class="live-hud-subhead"><span>Split TTFT</span><span class="mono">${escapeHtml(formatDurationMs(hud.ttft.totalMs))}${hud.ttft.cacheHitPct !== null ? ` · ${hud.ttft.cacheHitPct.toFixed(1)}% hit` : ''}</span></div><div class="bar3 live-ttft-bar" role="img" aria-label="${escapeHtml(hud.ttft.barAriaLabel)}"><i class="ttft-cache" style="width:${hud.ttft.cacheRestorePct}%"></i><i class="ttft-prefill" style="width:${hud.ttft.prefillComputePct}%"></i><i class="ttft-queue" style="width:${hud.ttft.queueWaitPct}%"></i></div><div class="legend small live-hud-legend"><span><i class="ttft-cache"></i> Cache Restore ${escapeHtml(formatDurationMs(hud.ttft.cacheRestoreMs))} (${hud.ttft.cacheRestorePct.toFixed(1)}%)</span><span><i class="ttft-prefill"></i> Prefill Compute ${escapeHtml(formatDurationMs(hud.ttft.prefillComputeMs))} (${hud.ttft.prefillComputePct.toFixed(1)}%)</span><span><i class="ttft-queue"></i> Queue Wait ${escapeHtml(formatDurationMs(hud.ttft.queueWaitMs))} (${hud.ttft.queueWaitPct.toFixed(1)}%)</span></div></div>`
    : `<div class="live-hud-block live-hud-empty" data-hud-section="ttft"><span class="small muted">Split TTFT timing not reported</span></div>`
  const tierRows = hud.residency.tiers
    .map((t) => `<div class="live-tier-row" data-tier="${t.id}"><div class="live-tier-head"><span>${escapeHtml(t.label)}</span><span class="mono small">${escapeHtml(t.usedLabel)}${t.hasBudget ? ` / ${escapeHtml(t.budgetLabel)}` : ''} · ${escapeHtml(t.headroomLabel)}</span></div><div class="live-tier-track" role="img" aria-label="${escapeHtml(t.ariaLabel)}"><i class="live-tier-used tone-${t.pressure}" style="width:${t.usagePct}%"></i><i class="live-tier-headroom" style="width:${t.headroomPct}%"></i></div></div>`)
    .join('')
  const residencyHtml = hud.residency.available
    ? `<div class="live-hud-block" data-hud-section="residency"><div class="live-hud-subhead"><span>3-Tier Memory Residency</span></div><div class="live-tier-grid">${tierRows}</div></div>`
    : `<div class="live-hud-block live-hud-empty" data-hud-section="residency"><span class="small muted">3-tier memory budgets not reported</span></div>`
  return `<section class="card live-hud" data-hud="live-telemetry" data-exactness-sealed="${hud.exactness.sealed ? 'true' : 'false'}"><div class="live-hud-head"><div class="live-hud-title"><b>Live Inference Telemetry</b>${modelTag}${quantTag}</div><div class="live-hud-pills">${sealPill}${autoTunePill}${speedPill}</div></div>${ttftHtml}${residencyHtml}</section>`
}
