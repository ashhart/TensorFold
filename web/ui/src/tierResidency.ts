export type FitRating = 'XS' | 'S' | 'M' | 'L'

export type TierSplit = {
  vram_hot_pct: number
  ram_warm_pct: number
  ssd_cold_pct: number
  vram_hot_experts: number
  ram_warm_experts: number
  ssd_cold_experts: number
  total_experts: number
  vram_bytes: number
  ram_bytes: number
  ssd_bytes: number
}

export type TierTelemetry = {
  vram_hits: number
  ram_hits: number
  ssd_hits: number
  promotions: number
  evictions: number
  bytes_moved: number
  promotions_per_sec: number
  vram_hit_rate: number
  ram_hit_rate: number
  ssd_hit_rate: number
}

export type EngramSsdStatus = {
  offloaded: boolean
  table_bytes: number
  headroom_bytes: number
  threshold_bytes: number
  page_bytes: number
  direct_io: boolean
  lookups: number
  bytes_read: number
  reason: string
}

export type HwProbeStatus = {
  ram_bw_gbps: number
  nvme_bw_gbps: number
  probe_bytes: number
  probed: boolean
  nvme_direct_io?: boolean
  timed_out?: boolean
}

export type TierFitCard = {
  rating: FitRating
  fits: boolean
  bw_limited?: boolean
  est_cold_slab_ms?: number
  headline: string
  summary: string
  gpu_gb: number
  ram_gb: number
  context_tokens: number
  vram_hot_pct: number
  ram_warm_pct: number
  ssd_cold_pct: number
}

export type HeteroGpuRank = {
  rank: number
  device_index: number
  name: string
  vram_bytes: number
  headroom_bytes: number
  pcie_bw_gbps: number
  expert_slots: number
  expert_start: number
  expert_count: number
  layer_start: number
  layer_count: number
  kv_bytes: number
}

export type TierResidencyStatus = {
  schema: number
  active: boolean
  model: string
  context_tokens: number
  tiers: TierSplit
  telemetry: TierTelemetry
  engram_ssd: EngramSsdStatus
  hw_probe: HwProbeStatus
  fit_card: TierFitCard | null
  hetero_gpus: HeteroGpuRank[]
}

export type TierHudModel = {
  active: boolean
  fallbackNote: string
  modelLabel: string
  bar: { vramPct: number; ramPct: number; ssdPct: number; ariaLabel: string }
  counts: { vram: number; ram: number; ssd: number; total: number }
  bytes: { vram: string; ram: string; ssd: string }
  telemetry: {
    vramHitRate: string
    ramHitRate: string
    ssdHitRate: string
    promotionsPerSec: string
    promotions: number
    evictions: number
    bytesMoved: string
  }
  engram: {
    offloaded: boolean
    badge: string
    tone: 'accent' | 'muted'
    detail: string
  }
  fitCard: {
    rating: FitRating
    fits: boolean
    bwLimited: boolean
    headline: string
    probeLine: string
  } | null
  heteroGpus: {
    rank: number
    name: string
    vram: string
    headroom: string
    pcie: string
    experts: string
    kv: string
  }[]
}

const RATINGS = new Set<FitRating>(['XS', 'S', 'M', 'L'])
const GIB = 1024 ** 3
const MIB = 1024 ** 2

function finiteNonNeg(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : fallback
}

function clampPct(v: unknown): number {
  return Math.min(100, Math.round(finiteNonNeg(v, 0)))
}

function unitRate(v: unknown, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback
  return Math.min(1, Math.max(0, v))
}

export function formatContextLabel(tokens: number): string {
  const n = Math.max(0, Math.floor(finiteNonNeg(tokens, 0)))
  if (n >= 1024 * 1024 && n % (1024 * 1024) === 0) return `${n / (1024 * 1024)}M`
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`
  return String(n)
}

export function formatBytesCompact(bytes: number): string {
  const n = finiteNonNeg(bytes, 0)
  if (n >= GIB) return `${(n / GIB).toFixed(1)} GiB`
  if (n >= MIB) return `${(n / MIB).toFixed(1)} MiB`
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KiB`
  return `${Math.round(n)} B`
}

export function formatRatePct(rate: number | null | undefined): string {
  if (typeof rate !== 'number' || !Number.isFinite(rate)) return '—'
  const clamped = Math.min(1, Math.max(0, rate))
  return `${(clamped * 100).toFixed(1)}%`
}

export function buildFitHeadline(card: {
  fits: boolean
  gpu_gb: number
  ram_gb: number
  context_tokens: number
  vram_hot_pct: number
  ram_warm_pct: number
  ssd_cold_pct: number
}): string {
  const verb = card.fits ? 'Fits' : 'Exceeds'
  const ctx = formatContextLabel(card.context_tokens)
  return `${verb} ${Math.round(card.gpu_gb)} GB GPU + ${Math.round(card.ram_gb)} GB RAM at ${ctx} ctx — Hot VRAM: ${clampPct(card.vram_hot_pct)}% experts, Warm RAM: ${clampPct(card.ram_warm_pct)}%, Cold NVMe: ${clampPct(card.ssd_cold_pct)}%`
}

export function normalizeTierResidency(raw: unknown): TierResidencyStatus | null {
  if (!raw || typeof raw !== 'object') return null
  const obj = raw as Record<string, unknown>
  if (typeof obj.active !== 'boolean') return null
  const tiersRaw = obj.tiers && typeof obj.tiers === 'object' ? obj.tiers as Record<string, unknown> : null
  if (obj.active && !tiersRaw) return null

  const vExp = Math.floor(finiteNonNeg(tiersRaw?.vram_hot_experts))
  const rExp = Math.floor(finiteNonNeg(tiersRaw?.ram_warm_experts))
  const sExp = Math.floor(finiteNonNeg(tiersRaw?.ssd_cold_experts))
  const tiers: TierSplit = {
    vram_hot_pct: clampPct(tiersRaw?.vram_hot_pct),
    ram_warm_pct: clampPct(tiersRaw?.ram_warm_pct),
    ssd_cold_pct: clampPct(tiersRaw?.ssd_cold_pct),
    vram_hot_experts: vExp,
    ram_warm_experts: rExp,
    ssd_cold_experts: sExp,
    total_experts: Math.floor(finiteNonNeg(tiersRaw?.total_experts, vExp + rExp + sExp)),
    vram_bytes: finiteNonNeg(tiersRaw?.vram_bytes),
    ram_bytes: finiteNonNeg(tiersRaw?.ram_bytes),
    ssd_bytes: finiteNonNeg(tiersRaw?.ssd_bytes),
  }

  const telRaw = obj.telemetry && typeof obj.telemetry === 'object' ? obj.telemetry as Record<string, unknown> : {}
  const vHits = Math.floor(finiteNonNeg(telRaw.vram_hits))
  const rHits = Math.floor(finiteNonNeg(telRaw.ram_hits))
  const sHits = Math.floor(finiteNonNeg(telRaw.ssd_hits))
  const totalHits = vHits + rHits + sHits
  const telemetry: TierTelemetry = {
    vram_hits: vHits,
    ram_hits: rHits,
    ssd_hits: sHits,
    promotions: Math.floor(finiteNonNeg(telRaw.promotions)),
    evictions: Math.floor(finiteNonNeg(telRaw.evictions)),
    bytes_moved: finiteNonNeg(telRaw.bytes_moved),
    promotions_per_sec: finiteNonNeg(telRaw.promotions_per_sec),
    vram_hit_rate: unitRate(telRaw.vram_hit_rate, totalHits ? vHits / totalHits : 0),
    ram_hit_rate: unitRate(telRaw.ram_hit_rate, totalHits ? rHits / totalHits : 0),
    ssd_hit_rate: unitRate(telRaw.ssd_hit_rate, totalHits ? sHits / totalHits : 0),
  }

  const engRaw = obj.engram_ssd && typeof obj.engram_ssd === 'object' ? obj.engram_ssd as Record<string, unknown> : {}
  const engram_ssd: EngramSsdStatus = {
    offloaded: Boolean(engRaw.offloaded),
    table_bytes: finiteNonNeg(engRaw.table_bytes),
    headroom_bytes: finiteNonNeg(engRaw.headroom_bytes),
    threshold_bytes: finiteNonNeg(engRaw.threshold_bytes),
    page_bytes: Math.floor(finiteNonNeg(engRaw.page_bytes, 4096)),
    direct_io: Boolean(engRaw.direct_io),
    lookups: Math.floor(finiteNonNeg(engRaw.lookups)),
    bytes_read: finiteNonNeg(engRaw.bytes_read),
    reason: typeof engRaw.reason === 'string' && engRaw.reason.trim() ? engRaw.reason.trim() : 'not_reported',
  }

  const probeRaw = obj.hw_probe && typeof obj.hw_probe === 'object' ? obj.hw_probe as Record<string, unknown> : {}
  const hw_probe: HwProbeStatus = {
    ram_bw_gbps: finiteNonNeg(probeRaw.ram_bw_gbps),
    nvme_bw_gbps: finiteNonNeg(probeRaw.nvme_bw_gbps),
    probe_bytes: Math.floor(finiteNonNeg(probeRaw.probe_bytes)),
    probed: Boolean(probeRaw.probed),
    nvme_direct_io: Boolean(probeRaw.nvme_direct_io),
    timed_out: Boolean(probeRaw.timed_out),
  }

  const ctx = Math.floor(finiteNonNeg(obj.context_tokens))
  const fcRaw = obj.fit_card && typeof obj.fit_card === 'object' ? obj.fit_card as Record<string, unknown> : null
  let fit_card: TierFitCard | null = null
  if (fcRaw) {
    const rawRating = typeof fcRaw.rating === 'string' ? fcRaw.rating.toUpperCase() as FitRating : 'S'
    const rating: FitRating = RATINGS.has(rawRating) ? rawRating : 'S'
    const fits = fcRaw.fits === undefined ? true : Boolean(fcRaw.fits)
    const gpu_gb = Math.floor(finiteNonNeg(fcRaw.gpu_gb))
    const ram_gb = Math.floor(finiteNonNeg(fcRaw.ram_gb))
    const fcCtx = Math.floor(finiteNonNeg(fcRaw.context_tokens, ctx))
    const vPct = fcRaw.vram_hot_pct === undefined ? tiers.vram_hot_pct : clampPct(fcRaw.vram_hot_pct)
    const rPct = fcRaw.ram_warm_pct === undefined ? tiers.ram_warm_pct : clampPct(fcRaw.ram_warm_pct)
    const sPct = fcRaw.ssd_cold_pct === undefined ? tiers.ssd_cold_pct : clampPct(fcRaw.ssd_cold_pct)
    const headline = typeof fcRaw.headline === 'string' && fcRaw.headline.trim()
      ? fcRaw.headline.trim()
      : buildFitHeadline({ fits, gpu_gb, ram_gb, context_tokens: fcCtx, vram_hot_pct: vPct, ram_warm_pct: rPct, ssd_cold_pct: sPct })
    fit_card = {
      rating,
      fits,
      bw_limited: Boolean(fcRaw.bw_limited),
      est_cold_slab_ms: finiteNonNeg(fcRaw.est_cold_slab_ms),
      headline,
      summary: typeof fcRaw.summary === 'string' ? fcRaw.summary.trim() : '',
      gpu_gb,
      ram_gb,
      context_tokens: fcCtx,
      vram_hot_pct: vPct,
      ram_warm_pct: rPct,
      ssd_cold_pct: sPct,
    }
  }

  const hetero_gpus: HeteroGpuRank[] = Array.isArray(obj.hetero_gpus)
    ? obj.hetero_gpus
      .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
      .map((item, idx) => ({
        rank: Math.floor(finiteNonNeg(item.rank, idx)),
        device_index: Math.floor(finiteNonNeg(item.device_index, idx)),
        name: typeof item.name === 'string' && item.name.trim() ? item.name.trim() : `GPU ${idx}`,
        vram_bytes: finiteNonNeg(item.vram_bytes),
        headroom_bytes: finiteNonNeg(item.headroom_bytes),
        pcie_bw_gbps: finiteNonNeg(item.pcie_bw_gbps),
        expert_slots: Math.floor(finiteNonNeg(item.expert_slots)),
        expert_start: Math.floor(finiteNonNeg(item.expert_start)),
        expert_count: Math.floor(finiteNonNeg(item.expert_count)),
        layer_start: Math.floor(finiteNonNeg(item.layer_start)),
        layer_count: Math.floor(finiteNonNeg(item.layer_count)),
        kv_bytes: finiteNonNeg(item.kv_bytes),
      }))
    : []

  return {
    schema: Math.floor(finiteNonNeg(obj.schema, 1)),
    active: obj.active,
    model: typeof obj.model === 'string' ? obj.model.trim() : '',
    context_tokens: ctx,
    tiers,
    telemetry,
    engram_ssd,
    hw_probe,
    fit_card,
    hetero_gpus,
  }
}

export function buildTierHudModel(raw: unknown): TierHudModel {
  const data = normalizeTierResidency(raw)
  if (!data || !data.active) {
    return {
      active: false,
      fallbackNote: 'Tiered expert residency is inactive — weights are fully resident or this engine does not report tiering.',
      modelLabel: data?.model || '',
      bar: { vramPct: 0, ramPct: 0, ssdPct: 0, ariaLabel: 'Tiered residency inactive' },
      counts: { vram: 0, ram: 0, ssd: 0, total: 0 },
      bytes: { vram: '0 B', ram: '0 B', ssd: '0 B' },
      telemetry: {
        vramHitRate: '—', ramHitRate: '—', ssdHitRate: '—',
        promotionsPerSec: '0.0/s', promotions: 0, evictions: 0, bytesMoved: '0 B',
      },
      engram: { offloaded: false, badge: 'Engram resident', tone: 'muted', detail: 'No NVMe offload active' },
      fitCard: null,
      heteroGpus: [],
    }
  }

  const { tiers, telemetry, engram_ssd: eng, hw_probe: probe, fit_card: fc } = data
  const sumPct = tiers.vram_hot_pct + tiers.ram_warm_pct + tiers.ssd_cold_pct
  const norm = sumPct > 0 ? 100 / sumPct : 0
  const vPct = Math.round(tiers.vram_hot_pct * norm)
  const rPct = Math.round(tiers.ram_warm_pct * norm)
  const sPct = sumPct > 0 ? Math.max(0, 100 - vPct - rPct) : 0

  const nvmeMode = probe.nvme_direct_io ? 'Direct IO' : 'buffered'
  const probeLine = probe.timed_out
    ? `Probe budget reached — fallback RAM ${probe.ram_bw_gbps.toFixed(1)} GB/s · NVMe ${probe.nvme_bw_gbps.toFixed(1)} GB/s`
    : probe.probed
      ? `Measured RAM ${probe.ram_bw_gbps.toFixed(1)} GB/s · NVMe ${probe.nvme_bw_gbps.toFixed(1)} GB/s (${nvmeMode})`
      : 'Hardware bandwidth micro-probe pending'

  const engDetail = eng.offloaded
    ? `${formatBytesCompact(eng.table_bytes)} on NVMe${eng.direct_io ? ' (Direct IO)' : ''} · ${eng.lookups.toLocaleString()} lookups (${formatBytesCompact(eng.bytes_read)} read)`
    : eng.table_bytes > 0
      ? `${formatBytesCompact(eng.table_bytes)} kept in host RAM`
      : 'No Engram table attached'

  return {
    active: true,
    fallbackNote: '',
    modelLabel: data.model,
    bar: {
      vramPct: vPct,
      ramPct: rPct,
      ssdPct: sPct,
      ariaLabel: `Expert residency: Hot VRAM ${vPct}%, Warm RAM ${rPct}%, Cold NVMe ${sPct}%`,
    },
    counts: {
      vram: tiers.vram_hot_experts,
      ram: tiers.ram_warm_experts,
      ssd: tiers.ssd_cold_experts,
      total: tiers.total_experts,
    },
    bytes: {
      vram: formatBytesCompact(tiers.vram_bytes),
      ram: formatBytesCompact(tiers.ram_bytes),
      ssd: formatBytesCompact(tiers.ssd_bytes),
    },
    telemetry: {
      vramHitRate: formatRatePct(telemetry.vram_hit_rate),
      ramHitRate: formatRatePct(telemetry.ram_hit_rate),
      ssdHitRate: formatRatePct(telemetry.ssd_hit_rate),
      promotionsPerSec: `${telemetry.promotions_per_sec.toFixed(1)}/s`,
      promotions: telemetry.promotions,
      evictions: telemetry.evictions,
      bytesMoved: formatBytesCompact(telemetry.bytes_moved),
    },
    engram: {
      offloaded: eng.offloaded,
      badge: eng.offloaded ? 'Engram NVMe SSD Offload' : 'Engram Host Resident',
      tone: eng.offloaded ? 'accent' : 'muted',
      detail: engDetail,
    },
    fitCard: fc ? { rating: fc.rating, fits: fc.fits, bwLimited: Boolean(fc.bw_limited), headline: fc.headline, probeLine } : null,
    heteroGpus: [...data.hetero_gpus]
      .sort((a, b) => a.rank - b.rank)
      .map((g) => ({
        rank: g.rank,
        name: g.name,
        vram: formatBytesCompact(g.vram_bytes),
        headroom: formatBytesCompact(g.headroom_bytes),
        pcie: `${g.pcie_bw_gbps.toFixed(1)} GB/s`,
        experts: `${g.expert_count} (#${g.expert_start}–${g.expert_start + Math.max(0, g.expert_count - 1)})`,
        kv: formatBytesCompact(g.kv_bytes),
      })),
  }
}
