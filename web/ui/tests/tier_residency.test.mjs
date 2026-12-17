import test from 'node:test'
import assert from 'node:assert/strict'
import {
  buildFitHeadline,
  buildTierHudModel,
  formatBytesCompact,
  formatContextLabel,
  formatRatePct,
  normalizeTierResidency,
} from '../src/tierResidency.ts'

const SAMPLE = {
  schema: 1,
  active: true,
  model: 'DeepSeek-V4.1-TFQ',
  context_tokens: 131072,
  tiers: {
    vram_hot_pct: 28,
    ram_warm_pct: 52,
    ssd_cold_pct: 20,
    vram_hot_experts: 72,
    ram_warm_experts: 133,
    ssd_cold_experts: 51,
    total_experts: 256,
    vram_bytes: 24 * 1024 ** 3,
    ram_bytes: 44 * 1024 ** 3,
    ssd_bytes: 17 * 1024 ** 3,
  },
  telemetry: {
    vram_hits: 800,
    ram_hits: 150,
    ssd_hits: 50,
    promotions: 42,
    evictions: 38,
    bytes_moved: 512 * 1024 ** 2,
    promotions_per_sec: 4.2,
    vram_hit_rate: 0.8,
    ram_hit_rate: 0.15,
    ssd_hit_rate: 0.05,
  },
  engram_ssd: {
    offloaded: true,
    table_bytes: 16 * 1024 ** 3,
    headroom_bytes: 6 * 1024 ** 3,
    threshold_bytes: 24 * 1024 ** 3,
    page_bytes: 16384,
    direct_io: true,
    lookups: 1200,
    bytes_read: 20 * 1024 ** 2,
    reason: 'host_headroom_below_resident_threshold',
  },
  hw_probe: {
    ram_bw_gbps: 68.4,
    nvme_bw_gbps: 6.2,
    probe_bytes: 4 * 1024 ** 2,
    probed: true,
    nvme_direct_io: true,
    timed_out: false,
  },
  fit_card: {
    rating: 'M',
    fits: true,
    bw_limited: false,
    est_cold_slab_ms: 161.2,
    headline: '',
    summary: '24 GB GPU + 64 GB RAM',
    gpu_gb: 24,
    ram_gb: 64,
    context_tokens: 131072,
    vram_hot_pct: 28,
    ram_warm_pct: 52,
    ssd_cold_pct: 20,
  },
  hetero_gpus: [
    {
      rank: 1,
      device_index: 2,
      name: 'RTX 4090',
      vram_bytes: 24 * 1024 ** 3,
      headroom_bytes: 2 * 1024 ** 3,
      pcie_bw_gbps: 31.5,
      expert_slots: 48,
      expert_start: 48,
      expert_count: 24,
      layer_start: 32,
      layer_count: 32,
      kv_bytes: 4 * 1024 ** 3,
    },
    {
      rank: 0,
      device_index: 0,
      name: 'RTX 5090',
      vram_bytes: 32 * 1024 ** 3,
      headroom_bytes: 2 * 1024 ** 3,
      pcie_bw_gbps: 63.0,
      expert_slots: 70,
      expert_start: 0,
      expert_count: 48,
      layer_start: 0,
      layer_count: 32,
      kv_bytes: 6 * 1024 ** 3,
    },
  ],
}

test('buildTierHudModel renders active 3-tier split, telemetry, Engram badge, and sorted hetero GPUs', () => {
  const hud = buildTierHudModel(SAMPLE)
  assert.equal(hud.active, true)
  assert.equal(hud.bar.vramPct, 28)
  assert.equal(hud.bar.ramPct, 52)
  assert.equal(hud.bar.ssdPct, 20)
  assert.equal(hud.telemetry.vramHitRate, '80.0%')
  assert.equal(hud.telemetry.ramHitRate, '15.0%')
  assert.equal(hud.telemetry.ssdHitRate, '5.0%')
  assert.equal(hud.telemetry.promotionsPerSec, '4.2/s')
  assert.equal(hud.telemetry.bytesMoved, '512.0 MiB')
  assert.equal(hud.engram.offloaded, true)
  assert.equal(hud.engram.badge, 'Engram NVMe SSD Offload')
  assert.equal(hud.engram.tone, 'accent')
  assert.match(hud.engram.detail, /16\.0 GiB on NVMe \(Direct IO\)/)
  assert.equal(hud.fitCard?.rating, 'M')
  assert.equal(hud.fitCard?.bwLimited, false)
  assert.match(hud.fitCard?.probeLine ?? '', /Direct IO/)
  assert.equal(
    hud.fitCard?.headline,
    'Fits 24 GB GPU + 64 GB RAM at 128K ctx — Hot VRAM: 28% experts, Warm RAM: 52%, Cold NVMe: 20%',
  )
  assert.equal(hud.heteroGpus.length, 2)
  assert.equal(hud.heteroGpus[0].rank, 0)
  assert.equal(hud.heteroGpus[0].name, 'RTX 5090')
  assert.equal(hud.heteroGpus[1].rank, 1)
  assert.equal(hud.heteroGpus[1].name, 'RTX 4090')
})

test('buildTierHudModel surfaces timed-out probe fallback and bw_limited indicator', () => {
  const raw = structuredClone(SAMPLE)
  raw.hw_probe.timed_out = true
  raw.hw_probe.probed = false
  raw.fit_card.bw_limited = true
  const hud = buildTierHudModel(raw)
  assert.equal(hud.fitCard?.bwLimited, true)
  assert.match(hud.fitCard?.probeLine ?? '', /Probe budget reached/)
})

test('buildTierHudModel falls back gracefully when tiering is absent or inactive', () => {
  for (const input of [null, undefined, {}, { active: false }, { active: true }]) {
    const hud = buildTierHudModel(input)
    assert.equal(hud.active, false)
    assert.match(hud.fallbackNote, /inactive/i)
    assert.equal(hud.fitCard, null)
    assert.equal(hud.heteroGpus.length, 0)
  }
})

test('normalizeTierResidency sanitizes non-finite telemetry and derives rates from hit counts', () => {
  const raw = structuredClone(SAMPLE)
  raw.telemetry.vram_hit_rate = Number.NaN
  raw.telemetry.promotions_per_sec = Number.POSITIVE_INFINITY
  raw.engram_ssd.offloaded = false
  const norm = normalizeTierResidency(raw)
  assert.ok(norm)
  assert.equal(norm.telemetry.vram_hit_rate, 0.8)
  assert.equal(norm.telemetry.promotions_per_sec, 0)
  const hud = buildTierHudModel(raw)
  assert.equal(hud.engram.badge, 'Engram Host Resident')
  assert.equal(hud.engram.tone, 'muted')
})

test('formatters match native fit card conventions', () => {
  assert.equal(formatContextLabel(131072), '128K')
  assert.equal(formatContextLabel(1048576), '1M')
  assert.equal(formatContextLabel(10000), '10000')
  assert.equal(formatBytesCompact(2 * 1024 ** 3), '2.0 GiB')
  assert.equal(formatBytesCompact(512 * 1024 ** 2), '512.0 MiB')
  assert.equal(formatRatePct(0.801), '80.1%')
  assert.equal(formatRatePct(Number.NaN), '—')
  assert.equal(
    buildFitHeadline({
      fits: false, gpu_gb: 8, ram_gb: 16, context_tokens: 32768,
      vram_hot_pct: 0, ram_warm_pct: 10, ssd_cold_pct: 90,
    }),
    'Exceeds 8 GB GPU + 16 GB RAM at 32K ctx — Hot VRAM: 0% experts, Warm RAM: 10%, Cold NVMe: 90%',
  )
})
