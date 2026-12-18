import assert from 'node:assert/strict'
import test from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  buildLiveHudModel,
  escapeHtml,
  formatBytesCompact,
  formatDurationMs,
  formatSpeedTps,
  formatSpeedupPct,
  normalizeQuantFormat,
  renderLiveHudHtml,
} from '../src/liveTelemetryHud.ts'

const GIB = 1024 ** 3

const FULL_FLAT = {
  model: 'Qwen3-32B-TFQ',
  quant_format: 'TFQ4',
  cache_restore_ms: 12.5,
  prefill_compute_ms: 62.5,
  queue_wait_ms: 25.0,
  cached_tokens: 12000,
  computed_tokens: 4000,
  vram_bytes: 18 * GIB,
  vram_budget_bytes: 24 * GIB,
  ram_bytes: 32 * GIB,
  ram_budget_bytes: 64 * GIB,
  nvme_bytes: 48 * GIB,
  nvme_budget_bytes: 128 * GIB,
  exactness_sealed: true,
  auto_tune_speedup_pct: 18.4,
  decode_tok_s: 142.3,
  spec_accept_ratio: 0.78,
}

const FULL_NATIVE_NESTED = {
  schema_version: 1,
  model: 'DeepSeek-V4.1',
  quant_format: 'FP8',
  ttft: {
    queue_wait_ns: 5_000_000,
    cache_restore_ns: 15_000_000,
    prefill_compute_ns: 80_000_000,
    first_decode_ns: 2_000_000,
    cached_tokens: 16384,
    computed_tokens: 4096,
    cache_hit_pct: 80.0,
  },
  residency: {
    vram_used_bytes: 20 * GIB,
    vram_cap_bytes: 24 * GIB,
    ram_used_bytes: 40 * GIB,
    ram_cap_bytes: 64 * GIB,
    nvme_used_bytes: 12 * GIB,
    nvme_cap_bytes: 256 * GIB,
  },
  decode: {
    tok_s: 96.4,
    spec_accept_ratio: 0.65,
  },
  exactness: {
    status: 'bit_exact_default',
    sealed: true,
    profile_prefix: null,
  },
  auto_tune: {
    speedup_ratio: 1.145,
    verified: true,
  },
}

test('full flat payload parses split TTFT, 3-tier usage/headroom, Bit-Exact seal, and Auto-tuned badge', () => {
  const hud = buildLiveHudModel(FULL_FLAT)
  assert.equal(hud.available, true)
  assert.equal(hud.modelLabel, 'Qwen3-32B-TFQ')
  assert.equal(hud.quantLabel, 'TFQ')
  assert.equal(hud.ttft.available, true)
  assert.equal(hud.ttft.totalMs, 100)
  assert.equal(hud.ttft.cacheRestorePct, 12.5)
  assert.equal(hud.ttft.prefillComputePct, 62.5)
  assert.equal(hud.ttft.queueWaitPct, 25)
  assert.equal(hud.ttft.dominantPhase, 'prefill_compute')
  assert.equal(hud.ttft.cacheHitPct, 75)
  assert.equal(hud.residency.available, true)
  const [vram, ram, nvme] = hud.residency.tiers
  assert.equal(vram.usagePct, 75)
  assert.equal(vram.headroomPct, 25)
  assert.equal(vram.headroomBytes, 6 * GIB)
  assert.equal(vram.pressure, 'ok')
  assert.equal(ram.usagePct, 50)
  assert.equal(ram.headroomBytes, 32 * GIB)
  assert.equal(nvme.usagePct, 37.5)
  assert.equal(nvme.headroomBytes, 80 * GIB)
  assert.equal(hud.exactness.sealed, true)
  assert.equal(hud.exactness.bitExact, true)
  assert.equal(hud.exactness.sealLabel, 'Bit-Exact')
  assert.equal(hud.exactness.showAutoTuneBadge, true)
  assert.equal(hud.exactness.autoTuneLabel, 'Auto-tuned +18.4%')
  assert.equal(hud.exactness.autoTuneRefused, false)
  assert.equal(hud.decode.available, true)
  assert.equal(hud.decode.label, '142 tok/s')
  assert.equal(hud.decode.specAcceptPct, '78% spec')
})

test('native nested tier_hud payload converts nanoseconds, cap bytes, and speedup_ratio cleanly', () => {
  const hud = buildLiveHudModel(FULL_NATIVE_NESTED)
  assert.equal(hud.available, true)
  assert.equal(hud.ttft.cacheRestoreMs, 15)
  assert.equal(hud.ttft.prefillComputeMs, 80)
  assert.equal(hud.ttft.queueWaitMs, 5)
  assert.equal(hud.ttft.firstDecodeMs, 2)
  assert.equal(hud.ttft.totalMs, 102)
  assert.equal(hud.ttft.cacheRestorePct + hud.ttft.prefillComputePct + hud.ttft.queueWaitPct, 100)
  assert.equal(hud.residency.tiers[0].pressure, 'tight')
  assert.equal(hud.exactness.sealed, true)
  assert.equal(hud.exactness.showAutoTuneBadge, true)
  assert.equal(hud.exactness.autoTuneLabel, 'Auto-tuned +14.5%')
  assert.equal(hud.decode.label, '96.4 tok/s')
})

test('partial and legacy payloads degrade gracefully without UI errors', () => {
  for (const legacy of [null, undefined, {}, { status: 'ok' }, 'bad', 42, []]) {
    const hud = buildLiveHudModel(legacy)
    assert.equal(hud.available, false)
    assert.equal(hud.ttft.available, false)
    assert.equal(hud.residency.available, false)
    assert.equal(hud.exactness.showAutoTuneBadge, false)
    assert.match(hud.fallbackNote, /not reported/i)
    const html = renderLiveHudHtml(legacy)
    assert.match(html, /live-hud-idle/)
    assert.doesNotMatch(html, /Auto-tuned/)
  }

  const ttftOnly = buildLiveHudModel({ cache_restore_ms: 4, prefill_compute_ms: 16, queue_wait_ms: 0 })
  assert.equal(ttftOnly.available, true)
  assert.equal(ttftOnly.ttft.available, true)
  assert.equal(ttftOnly.residency.available, false)
  assert.equal(ttftOnly.exactness.available, false)

  const bytesWithoutBudgets = buildLiveHudModel({ vram_bytes: 8 * GIB })
  assert.equal(bytesWithoutBudgets.available, true)
  assert.equal(bytesWithoutBudgets.residency.available, true)
  assert.equal(bytesWithoutBudgets.residency.tiers[0].hasBudget, false)
  assert.equal(bytesWithoutBudgets.residency.tiers[0].usedLabel, '8.0 GiB')
  assert.equal(bytesWithoutBudgets.residency.tiers[0].headroomLabel, 'no budget')
})

test('unsealed auto-tune refusal is strictly fail-closed across every invalid or missing seal shape', () => {
  const cases = [
    { ...FULL_FLAT, exactness_sealed: false },
    { cache_restore_ms: 10, prefill_compute_ms: 20, queue_wait_ms: 5, auto_tune_speedup_pct: 25.0 },
    { ...FULL_FLAT, exactness_sealed: 'true' },
    { ...FULL_FLAT, exactness_sealed: 1 },
    { ...FULL_FLAT, exactness_sealed: null },
    { ...FULL_FLAT, exactness_sealed: {} },
    { ...FULL_FLAT, exactness: { status: 'opt_in_guarded', profile_prefix: 'DEADBEEF' }, exactness_sealed: true },
    { exactness: { status: 'bit_exact_default' }, auto_tune_speedup_pct: 19.2 },
    { ...FULL_FLAT, exactness: { status: 'bit_exact_default', sealed: false } },
    { ...FULL_FLAT, exactness: { status: 'failed', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'mismatch', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'error', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'invalid', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'drift', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'poisoned', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'rejected', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 'unknown_future_state', sealed: true }, exactness_sealed: true },
    { ...FULL_FLAT, exactness: { status: 42, sealed: true }, exactness_sealed: true },
    { exactness_sealed: true, exactness: { status: null }, auto_tune: { speedup_pct: 10, verified: true } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: false } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: 'false' } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: 'true' } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: 0 } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: 1 } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: null } },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune: { speedup_pct: 18.4, verified: {} } },
    { ...FULL_FLAT, exactness_sealed: true, verified: 'false' },
    { ...FULL_FLAT, exactness_sealed: true, verified: 0 },
    { ...FULL_FLAT, exactness_sealed: true, verified: null },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune_verified: 'true' },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune_speedup_pct: 0 },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune_speedup_pct: -12.5 },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune_speedup_pct: Number.NaN },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune_speedup_pct: Number.POSITIVE_INFINITY },
    { ...FULL_FLAT, exactness_sealed: true, auto_tune_speedup_pct: undefined, auto_tune: { speedup_ratio: 1e308, verified: true } },
  ]
  for (const payload of cases) {
    const hud = buildLiveHudModel(payload)
    assert.equal(hud.exactness.showAutoTuneBadge, false)
    assert.equal(hud.exactness.autoTuneLabel, null)
    if (
      payload.exactness &&
      typeof payload.exactness === 'object' &&
      'status' in payload.exactness &&
      payload.exactness.status !== 'bit_exact_default'
    ) {
      assert.equal(hud.exactness.sealed, false)
      assert.equal(hud.exactness.bitExact, false)
      assert.notEqual(hud.exactness.sealLabel, 'Bit-Exact')
    }
    const html = renderLiveHudHtml(payload)
    assert.doesNotMatch(html, /Auto-tuned/)
    assert.doesNotMatch(html, /data-auto-tune-badge/)
  }

  const guarded = buildLiveHudModel({
    exactness: { status: 'opt_in_guarded', profile_prefix: 'A1B2C3D4' },
    auto_tune_speedup_pct: 16.0,
  })
  assert.equal(guarded.exactness.sealed, false)
  assert.equal(guarded.exactness.profilePrefix, 'a1b2c3d4')
  assert.equal(guarded.exactness.sealLabel, 'Opt-in a1b2c3d4')
  assert.equal(guarded.exactness.autoTuneRefused, true)
})

test('zero, NaN, Infinity, negative, and over-budget values clamp cleanly without NaN', () => {
  const allZero = buildLiveHudModel({
    cache_restore_ms: 0,
    prefill_compute_ms: 0,
    queue_wait_ms: 0,
    vram_bytes: 0,
    vram_budget_bytes: 0,
  })
  assert.equal(allZero.ttft.available, true)
  assert.equal(allZero.ttft.totalMs, 0)
  assert.equal(allZero.ttft.cacheRestorePct, 0)
  assert.equal(allZero.ttft.prefillComputePct, 0)
  assert.equal(allZero.ttft.queueWaitPct, 0)
  assert.equal(allZero.ttft.dominantPhase, 'none')
  assert.equal(allZero.residency.tiers[0].usagePct, 0)
  assert.equal(allZero.residency.tiers[0].headroomPct, 0)

  const hostile = buildLiveHudModel({
    cache_restore_ms: -42,
    prefill_compute_ms: Number.NaN,
    queue_wait_ms: Number.POSITIVE_INFINITY,
    first_decode_ms: Number.NEGATIVE_INFINITY,
    vram_bytes: 30 * GIB,
    vram_budget_bytes: 24 * GIB,
    ram_bytes: -500,
    ram_budget_bytes: Number.NaN,
    nvme_bytes: Number.POSITIVE_INFINITY,
    nvme_budget_bytes: -10,
    decode_tok_s: -99,
  })
  assert.equal(hostile.ttft.cacheRestoreMs, 0)
  assert.equal(hostile.ttft.prefillComputeMs, 0)
  assert.equal(hostile.ttft.queueWaitMs, 0)
  assert.equal(hostile.ttft.totalMs, 0)
  assert.equal(hostile.residency.tiers[0].overBudget, true)
  assert.equal(hostile.residency.tiers[0].usagePct, 100)
  assert.equal(hostile.residency.tiers[0].headroomBytes, 0)
  assert.equal(hostile.residency.tiers[0].pressure, 'critical')
  assert.equal(hostile.residency.tiers[1].usedBytes, 0)
  assert.equal(hostile.residency.tiers[2].usedBytes, 0)
  assert.equal(hostile.decode.tokPerSec, 0)
  assert.doesNotMatch(renderLiveHudHtml(hostile), /NaN|Infinity/)

  const hugeFinite = buildLiveHudModel({
    cache_restore_ms: 1e308,
    prefill_compute_ms: 1e308,
    queue_wait_ms: 1e308,
    first_decode_ms: 1e308,
    exactness_sealed: true,
    auto_tune: { speedup_ratio: 1e308, verified: true },
  })
  assert.equal(Number.isFinite(hugeFinite.ttft.totalMs), true)
  assert.equal(
    Math.round((hugeFinite.ttft.cacheRestorePct + hugeFinite.ttft.prefillComputePct + hugeFinite.ttft.queueWaitPct) * 10) / 10,
    100,
  )
  assert.equal(hugeFinite.exactness.showAutoTuneBadge, false)
  assert.doesNotMatch(renderLiveHudHtml(hugeFinite), /NaN|Infinity/)

  const overBudgetOverflow = buildLiveHudModel({ vram_bytes: 1e308, vram_budget_bytes: 1 })
  assert.equal(overBudgetOverflow.residency.available, true)
  assert.equal(overBudgetOverflow.residency.tiers[0].overBudget, true)
  assert.equal(overBudgetOverflow.residency.tiers[0].usagePct, 100)
  assert.equal(overBudgetOverflow.residency.tiers[0].headroomPct, 0)
  assert.equal(overBudgetOverflow.residency.tiers[0].headroomBytes, 0)
  assert.equal(overBudgetOverflow.residency.tiers[0].pressure, 'critical')
  assert.doesNotMatch(renderLiveHudHtml(overBudgetOverflow), /NaN|Infinity/)
})

test('numbered TFQ and TFP quant variants normalize to public TFQ', () => {
  for (const variant of ['TFQ3', 'TFQ4', 'TFQ5', 'TFQ6', 'TFP6', 'tfq4', 'tfp6-mlx']) {
    assert.equal(normalizeQuantFormat(variant), 'TFQ')
    const hud = buildLiveHudModel({ ...FULL_FLAT, quant_format: variant })
    assert.equal(hud.quantLabel, 'TFQ')
    const html = renderLiveHudHtml({ ...FULL_FLAT, quant_format: variant })
    assert.ok(html.includes('>TFQ<'))
    assert.doesNotMatch(html, new RegExp(`>${variant}<`, 'i'))
  }
  assert.equal(normalizeQuantFormat('FP8'), 'FP8')
  assert.equal(normalizeQuantFormat('BF16'), 'BF16')
  assert.equal(normalizeQuantFormat('TFQ'), 'TFQ')
})

test('HTML renderer escapes XSS payloads and rejects invalid profile prefixes', () => {
  const xssPayload = {
    ...FULL_FLAT,
    model: '<script>alert("xss")</script>',
    quant_format: '"><img src=x onerror=alert(1)>',
    exactness: {
      status: 'opt_in_guarded',
      profile_prefix: '<svg/onload=alert(1)>',
    },
    exactness_sealed: false,
  }
  const html = renderLiveHudHtml(xssPayload)
  assert.doesNotMatch(html, /<script\b/i)
  assert.doesNotMatch(html, /<img\b/i)
  assert.doesNotMatch(html, /<svg\b/i)
  assert.doesNotMatch(html, /<[^>]*\bon(?:error|load)\s*=/i)
  assert.ok(html.includes('&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;'))
  assert.ok(html.includes('&quot;&gt;&lt;img src=x onerror=alert(1)&gt;'))
  assert.ok(html.includes('Opt-in Guarded'))
  assert.doesNotMatch(html, /Auto-tuned/)
  assert.equal(escapeHtml(`'&"<>"`), '&#39;&amp;&quot;&lt;&gt;&quot;')

  const sealedHtml = renderLiveHudHtml(FULL_FLAT)
  assert.ok(sealedHtml.includes('data-exactness-sealed="true"'))
  assert.ok(sealedHtml.includes('data-auto-tune-badge="true"'))
  assert.ok(sealedHtml.includes('Auto-tuned +18.4%'))
  assert.ok(sealedHtml.includes('Bit-Exact'))
  assert.ok(sealedHtml.includes('Cache Restore'))
  assert.ok(sealedHtml.includes('Prefill Compute'))
  assert.ok(sealedHtml.includes('Queue Wait'))
  assert.ok(sealedHtml.includes('VRAM'))
  assert.ok(sealedHtml.includes('Host RAM'))
  assert.ok(sealedHtml.includes('NVMe'))
})

test('format helpers handle edge cases consistently', () => {
  assert.equal(formatDurationMs(0), '0.0 ms')
  assert.equal(formatDurationMs(42.34), '42.3 ms')
  assert.equal(formatDurationMs(245.6), '246 ms')
  assert.equal(formatDurationMs(1520), '1.52 s')
  assert.equal(formatBytesCompact(0), '0 B')
  assert.equal(formatBytesCompact(4096), '4 KiB')
  assert.equal(formatBytesCompact(256 * 1024 ** 2), '256.0 MiB')
  assert.equal(formatBytesCompact(24 * GIB), '24.0 GiB')
  assert.equal(formatSpeedTps(142.3), '142 tok/s')
  assert.equal(formatSpeedTps(38.46), '38.5 tok/s')
  assert.equal(formatSpeedTps(Number.NaN), '—')
  assert.equal(formatSpeedupPct(12.34), 'Auto-tuned +12.3%')
})

test('React LiveTelemetryHud and Monitor SSR render safely with full, unsealed, XSS, and legacy payloads', async () => {
  const server = await createServer({ server: { middlewareMode: true, watch: null }, appType: 'custom' })
  try {
    const LiveTelemetryHud = (await server.ssrLoadModule('/src/screens/LiveTelemetryHud.tsx')).default
    const Monitor = (await server.ssrLoadModule('/src/screens/Monitor.tsx')).default

    const fullMarkup = renderToStaticMarkup(React.createElement(LiveTelemetryHud, { telemetry: FULL_FLAT }))
    assert.ok(fullMarkup.includes('Bit-Exact'))
    assert.ok(fullMarkup.includes('Auto-tuned +18.4%'))
    assert.ok(fullMarkup.includes('142 tok/s'))
    assert.ok(fullMarkup.includes('Cache Restore'))
    assert.ok(fullMarkup.includes('Prefill Compute'))
    assert.ok(fullMarkup.includes('Queue Wait'))
    assert.ok(fullMarkup.includes('Host RAM'))

    const unsealedMarkup = renderToStaticMarkup(
      React.createElement(LiveTelemetryHud, {
        telemetry: { ...FULL_FLAT, exactness_sealed: false, model: '<script>boom()</script>' },
      }),
    )
    assert.doesNotMatch(unsealedMarkup, /Auto-tuned/)
    assert.doesNotMatch(unsealedMarkup, /<script>/)
    assert.ok(unsealedMarkup.includes('&lt;script&gt;boom()&lt;/script&gt;'))

    const noop = () => {}
    const monLegacy = renderToStaticMarkup(
      React.createElement(Monitor, {
        engine: { status: 'running', model: 'Legacy-7B', decode_tps: 55.2 },
        machine: null,
        settings: null,
        toast: noop,
        refreshEngine: noop,
        decodeHistory: [],
      }),
    )
    assert.ok(monLegacy.includes('Live Inference Telemetry'))
    assert.ok(monLegacy.includes('55.2 tok/s'))
    assert.doesNotMatch(monLegacy, /Auto-tuned/)

    const monFull = renderToStaticMarkup(
      React.createElement(Monitor, {
        engine: { status: 'running', model: 'Qwen3-32B-TFQ', decode_tps: 142.3, live_hud: FULL_FLAT },
        machine: null,
        settings: null,
        toast: noop,
        refreshEngine: noop,
        decodeHistory: [],
      }),
    )
    assert.ok(monFull.includes('Auto-tuned +18.4%'))
    assert.ok(monFull.includes('Split TTFT'))
    assert.ok(monFull.includes('3-Tier Memory Residency'))
  } finally {
    await server.close()
  }
})
