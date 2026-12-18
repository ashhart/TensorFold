import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  buildServingTelemetryModel,
  escapeHtml,
  formatBytesBrief,
  formatCompactCount,
  formatQueueCount,
  formatRatioPct,
  formatTokPerRound,
  parsePrometheusMetricsText,
  renderServingTelemetryHtml,
} from '../src/servingTelemetryHud.ts'

const FULL_PROMETHEUS = [
  '# HELP tensorfold:requests_prefilling Requests prefilling.',
  '# TYPE tensorfold:requests_prefilling gauge',
  'tensorfold:requests_prefilling 2',
  '# HELP tensorfold:requests_decoding Requests decoding.',
  '# TYPE tensorfold:requests_decoding gauge',
  'tensorfold:requests_decoding 6',
  'tensorfold:requests_running 8',
  'tensorfold:requests_waiting 2',
  'tensorfold:generation_tokens_total 680',
  'tensorfold:decode_rounds_total 200',
  'tensorfold:mtp_drafted_total 600',
  'tensorfold:mtp_accepted_total 480',
  'tensorfold:prompt_tokens_total 16000',
  'tensorfold:prompt_tokens_cached_total 12000',
  'tensorfold:prompt_cache_states 4',
  'tensorfold:prompt_cache_bytes 536870912',
  'tensorfold:prompt_cache_budget_bytes 4294967296',
].join('\n') + '\n'

const FULL_STATUS_JSON = {
  model: 'Qwen3-32B-TFQ',
  speculative: {
    tokens_per_round: 3.4,
    acceptance_ratio: 0.8,
    accepted_tokens: 480,
    drafted_tokens: 600,
    decode_rounds: 200,
  },
  prefix_cache: {
    hit_ratio: 0.75,
    cached_tokens: 12000,
    prompt_tokens: 16000,
    retained_states: 4,
    retained_bytes: 512 * 1024 ** 2,
    budget_bytes: 4 * 1024 ** 3,
  },
  phase_queue: {
    requests_prefilling: 2,
    requests_decoding: 6,
    requests_waiting: 2,
    requests_running: 8,
  },
}

test('normal Prometheus /metrics text parses spec tok/round, prefix-cache hit %, and per-phase queue', () => {
  const hud = buildServingTelemetryModel(FULL_PROMETHEUS)
  assert.equal(hud.available, true)
  assert.equal(hud.speculative.available, true)
  assert.equal(hud.speculative.tokensPerRound, 3.4)
  assert.equal(hud.speculative.acceptedPerRound, 2.4)
  assert.equal(hud.speculative.acceptanceRatio, 0.8)
  assert.equal(hud.speculative.tokensPerRoundLabel, '3.40 tok/round')
  assert.equal(hud.speculative.acceptanceLabel, '80.0%')
  assert.equal(hud.speculative.barPct, 80)
  assert.equal(hud.speculative.tone, 'good')

  assert.equal(hud.prefixCache.available, true)
  assert.equal(hud.prefixCache.hitRatio, 0.75)
  assert.equal(hud.prefixCache.hitLabel, '75.0%')
  assert.equal(hud.prefixCache.barPct, 75)
  assert.equal(hud.prefixCache.retainedStates, 4)
  assert.equal(hud.prefixCache.tone, 'good')

  assert.equal(hud.phaseQueue.available, true)
  assert.equal(hud.phaseQueue.prefilling, 2)
  assert.equal(hud.phaseQueue.decoding, 6)
  assert.equal(hud.phaseQueue.waiting, 2)
  assert.equal(hud.phaseQueue.activeTotal, 8)
  assert.equal(hud.phaseQueue.prefillingPct, 20)
  assert.equal(hud.phaseQueue.decodingPct, 60)
  assert.equal(hud.phaseQueue.waitingPct, 20)
  assert.equal(hud.phaseQueue.headlineLabel, '2 prefill · 6 decode')
  assert.equal(hud.phaseQueue.stateLabel, 'Decoding')
})

test('scheduler_tokens_total labelled series and /status nested JSON parse cleanly', () => {
  const labelled = [
    'tensorfold:scheduler_tokens_total{mode="prefill_cache"} 9000',
    'tensorfold:scheduler_tokens_total{mode="prefill_compute"} 3000',
    'requests_prefilling 4',
    'requests_decoding 1',
    'mtp_accepted_total 150',
    'mtp_drafted_total 200',
    'decode_rounds_total 50',
  ].join('\n')
  const hud = buildServingTelemetryModel(labelled)
  assert.equal(hud.prefixCache.hitRatio, 0.75)
  assert.equal(hud.prefixCache.hitLabel, '75.0%')
  assert.equal(hud.speculative.tokensPerRound, 4)
  assert.equal(hud.speculative.tokensPerRoundLabel, '4.00 tok/round')
  assert.equal(hud.phaseQueue.stateLabel, 'Prefill-heavy')
  assert.equal(hud.phaseQueue.stateTone, 'accent')

  const fromJson = buildServingTelemetryModel(FULL_STATUS_JSON)
  assert.equal(fromJson.modelLabel, 'Qwen3-32B-TFQ')
  assert.equal(fromJson.speculative.tokensPerRoundLabel, '3.40 tok/round')
  assert.equal(fromJson.prefixCache.hitLabel, '75.0%')
  assert.equal(fromJson.phaseQueue.headlineLabel, '2 prefill · 6 decode')
})

test('zero-division and all-zero startup counters render em-dash without NaN or Infinity', () => {
  const zeroPayload = {
    generation_tokens_total: 0,
    decode_rounds_total: 0,
    mtp_drafted_total: 0,
    mtp_accepted_total: 0,
    prompt_tokens_total: 0,
    prompt_tokens_cached_total: 0,
    requests_prefilling: 0,
    requests_decoding: 0,
    requests_waiting: 0,
  }
  const hud = buildServingTelemetryModel(zeroPayload)
  assert.equal(hud.available, true)
  assert.equal(hud.speculative.tokensPerRound, null)
  assert.equal(hud.speculative.tokensPerRoundLabel, '—')
  assert.equal(hud.speculative.acceptanceRatio, null)
  assert.equal(hud.speculative.acceptanceLabel, '—')
  assert.equal(hud.speculative.barPct, 0)
  assert.equal(hud.prefixCache.hitRatio, null)
  assert.equal(hud.prefixCache.hitLabel, '—')
  assert.equal(hud.prefixCache.barPct, 0)
  assert.equal(hud.phaseQueue.prefilling, 0)
  assert.equal(hud.phaseQueue.decoding, 0)
  assert.equal(hud.phaseQueue.prefillingPct, 0)
  assert.equal(hud.phaseQueue.decodingPct, 0)
  assert.equal(hud.phaseQueue.waitingPct, 0)
  assert.equal(hud.phaseQueue.stateLabel, 'Idle')

  const html = renderServingTelemetryHtml(zeroPayload)
  assert.doesNotMatch(html, /NaN|Infinity/)
  assert.ok(html.includes('—'))
})

test('missing, null, and legacy payloads degrade gracefully without errors', () => {
  for (const empty of [null, undefined, '', {}, { status: 'ok' }, 123, [], { serving_telemetry: null }]) {
    const hud = buildServingTelemetryModel(empty)
    assert.equal(hud.available, false)
    assert.equal(hud.speculative.tokensPerRoundLabel, '—')
    assert.equal(hud.prefixCache.hitLabel, '—')
    assert.equal(hud.phaseQueue.headlineLabel, '—')
    const html = renderServingTelemetryHtml(empty)
    assert.match(html, /serving-hud-idle/)
    assert.match(html, /Unavailable/)
  }

  const partial = buildServingTelemetryModel({ requests_prefilling: 3, requests_decoding: null })
  assert.equal(partial.available, true)
  assert.equal(partial.phaseQueue.prefilling, 3)
  assert.equal(partial.phaseQueue.decoding, null)
  assert.equal(partial.phaseQueue.headlineLabel, '3 prefill · — decode')
  assert.equal(partial.speculative.tokensPerRoundLabel, '—')
  assert.equal(partial.prefixCache.hitLabel, '—')
})

test('non-finite, negative, huge, fractional, and inconsistent inputs fail closed to null and em-dash', () => {
  const badValues = [
    Number.NaN,
    Number.POSITIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
    -1,
    -0.5,
    1e308,
    Number.MAX_VALUE,
    true,
    false,
    '7',
    {},
    [],
  ]
  for (const bad of badValues) {
    const hud = buildServingTelemetryModel({
      spec_tokens_per_round: bad,
      spec_accept_ratio: bad,
      prefix_cache_hit_ratio: bad,
      requests_prefilling: bad,
      requests_decoding: 5,
    })
    assert.equal(hud.speculative.tokensPerRound, null)
    assert.equal(hud.speculative.tokensPerRoundLabel, '—')
    assert.equal(hud.speculative.acceptanceRatio, null)
    assert.equal(hud.speculative.acceptanceLabel, '—')
    assert.equal(hud.prefixCache.hitRatio, null)
    assert.equal(hud.prefixCache.hitLabel, '—')
    assert.equal(hud.phaseQueue.prefilling, null)
    assert.equal(hud.phaseQueue.prefillingLabel, '—')
    assert.equal(hud.phaseQueue.decoding, 5)
    assert.equal(hud.phaseQueue.headlineLabel, '— prefill · 5 decode')
    const html = renderServingTelemetryHtml({
      spec_tokens_per_round: bad,
      prefix_cache_hit_ratio: bad,
      requests_prefilling: bad,
      requests_decoding: 5,
    })
    assert.doesNotMatch(html, /NaN|Infinity/)
  }

  const outOfBounds = buildServingTelemetryModel({
    spec_tokens_per_round: 2048,
    spec_accept_ratio: 1.25,
    prefix_cache_hit_pct: 125,
    requests_prefilling: 2_000_000_000,
    requests_decoding: 2.5,
  })
  assert.equal(outOfBounds.speculative.tokensPerRound, null)
  assert.equal(outOfBounds.speculative.acceptanceRatio, null)
  assert.equal(outOfBounds.prefixCache.hitRatio, null)
  assert.equal(outOfBounds.phaseQueue.prefilling, null)
  assert.equal(outOfBounds.phaseQueue.decoding, null)

  const skewed = buildServingTelemetryModel({
    mtp_accepted_total: 500,
    mtp_drafted_total: 300,
    prompt_tokens_cached_total: 5000,
    prompt_tokens_total: 2000,
    generation_tokens_total: 50000,
    decode_rounds_total: 1,
  })
  assert.equal(skewed.speculative.acceptanceRatio, null)
  assert.equal(skewed.speculative.tokensPerRound, null)
  assert.equal(skewed.prefixCache.hitRatio, null)

  const corruptProm = [
    'tensorfold:requests_prefilling NaN',
    'tensorfold:requests_decoding 4',
    'tensorfold:requests_waiting -2',
    'tensorfold:mtp_drafted_total +Inf',
    'tensorfold:mtp_accepted_total 10',
  ].join('\n')
  const parsedProm = parsePrometheusMetricsText(corruptProm)
  assert.equal(typeof parsedProm.requests_prefilling, 'symbol')
  const promHud = buildServingTelemetryModel(corruptProm)
  assert.equal(promHud.phaseQueue.prefilling, null)
  assert.equal(promHud.phaseQueue.decoding, 4)
  assert.equal(promHud.phaseQueue.waiting, null)
  assert.equal(promHud.speculative.acceptanceRatio, null)
})

test('formatting helpers handle normal, compact, boundary, and hostile inputs consistently', () => {
  assert.equal(formatTokPerRound(3.4), '3.40 tok/round')
  assert.equal(formatTokPerRound(0), '0.00 tok/round')
  assert.equal(formatTokPerRound(-1), '—')
  assert.equal(formatTokPerRound(Number.NaN), '—')
  assert.equal(formatTokPerRound(2000), '—')
  assert.equal(formatTokPerRound(null), '—')

  assert.equal(formatRatioPct(0.752), '75.2%')
  assert.equal(formatRatioPct(0), '0.0%')
  assert.equal(formatRatioPct(1), '100.0%')
  assert.equal(formatRatioPct(1.1), '—')
  assert.equal(formatRatioPct(-0.1), '—')
  assert.equal(formatRatioPct(Number.POSITIVE_INFINITY), '—')

  assert.equal(formatCompactCount(0), '0')
  assert.equal(formatCompactCount(480), '480')
  assert.equal(formatCompactCount(16_000), '16.0k')
  assert.equal(formatCompactCount(2_500_000), '2.5M')
  assert.equal(formatCompactCount(3_000_000_000), '3.0B')
  assert.equal(formatCompactCount(-5), '—')
  assert.equal(formatCompactCount(1e30), '—')

  assert.equal(formatQueueCount(0), '0')
  assert.equal(formatQueueCount(42), '42')
  assert.equal(formatQueueCount(15_000), '15.0k')
  assert.equal(formatQueueCount(2_000_000), '2.0M')
  assert.equal(formatQueueCount(1.5), '—')
  assert.equal(formatQueueCount(2_000_000_000), '—')

  assert.equal(formatBytesBrief(512), '512 B')
  assert.equal(formatBytesBrief(4096), '4 KiB')
  assert.equal(formatBytesBrief(512 * 1024 ** 2), '512.0 MiB')
  assert.equal(formatBytesBrief(4 * 1024 ** 3), '4.0 GiB')
  assert.equal(formatBytesBrief(-1), '—')
})

test('HTML renderer escapes XSS payloads, caps long labels, and ships zero external CDN links', () => {
  const longModel = `<script>alert("x")</script>${'A'.repeat(240)}`
  const html = renderServingTelemetryHtml({ ...FULL_STATUS_JSON, model: longModel })
  assert.doesNotMatch(html, /<script\b/i)
  assert.doesNotMatch(html, /https?:\/\//i)
  assert.ok(html.includes('&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;'))
  assert.equal(escapeHtml(`&<>"'`), '&amp;&lt;&gt;&quot;&#39;')

  const modelHud = buildServingTelemetryModel({ ...FULL_STATUS_JSON, model: `bad\u0000\n\t${'M'.repeat(200)}` })
  assert.equal(modelHud.modelLabel.length, 128)
  assert.doesNotMatch(modelHud.modelLabel, /[\x00-\x1f]/)

  const css = fs.readFileSync(new URL('../src/styles/serving-telemetry-hud.css', import.meta.url), 'utf8')
  assert.doesNotMatch(css, /https?:\/\/|@import\s+url/i)
  assert.ok(css.includes('text-overflow:ellipsis'))
  assert.ok(css.includes('min-width:0'))
})

test('React ServingTelemetryHud and Monitor SSR render cleanly alongside LiveTelemetryHud', async () => {
  const server = await createServer({ server: { middlewareMode: true, watch: null }, appType: 'custom' })
  try {
    const ServingTelemetryHud = (await server.ssrLoadModule('/src/screens/ServingTelemetryHud.tsx')).default
    const Monitor = (await server.ssrLoadModule('/src/screens/Monitor.tsx')).default

    const fullMarkup = renderToStaticMarkup(React.createElement(ServingTelemetryHud, { telemetry: FULL_STATUS_JSON }))
    assert.ok(fullMarkup.includes('Serving Phase &amp; Reuse'))
    assert.ok(fullMarkup.includes('3.40 tok/round'))
    assert.ok(fullMarkup.includes('80.0%'))
    assert.ok(fullMarkup.includes('75.0%'))
    assert.ok(fullMarkup.includes('2 prefill · 6 decode'))

    const xssMarkup = renderToStaticMarkup(
      React.createElement(ServingTelemetryHud, {
        telemetry: { ...FULL_STATUS_JSON, model: '<img src=x onerror=alert(1)>' },
      }),
    )
    assert.doesNotMatch(xssMarkup, /<img\b/i)
    assert.ok(xssMarkup.includes('&lt;img src=x onerror=alert(1)&gt;'))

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
    assert.ok(monLegacy.includes('Serving Phase &amp; Reuse'))
    assert.ok(monLegacy.includes('Unavailable'))

    const monFull = renderToStaticMarkup(
      React.createElement(Monitor, {
        engine: {
          status: 'running',
          model: 'Qwen3-32B-TFQ',
          decode_tps: 142.3,
          serving_telemetry: FULL_STATUS_JSON,
        },
        machine: null,
        settings: null,
        toast: noop,
        refreshEngine: noop,
        decodeHistory: [],
      }),
    )
    assert.ok(monFull.includes('3.40 tok/round'))
    assert.ok(monFull.includes('75.0% prefix hit'))
    assert.ok(monFull.includes('2 prefill · 6 decode'))
    assert.doesNotMatch(monFull, /NaN|Infinity/)

    const failClosedEngine = {
      status: 'running',
      model: 'Qwen3-32B',
      decode_tps: 120.0,
      streams: { prefilling: 9, decoding: 9, paused: 0 },
      draft_acceptance: 1.0,
      prompt_cache: { restored: 4000, prompt: 4000 },
      serving_telemetry: {
        speculative: {
          tokens_per_round: null,
          accepted_per_round: null,
          acceptance_ratio: null,
          acceptance_pct: null,
          accepted_tokens: 500,
          drafted_tokens: 400,
          decode_rounds: null,
          generated_tokens: null,
        },
        prefix_cache: {
          hit_ratio: null,
          hit_pct: null,
          cached_tokens: null,
          prompt_tokens: null,
          computed_tokens: null,
          retained_states: null,
          retained_bytes: null,
          budget_bytes: null,
        },
        phase_queue: {
          requests_prefilling: null,
          requests_decoding: 3,
          requests_waiting: null,
          requests_paused: null,
          requests_running: null,
          active_total: null,
        },
      },
    }
    const failClosedMarkup = renderToStaticMarkup(React.createElement(ServingTelemetryHud, { engine: failClosedEngine }))
    assert.ok(failClosedMarkup.includes('— prefill · 3 decode'))
    assert.ok(failClosedMarkup.includes('data-hud-phase-state="decoding"'))
    assert.ok(failClosedMarkup.includes('style="width:0%"'))
    assert.doesNotMatch(failClosedMarkup, /9 prefill|Prefill-heavy|100\.0%|width:100%.*500 \/ 400/)

    const explicitNullMarkup = renderToStaticMarkup(
      React.createElement(ServingTelemetryHud, { engine: failClosedEngine, telemetry: null }),
    )
    assert.ok(explicitNullMarkup.includes('serving-hud-idle'))
    assert.doesNotMatch(explicitNullMarkup, /9 prefill|100\.0%/)

    const legacyFallbackMarkup = renderToStaticMarkup(
      React.createElement(ServingTelemetryHud, {
        engine: {
          status: 'running',
          model: 'Legacy-14B',
          streams: { prefilling: 2, decoding: 4, paused: 0 },
          draft_acceptance: 0.75,
          serving_telemetry: null,
        },
      }),
    )
    assert.ok(legacyFallbackMarkup.includes('2 prefill · 4 decode'))
    assert.ok(legacyFallbackMarkup.includes('75.0%'))
  } finally {
    await server.close()
  }
})

test('Prometheus label boundary, empty braces, multi-series summing, hex rejection, and -0 normalization', () => {
  assert.equal(
    buildServingTelemetryModel('tensorfold:scheduler_tokens_total{decode_mode="prefill_cache"} 9000\n').available,
    false,
  )

  const multi = [
    'tensorfold:scheduler_tokens_total{decode_mode="prefill_cache",mode="prefill_compute"} 1000',
    'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} 1000',
    'tensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} 2000',
    'tensorfold:requests_prefilling{} 5',
    'tensorfold:requests_decoding{ } 2',
  ].join('\n')
  const hud = buildServingTelemetryModel(multi)
  assert.equal(hud.prefixCache.cachedTokens, 3000)
  assert.equal(hud.prefixCache.computedTokens, 1000)
  assert.equal(hud.prefixCache.promptTokens, 4000)
  assert.equal(hud.prefixCache.hitRatio, 0.75)
  assert.equal(hud.phaseQueue.prefilling, 5)
  assert.equal(hud.phaseQueue.decoding, 2)

  for (const poisoned of [
    'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} 1000\ntensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} NaN\ntensorfold:scheduler_tokens_total{lane="0",mode="prefill_compute"} 500\n',
    'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} -5\ntensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} 1000\ntensorfold:scheduler_tokens_total{lane="0",mode="prefill_compute"} 500\n',
    `tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} ${Number.MAX_SAFE_INTEGER}\ntensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} 1\ntensorfold:scheduler_tokens_total{lane="0",mode="prefill_compute"} 10\n`,
  ]) {
    const p = buildServingTelemetryModel(poisoned)
    assert.equal(p.prefixCache.cachedTokens, null)
    assert.equal(p.prefixCache.hitRatio, null)
    assert.equal(p.prefixCache.hitLabel, '—')
  }

  const nonDec = 'tensorfold:requests_prefilling 0x10\ntensorfold:requests_decoding 0b101\ntensorfold:requests_waiting 0o77\n'
  const hexHud = buildServingTelemetryModel(nonDec)
  assert.equal(hexHud.phaseQueue.prefilling, null)
  assert.equal(hexHud.phaseQueue.decoding, null)
  assert.equal(hexHud.phaseQueue.waiting, null)

  const negZero = buildServingTelemetryModel({ spec_tokens_per_round: -0, spec_accept_ratio: -0 })
  assert.equal(Object.is(negZero.speculative.tokensPerRound, 0), true)
  assert.equal(Object.is(negZero.speculative.acceptanceRatio, 0), true)

  const directFailClosed = buildServingTelemetryModel(
    { speculative: { acceptance_ratio: null, accepted_tokens: 500, drafted_tokens: 400 }, phase_queue: { requests_prefilling: null, requests_decoding: 3 } },
    { model: 'Qwen3-32B', draftAcceptance: 1.0, streams: { prefilling: 9, decoding: 9, paused: 0 } },
  )
  assert.equal(directFailClosed.modelLabel, 'Qwen3-32B')
  assert.equal(directFailClosed.speculative.acceptanceRatio, null)
  assert.equal(directFailClosed.phaseQueue.prefilling, null)
  assert.equal(directFailClosed.phaseQueue.decoding, 3)
})
