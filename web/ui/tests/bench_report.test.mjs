import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const uiRoot = fileURLToPath(new URL('..', import.meta.url))

function makeRun(overall) {
  return {
    id: 'r1', created: 1700000000, finished: 1700000010, mode: 'quick', status: 'done',
    model: 'M', engine: 'TensorFold', exactness: true, suites: ['code'], studio: '0.1.0', notes: [],
    protocol: { temperature: 0, top_p: 1, warmup_tokens: 32, thinking: 'off', output_format: 'p' },
    machine: { chip: 'M6' }, progress: { done: 2, total: 2, current: null },
    memory: null, hardware: null, results: [], error: null,
    summary: { overall, suites: { code: overall } },
  }
}

test('shareCard and Bench Report use matched pairs and suppress zero-pair gains', async () => {
  const server = await createServer({ root: uiRoot, server: { middlewareMode: true, watch: null }, appType: 'custom' })
  try {
    const { cardFigures, pairedRates } = await server.ssrLoadModule('/src/shareCard.ts')
    const { Report } = await server.ssrLoadModule('/src/screens/Bench.tsx')
    const base = { prompts: 2, tokens: 40, ttft: 0.2, prefill_s: 0.1, gap_p50: 0.01, gap_p95: 0.02, acceptance: null, checked: 1, exact: 1, errors: 0 }
    const render = (overall) => renderToStaticMarkup(React.createElement(Report, {
      run: makeRun(overall), names: { code: 'Code' }, onDelete: () => {}, toast: () => {},
    }))

    const disjoint = { ...base, tps: 120, tps_paired: null, tps_no_drafts: null, gain: null, gain_pairs: 0, checked: 0, exact: 0 }
    assert.deepEqual(pairedRates(disjoint), [null, null])
    assert.deepEqual(cardFigures(makeRun(disjoint)).map((f) => [f.label, f.value]), [
      ['Writing', '120 tok/s'],
      ['First token', '200 ms'],
    ])
    const disjointHtml = render(disjoint)
    assert.ok(!disjointHtml.includes('Without drafts') && !disjointHtml.includes('Gain from drafts'))
    assert.ok(!disjointHtml.includes('class="off"'))

    const stale = { ...base, tps: 120, tps_no_drafts: 40, gain: null, gain_pairs: 0, checked: 0, exact: 0 }
    assert.deepEqual(pairedRates(stale), [null, null])
    assert.ok(!cardFigures(makeRun(stale)).some((f) => f.label === 'Without drafts'))
    assert.ok(!render(stale).includes('Without drafts'))

    const partial = { ...base, tps: 150, tps_paired: 100, tps_no_drafts: 50, gain: 1.0, gain_pairs: 1 }
    assert.deepEqual(pairedRates(partial), [100, 50])
    assert.deepEqual(cardFigures(makeRun(partial)).map((f) => [f.label, f.value]), [
      ['Writing (paired)', '100 tok/s'],
      ['Without drafts', '50 tok/s'],
      ['Identical answers', '1 of 1'],
      ['First token', '200 ms'],
    ])
    const partialHtml = render(partial)
    assert.ok(partialHtml.includes('<dt>With drafts (paired)</dt><dd>100 tok/s</dd>'))
    assert.ok(partialHtml.includes('<dt>Without drafts</dt><dd>50 tok/s</dd>'))
    assert.ok(partialHtml.includes('title="100 vs 50 tok/s (1 pair)">+100%</dd>'))
    assert.ok(partialHtml.includes('<em>100</em>') && partialHtml.includes('<em class="off">50</em>'))
    assert.ok(partialHtml.includes('(100 paired)'))

    const incompleteLegacy = { ...base, tps: 102, tps_no_drafts: 72, gain: 0.41 }
    assert.deepEqual(pairedRates(incompleteLegacy), [null, null])
    assert.ok(!cardFigures(makeRun(incompleteLegacy)).some((f) => f.label === 'Without drafts'))

    const legacy = { ...base, checked: 2, exact: 2, tps: 102, tps_no_drafts: 72, gain: 0.41 }
    assert.deepEqual(pairedRates({ ...legacy, checked: 0 }), [null, null])
    assert.deepEqual(pairedRates(legacy), [102, 72])
    assert.deepEqual(cardFigures(makeRun(legacy)).map((f) => [f.label, f.value]), [
      ['Writing', '102 tok/s'],
      ['Without drafts', '72 tok/s'],
      ['Identical answers', '2 of 2'],
      ['First token', '200 ms'],
    ])
    const legacyHtml = render(legacy)
    assert.ok(!legacyHtml.includes('With drafts (paired)'))
    assert.ok(legacyHtml.includes('<dt>Without drafts</dt><dd>72 tok/s</dd>'))
  } finally {
    await server.close()
  }
})
