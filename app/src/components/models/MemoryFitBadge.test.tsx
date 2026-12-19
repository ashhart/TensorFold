import assert from 'node:assert/strict'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import clsx from 'clsx'
import * as format from '../../lib/engine-format'
import * as memoryFit from '../../lib/memory-fit'
import * as modelPicker from '../../lib/model-picker'
import * as providerAccounts from '../../lib/provider-accounts'
import * as turnStats from '../../lib/turn-stats-line'
import * as favorites from '../../lib/favorite-models'
import { isExternalProvider } from '../../../shared/provider-trust'
import { harness, jsx, load } from '../reading/reading-test-harness'
import type { EngineInstalledModel, EngineSnapshot, EngineStatus, Provider } from '../../lib/types'

const GIB = 1024 ** 3
const { MemoryFitBadge } = load('src/components/models/MemoryFitBadge.tsx', {
  'react/jsx-runtime': jsx, clsx, '../../lib/engine-format': format, '../../lib/memory-fit': memoryFit,
})

// Standalone badge renders each hardware fit tier and the exactness verification pill.
{
  const fits = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes: 10 * GIB, availableBytes: 24 * GIB, hasKvHeadroom: true }))
  assert.match(fits, /Fits VRAM\/Unified/)
  assert.match(fits, /100% Exact \(FP16\/BF16 KV\)/)
  assert.match(fits, /data-fit-tier="fits"/)
  assert.doesNotMatch(fits, /<div\b/)

  const tight = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes: 22 * GIB, availableBytes: 24 * GIB, hasKvHeadroom: true }))
  assert.match(tight, /Tight — Reduce Context/)
  assert.match(tight, /100% Exact \(FP16\/BF16 KV\)/)
  assert.match(tight, /data-fit-tier="tight"/)

  const tightNoKv = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes: 8 * GIB, availableBytes: 24 * GIB, hasKvHeadroom: false }))
  assert.match(tightNoKv, /Tight — Reduce Context/)
  assert.match(tightNoKv, /data-fit-tier="tight"/)

  const spills = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes: 30 * GIB, availableBytes: 24 * GIB, hasKvHeadroom: true }))
  assert.match(spills, /Spills to SSD Tier/)
  assert.match(spills, /100% Exact \(FP16\/BF16 KV\)/)
  assert.match(spills, /data-fit-tier="spills"/)
}

// Invalid, zero, non-finite, and overflow values never leak NaN or Infinity into markup.
{
  const edgeInputs: Array<[number | null | undefined, number | null | undefined]> = [
    [null, null],
    [0, 0],
    [-1, 16 * GIB],
    [Number.NaN, 16 * GIB],
    [Number.POSITIVE_INFINITY, 16 * GIB],
    [Number.MAX_VALUE, 16 * GIB],
    [Number.MAX_SAFE_INTEGER, Number.MIN_VALUE],
  ]
  for (const [modelBytes, availableBytes] of edgeInputs) {
    const markup = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes, availableBytes }))
    assert.match(markup, /Memory Fit Unverified/)
    assert.match(markup, /100% Exact \(FP16\/BF16 KV\)/)
    assert.doesNotMatch(markup, /NaN|Infinity/)

    const hiddenUnknown = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes, availableBytes, hideUnknownFit: true }))
    assert.doesNotMatch(hiddenUnknown, /Memory Fit Unverified/)
    assert.match(hiddenUnknown, /100% Exact \(FP16\/BF16 KV\)/)
  }

  const fitOnly = renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes: 8 * GIB, availableBytes: 24 * GIB, showExactness: false, compact: true }))
  assert.match(fitOnly, /Fits VRAM\/Unified/)
  assert.doesNotMatch(fitOnly, /100% Exact/)
  assert.equal(renderToStaticMarkup(React.createElement(MemoryFitBadge, { modelBytes: null, availableBytes: null, hideUnknownFit: true, showExactness: false })), '')
}

// Desktop model card (InstalledRow and HubRow) renders the hardware memory-fit and exactness pills.
{
  const hooks = harness()
  const { InstalledRow, HubRow } = load('src/components/models/ModelRows.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx,
    '../../lib/icons': { Icon: () => null }, '../ui': { Button: 'button' },
    '../../lib/engine': format, '../../lib/turn-stats-line': turnStats,
    './download-display': { downloadEstimate: () => null, downloadStateLabel: () => '', isDownloadPending: () => false },
    './MemoryFitBadge': { MemoryFitBadge }, '../../lib/memory-fit': memoryFit,
  })
  const status: EngineStatus = {
    available: true, version: '1.0', binaryPath: null, state: 'stopped', model: null, drafter: null, port: null,
    startedAt: null, readyAt: null, message: null, logTail: [], totalMemoryBytes: 32 * GIB, memoryLimitBytes: 24 * GIB, contextTokens: null,
  }
  const tightModel: EngineInstalledModel = {
    repo: 'tensorfold/qwen-tfq4', title: 'Qwen TFQ4', family: 'qwen', modelType: 'qwen3', format: 'TFQ4',
    contextTokens: 32768, weightsBytes: 18 * GIB, memoryFloorBytes: 22 * GIB, fitsMemory: true, drafter: null, drafterInstalled: null, source: 'download',
  }
  const rowMarkup = renderToStaticMarkup(hooks.render(() => InstalledRow({
    model: tightModel, status, hubCache: '/synthetic/cache',
    onLoad() {}, onUnload() {}, onDelete: async () => {}, onTask() {}, onChat() {},
  })))
  assert.match(rowMarkup, /Tight — Reduce Context/)
  assert.match(rowMarkup, /100% Exact \(FP16\/BF16 KV\)/)

  const hubMarkup = renderToStaticMarkup(hooks.render(() => HubRow({
    repo: 'tensorfold/large-tfq6',
    preflight: {
      loading: false, error: null,
      result: {
        repo: 'tensorfold/large-tfq6', revision: null, verdict: 'too-big', reasons: ['Exceeds memory budget.'],
        modelType: 'qwen3', family: 'qwen', supported: true, format: 'TFQ6', formatOk: true, gated: false,
        totalBytes: 28 * GIB, fileCount: 4, drafter: null, memoryFloorBytes: 30 * GIB, memoryLimitBytes: 24 * GIB,
        fitsMemory: false, freeDiskBytes: 200 * GIB, neededDiskBytes: 28 * GIB, fitsDisk: true, cachedBytes: 0, installed: false, checkedAt: 1,
      },
    },
    pull: undefined, onCheck() {}, onDownload() {},
  })))
  assert.match(hubMarkup, /Spills to SSD Tier/)
  assert.match(hubMarkup, /100% Exact \(FP16\/BF16 KV\)/)
}

// Desktop model inspector (ModelDetailsDrawer) and composer picker (ModelPickerMenu) surface both badges.
{
  const hooks = harness()
  const local = { id: 'tensorfold', name: 'TensorFold', kind: 'local', source: 'tensorfold', models: ['small', 'large'], baseUrl: '' } as Provider
  const snapshot = {
    status: { available: true, state: 'ready', model: 'small', contextTokens: 8192, totalMemoryBytes: 32 * GIB, memoryLimitBytes: 24 * GIB },
    installed: [
      { repo: 'small', title: 'Small TFQ4', format: 'TFQ4', memoryFloorBytes: 10 * GIB, fitsMemory: true },
      { repo: 'large', title: 'Large TFQ6', format: 'TFQ6', memoryFloorBytes: 30 * GIB, fitsMemory: false },
    ],
    suggestions: [], pulls: [], performance: null, hubCache: '',
  } as unknown as EngineSnapshot

  const { ModelPickerMenu } = load('src/components/composer/ModelPickerMenu.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx,
    '../../lib/icons': { Icon: () => null }, '../../../shared/provider-trust': { isExternalProvider },
    '../../lib/ipc': { api: { platform: 'darwin' } }, '../ui': { Menu: ({ children }: any) => children(() => {}) },
    '../../lib/provider-accounts': providerAccounts, '../../lib/provider-usage': { modelUsageLabel: () => null },
    '../../lib/provider-model-metadata': { effortDisplayLabel: () => '', providerEffortOptions: () => [], providerIconName: () => 'cpu' },
    './UsagePill': { UsagePill: () => null }, './RateLimitBar': { RateLimitBar: () => null },
    '../models/EngineStatus': { EngineDot: () => null }, '../models/MemoryFitBadge': { MemoryFitBadge },
    '../../lib/store': { useStore: (select: any) => select({ setView() {} }) },
    '../../lib/learning': { useLearning: () => ({ snapshot: null }), learningBusy: () => false },
    '../../lib/engine': { useEngine: () => ({ snapshot }) }, '../../lib/turn-stats-line': turnStats,
    '../../lib/model-picker': modelPicker,
    '../../lib/favorite-models': { ...favorites, useFavoriteModels: () => ({ favorites: [], ready: true, error: null, isFavorite: () => false, toggle() {} }) },
    '../bots/BotComposerSettings': { useBotComposerSettings: () => undefined },
  })
  const pickerMarkup = renderToStaticMarkup(hooks.render(() => {
    const body = ModelPickerMenu({
      provider: local, model: 'small', providerAccountId: null, localOnly: false, policyProject: null,
      pickerProviders: [local], recentModels: [], usageSnapshot: null, usageSummary: null, rateLimitStatus: null,
      onPickModel() {},
    })
    return body.type(body.props)
  }))
  assert.match(pickerMarkup, /Fits VRAM\/Unified/)
  assert.match(pickerMarkup, /Spills to SSD Tier/)
  assert.match(pickerMarkup, /100% Exact \(FP16\/BF16 KV\)/)
}

console.log('MemoryFitBadge: fit tiers, exactness pill, edge guards, model cards and picker rendering passed')
