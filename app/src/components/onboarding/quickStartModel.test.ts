import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'
import clsx from 'clsx'
import type { EngineInstalledModel, EngineSnapshot, PullProgress } from '../../lib/types'
import { flowTextFor } from '../../lib/preferences/flow-catalogue'
import { find, harness, jsx, load, settle } from '../reading/reading-test-harness'
import * as onboardingModel from '../onboarding-model'
import * as firstModel from './first-answer/model'
import * as quickStartModel from './quickStartModel'
import {
  CODING_AGENTS,
  QUICKSTART_STRINGS,
  buildQuickStartPlan,
  formatMemoryGiB,
  resolveQuickStartHardware,
  sanitizeMemoryBytes,
} from './quickStartModel'

const GIB = 1024 ** 3

function makeSnapshot(overrides: {
  totalMemoryBytes?: number
  memoryLimitBytes?: number
  memoryBudgetBytes?: number
  available?: boolean
  state?: 'stopped' | 'starting' | 'ready' | 'failed'
  model?: string | null
  chip?: string | null
  installed?: Partial<EngineInstalledModel>[]
  pulls?: Partial<PullProgress>[]
  suggestions?: EngineSnapshot['suggestions']
} = {}): EngineSnapshot {
  const totalMemoryBytes = overrides.totalMemoryBytes ?? 36 * GIB
  const memoryBudgetBytes = overrides.memoryBudgetBytes ?? totalMemoryBytes
  const memoryLimitBytes = overrides.memoryLimitBytes ?? Math.floor(memoryBudgetBytes * 0.7)
  return {
    status: {
      hardware: overrides.chip === undefined
        ? { platform: 'darwin', architecture: 'arm64', chip: 'Apple M4 Pro' }
        : { platform: 'darwin', architecture: 'arm64', chip: overrides.chip },
      available: overrides.available ?? true,
      version: '1.2.8',
      binaryPath: '/usr/local/bin/tensorfold',
      state: overrides.state ?? 'stopped',
      model: overrides.model ?? null,
      drafter: null,
      port: 8080,
      startedAt: null,
      readyAt: null,
      message: null,
      logTail: [],
      totalMemoryBytes,
      memoryBudgetBytes,
      memoryLimitBytes,
      contextTokens: null,
    },
    performance: null,
    installed: (overrides.installed ?? []).map((item) => ({
      repo: item.repo ?? 'mlx-community/Qwen3.5-2B-MLX-4bit',
      family: item.family ?? 'qwen3_5',
      modelType: item.modelType ?? 'qwen3_5',
      format: item.format ?? 'mlx-q4g64',
      contextTokens: item.contextTokens ?? 32768,
      weightsBytes: item.weightsBytes ?? null,
      memoryFloorBytes: item.memoryFloorBytes ?? null,
      fitsMemory: item.fitsMemory ?? true,
      drafter: item.drafter ?? null,
      drafterInstalled: item.drafterInstalled ?? null,
      title: item.title,
    })),
    pulls: (overrides.pulls ?? []).map((pull) => ({
      repo: pull.repo ?? 'mlx-community/Qwen3.5-2B-MLX-4bit',
      revision: pull.revision ?? null,
      state: pull.state ?? 'running',
      phase: pull.phase ?? 'downloading',
      receivedBytes: pull.receivedBytes ?? 0,
      totalBytes: pull.totalBytes ?? null,
      lastLine: pull.lastLine ?? null,
      message: pull.message ?? null,
      startedAt: pull.startedAt ?? 1,
      finishedAt: pull.finishedAt ?? null,
    })),
    suggestions: overrides.suggestions ?? [],
    hubCache: 'cache',
  }
}

function loadQuickStartCard(reactMod: any, localeRef: { current: string }) {
  const Button = ({ variant: _v, size: _s, icon: _i, iconRight: _r, children, ...props }: any) => React.createElement('button', props, children)
  const source = readFileSync(path.join(process.cwd(), 'src/components/onboarding/QuickStartCard.tsx'), 'utf8')
  const compiled = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText
  const mod = { exports: {} as any }
  const imports: Record<string, any> = {
    react: reactMod,
    'react/jsx-runtime': jsx,
    clsx: { default: clsx },
    '../../lib/icons': { Icon: () => null },
    '../../lib/preferences/useFlowText': { useFlowText: () => flowTextFor(localeRef.current) },
    '../ui': { Button },
    './quickStartModel': quickStartModel,
  }
  new Function('require', 'module', 'exports', compiled)((id: string) => {
    assert.ok(id in imports, `Unexpected QuickStartCard import: ${id}`)
    return imports[id]
  }, mod, mod.exports)
  return mod.exports.QuickStartCard
}

// Verify English/Spanish localization table key and placeholder parity.
assert.deepEqual(Object.keys(QUICKSTART_STRINGS.en).sort(), Object.keys(QUICKSTART_STRINGS.es).sort())
for (const [key, en] of Object.entries(QUICKSTART_STRINGS.en)) {
  const es = QUICKSTART_STRINGS.es[key as keyof typeof QUICKSTART_STRINGS.es]
  assert.ok(en.trim() && es.trim(), `Non-empty localization entry: ${key}`)
  assert.deepEqual(
    [...en.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort(),
    [...es.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort(),
    `Placeholder parity: ${key}`,
  )
}

assert.equal(sanitizeMemoryBytes(Number.NaN), null)
assert.equal(sanitizeMemoryBytes(Number.POSITIVE_INFINITY), null)
assert.equal(sanitizeMemoryBytes(Number.NEGATIVE_INFINITY), null)
assert.equal(sanitizeMemoryBytes(-4 * GIB), null)
assert.equal(sanitizeMemoryBytes(0), null)
assert.equal(sanitizeMemoryBytes(16 * GIB), 16 * GIB)
assert.equal(formatMemoryGiB(Number.NaN), 'Unknown')
assert.equal(formatMemoryGiB(2.8 * GIB), '2.8 GB')

const unknownHw = resolveQuickStartHardware(null)
assert.equal(unknownHw.known, false)
assert.equal(unknownHw.tightRam, false)
assert.equal(unknownHw.chip, 'This machine')

const nonFinitePlan = buildQuickStartPlan({
  engine: makeSnapshot({ totalMemoryBytes: Number.NaN, memoryBudgetBytes: Number.NaN, memoryLimitBytes: Number.POSITIVE_INFINITY, chip: null }),
})
assert.equal(nonFinitePlan.hardware.known, false)
assert.equal(nonFinitePlan.recommended.repo, 'mlx-community/Qwen3.5-2B-MLX-4bit')
assert.equal(nonFinitePlan.recommended.fitLevel, 'unknown')
assert.ok(nonFinitePlan.unknownHardwareNotice)
assert.doesNotMatch(nonFinitePlan.hardware.summary, /NaN|Infinity/i)

// Real service populates memoryBudgetBytes (pool) alongside memoryLimitBytes (70% admission limit).
const mac24 = buildQuickStartPlan({
  engine: makeSnapshot({
    totalMemoryBytes: 24 * GIB,
    memoryBudgetBytes: 24 * GIB,
    memoryLimitBytes: Math.floor(24 * GIB * 0.7),
    chip: 'Apple M4',
  }),
})
assert.equal(mac24.hardware.budgetBytes, Math.floor(24 * GIB * 0.7))
assert.equal(mac24.recommended.repo, 'mlx-community/Qwen3.5-2B-MLX-4bit')
assert.equal(mac24.recommended.fitBadge, 'Fits easily')
const nemotron24 = mac24.alternatives.find((item) => item.alias === 'nemotron-3.5-lightning')
assert.ok(nemotron24)
assert.equal(nemotron24.fitLevel, 'needs-ram')
assert.equal(nemotron24.requiresPolicyChange, false)

// Lowered qualification pool on a 64 GiB host must strictly enforce the 11.2 GiB admission ceiling.
const loweredQual = buildQuickStartPlan({
  engine: makeSnapshot({
    totalMemoryBytes: 64 * GIB,
    memoryBudgetBytes: 16 * GIB,
    memoryLimitBytes: Math.floor(16 * GIB * 0.7),
    chip: 'Apple M4 Max',
  }),
})
assert.equal(loweredQual.hardware.loweredQualification, true)
assert.equal(loweredQual.hardware.budgetBytes, Math.floor(16 * GIB * 0.7))
assert.equal(loweredQual.recommended.repo, 'mlx-community/Qwen3.5-2B-MLX-4bit')
const nemotronQual = loweredQual.alternatives.find((item) => item.alias === 'nemotron-3.5-lightning')
assert.ok(nemotronQual)
assert.equal(nemotronQual.fitLevel, 'needs-ram')
assert.equal(nemotronQual.requiresPolicyChange, false)
assert.match(nemotronQual.fitReason, /qualification/i)

const tight8 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 8 * GIB, chip: 'Apple M2' }) })
assert.equal(tight8.hardware.tightRam, true)
assert.ok(tight8.tightRamNotice)
assert.equal(tight8.recommended.repo, 'mlx-community/Qwen3.5-2B-MLX-4bit')
assert.equal(tight8.recommended.fitBadge, 'Fits easily')
assert.equal(tight8.recommended.ctaLabel, 'Download & Start Chatting')

const tight4 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 4 * GIB, chip: 'Compact host' }) })
assert.equal(tight4.recommended.fitBadge, 'Tight fit')

const tiny2 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 2 * GIB, chip: 'Minimal host' }) })
assert.equal(tiny2.recommended.fitBadge, 'Needs more RAM')

const mac32 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 32 * GIB, chip: 'Apple M3 Max' }) })
const nemotron32 = [mac32.recommended, ...mac32.alternatives].find((item) => item.alias === 'nemotron-3.5-lightning')
const qwen27_32 = [mac32.recommended, ...mac32.alternatives].find((item) => item.alias === 'qwen3.8-27b')
assert.equal(nemotron32?.fitLevel, 'tight')
assert.equal(qwen27_32?.fitLevel, 'needs-ram')
assert.equal(qwen27_32?.requiresPolicyChange, true)
assert.match(qwen27_32?.fitReason ?? '', /Settings/i)

const mid36 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 36 * GIB, chip: 'Apple M4 Pro' }) })
assert.equal(mid36.recommended.repo, 'TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit')
assert.equal(mid36.recommended.fitBadge, 'Fits easily')

const high64 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 64 * GIB, chip: 'Apple M4 Max' }) })
assert.equal(high64.recommended.repo, 'TensorFold/Qwen3.8-27B-MLX-4bit')

const ultra256 = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 256 * GIB, chip: 'Apple M5 Ultra' }) })
assert.equal(ultra256.recommended.repo, 'TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP')

const minimalPlan = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 16 * GIB }), minimal: true })
assert.equal(minimalPlan.recommended.ctaLabel, 'Download & Open Server')

const offlinePlan = buildQuickStartPlan({ engine: makeSnapshot({ totalMemoryBytes: 16 * GIB }), offline: true })
assert.equal(offlinePlan.recommended.actionState, 'offline-blocked')
assert.equal(offlinePlan.recommended.canAct, false)
assert.ok(offlinePlan.offlineNotice)

const offlineInstalled = buildQuickStartPlan({
  engine: makeSnapshot({
    totalMemoryBytes: 16 * GIB,
    installed: [{ repo: 'mlx-community/Qwen3.5-2B-MLX-4bit', title: 'Qwen3.5-2B', fitsMemory: true, memoryFloorBytes: 2.6 * GIB }],
  }),
  offline: true,
})
assert.equal(offlineInstalled.recommended.actionState, 'ready-installed')
assert.equal(offlineInstalled.recommended.ctaLabel, 'Start Chatting')
assert.equal(offlineInstalled.recommended.canAct, true)

const failedPullEs = buildQuickStartPlan({
  engine: makeSnapshot({
    totalMemoryBytes: 16 * GIB,
    pulls: [{ repo: 'mlx-community/Qwen3.5-2B-MLX-4bit', state: 'failed', message: 'connection reset' }],
  }),
  locale: 'es',
  diagnosticLabel: flowTextFor('es').t('common.diagnostic'),
})
assert.equal(failedPullEs.recommended.ctaLabel, 'Reintentar descarga')
assert.match(failedPullEs.pullFailureNotice ?? '', /Diagnóstico, texto original: connection reset/)

assert.deepEqual(CODING_AGENTS.map((agent) => agent.id), ['claude-code', 'codex', 'cursor', 'opencode'])

// Render real QuickStartCard in English and Spanish and verify localization & preserved literals.
const localeRef = { current: 'en' }
const staticReact = {
  ...React,
  useState: (initial: any) => [typeof initial === 'function' ? initial() : initial, () => {}],
  useRef: (initial: any) => ({ current: initial }),
  useEffect() {},
}
const StaticCard = loadQuickStartCard(staticReact, localeRef)

for (const lang of ['en', 'es']) {
  localeRef.current = lang
  const html = renderToStaticMarkup(React.createElement(StaticCard, {
    engine: makeSnapshot({ totalMemoryBytes: 36 * GIB, chip: 'Apple M4 Pro' }),
    offline: false,
    busy: false,
    modelReady: false,
    onDownload: async () => {},
    onCancelDownload: async () => {},
    onStartModel: async () => {},
    onBrowseModels: () => {},
  }))
  assert.match(html, lang === 'es' ? /#1 recomendado para tu equipo/ : /#1 Recommended for your hardware/)
  assert.match(html, lang === 'es' ? /Cabe con holgura/ : /Fits easily/)
  assert.match(html, lang === 'es' ? /Descargar y empezar a chatear/ : /Download &amp; Start Chatting/)
  assert.match(html, lang === 'es' ? /Ver todos los modelos/ : /Browse all models/)
  assert.match(html, /Nemotron 3\.5 Lightning 30B-A3B/)
  assert.match(html, /tensorfold setup claude-code/)
  if (lang === 'es') assert.doesNotMatch(html, /Browse all models|Estimated memory|1-Click Connect Coding Agents/)
}

// Delayed cancellation focus restoration: wait for pull state to leave downloading before focusing.
localeRef.current = 'en'
const focusHarness = harness()
const FocusCard = loadQuickStartCard(focusHarness.hooks, localeRef)
const cancelledRepos: string[] = []
let ctaFocusCount = 0
let browseFocusCount = 0
let pullState: PullProgress['state'] = 'running'
let offlineFlag = false

const renderFocusCard = () => {
  const tree = focusHarness.render(() => FocusCard({
    engine: makeSnapshot({
      totalMemoryBytes: 16 * GIB,
      pulls: [{ repo: 'mlx-community/Qwen3.5-2B-MLX-4bit', state: pullState, receivedBytes: 400 * 1024 * 1024, totalBytes: 1700 * 1024 * 1024 }],
    }),
    offline: offlineFlag,
    busy: false,
    modelReady: false,
    onDownload: async () => {},
    onCancelDownload: async (repo: string) => { cancelledRepos.push(repo) },
    onStartModel: async () => {},
    onBrowseModels: () => {},
  }))
  const ctaNode = find(tree, (node) => node.props?.['data-testid'] === 'quickstart-cta')
  const browseNode = find(tree, (node) => node.props?.['data-testid'] === 'quickstart-browse')
  if (ctaNode?.ref) ctaNode.ref.current = { focus() { ctaFocusCount++ } }
  if (browseNode?.ref) browseNode.ref.current = { focus() { browseFocusCount++ } }
  focusHarness.flush()
  return tree
}

let fTree = renderFocusCard()
const cancelBtn = find(fTree, (node) => node.props?.['data-testid'] === 'quickstart-cancel')
assert.ok(cancelBtn)
await cancelBtn.props.onClick()
await settle()
assert.deepEqual(cancelledRepos, ['mlx-community/Qwen3.5-2B-MLX-4bit'])
fTree = renderFocusCard()
assert.equal(ctaFocusCount, 0, 'Focus is not attempted while CTA is still disabled during active cancellation')
assert.equal(browseFocusCount, 0)

pullState = 'cancelled'
fTree = renderFocusCard()
assert.equal(ctaFocusCount, 1, 'Focus restores to the enabled Retry Download CTA once cancellation settles')

// Offline delayed cancellation leaves CTA disabled and restores focus to the enabled Browse button.
pullState = 'running'
offlineFlag = true
fTree = renderFocusCard()
await find(fTree, (node) => node.props?.['data-testid'] === 'quickstart-cancel')!.props.onClick()
await settle()
fTree = renderFocusCard()
assert.equal(browseFocusCount, 0)
pullState = 'cancelled'
fTree = renderFocusCard()
assert.equal(browseFocusCount, 1, 'When Retry is disabled offline, focus restores to Browse all models')
focusHarness.cleanup()

// Real parent integration: Onboarding + QuickStartCard saves model, finishes setup, opens draft, sends nothing.
const parentHarness = harness()
const cardHarness = harness()
const RealCardForParent = loadQuickStartCard(cardHarness.hooks, localeRef)
const savedSettings: any[] = []
const desktopModeCalls: any[] = []
const draftCalls: any[] = []
const sendMessageCalls: any[] = []
let doneCount = 0
const parentSettings = { desktopMode: 'full', desktopOnboardingComplete: false, providers: [], activeProviderId: null, activeModel: null, uiPreferences: { locale: 'en' } }
const parentState = { settings: parentSettings, threads: [], view: { name: 'home' }, saveSettings: async (next: any) => { savedSettings.push(next) }, setView() {}, setNotice() {}, setFullWorkspaceLayout() {}, newChat: async () => {} }
const parentStore = Object.assign((selector: (s: typeof parentState) => unknown) => selector(parentState), { getState: () => parentState, setState() {} })
const installedEngine = makeSnapshot({
  totalMemoryBytes: 16 * GIB,
  installed: [{ repo: 'mlx-community/Qwen3.5-2B-MLX-4bit', title: 'Qwen3.5-2B', fitsMemory: true, memoryFloorBytes: 2.6 * GIB }],
})
const { Onboarding } = load('src/components/Onboarding.tsx', {
  react: parentHarness.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../lib/preferences/useFlowText': { useFlowText: () => flowTextFor('en') },
  '../lib/store': { useStore: parentStore, requestSettingsSection() {} },
  '../lib/ipc': {
    api: {
      getModelReadiness: async () => ({ ready: false }),
      desktopModeSet: async (mode: string, complete: boolean) => { desktopModeCalls.push([mode, complete]); return { ...parentSettings, desktopMode: mode, desktopOnboardingComplete: complete } },
      sendMessage: async (...args: unknown[]) => { sendMessageCalls.push(args) },
    },
  },
  '../lib/icons': { Icon: () => null }, '../lib/brand': { BrandIcon: () => null, providerBrand: () => 'fixture' },
  './ui': { Button: ({ children, ...p }: any) => React.createElement('button', p, children), Input: (p: any) => React.createElement('input', p) },
  './settings/shared': { CLOUD_PROVIDER_PRESETS: [], LOCAL_RUNTIME_PRESETS: [], newProviderId: () => 'p', providerPresetNeedsApiKey: () => true },
  './onboarding-model': { ...onboardingModel, readOnboardingDraft: () => ({ mode: 'full', step: 'connect' }), saveOnboardingDraft() {} },
  './models/EngineChoice': { EngineChoice: () => null }, './onboarding/Field': { Field: () => null },
  './onboarding/QuickStartCard': { QuickStartCard: RealCardForParent }, './onboarding/AgentConnectCard': { AgentConnectCard: () => null }, '../lib/engine-workspace': { engineBaseUrl: () => null }, './BrandMark': { BrandMark: () => null },
  '../lib/engine': { ENGINE_PROVIDER_ID: 'tensorfold', formatBytes: () => '16.0 GB', useEngine: () => ({ snapshot: installedEngine }) },
  '../lib/full-workspace-layout': { savedFullWorkspaceLayout: () => 'chat', fullLayoutPreferenceReadable: () => true },
  '../lib/onboarding-landing': { finishOnboardingLanding: async (input: any) => { await input.persist(input.mode, true); await input.newChat() } },
  './onboarding/first-answer/FirstAnswerStep': { FirstAnswerStep: () => null }, './onboarding/first-answer/MinimalSetupGuide': { MinimalSetupGuide: () => null },
  './onboarding/first-answer/model': firstModel,
  './onboarding/first-answer/transition': { openFirstAnswerDraft: async (input: any) => { draftCalls.push(input); return { preservedExistingDraft: false } } },
  '../lib/conversation-drafts': { conversationDraftsFor: () => ({}) }, '../lib/desktop-drafts': { desktopDraftPort: null },
})

const parentTree = parentHarness.render(() => Onboarding({ onDone() { doneCount++ } }))
parentHarness.flush()
const parentQuickStart = find(parentTree, (node) => node.type === RealCardForParent)
assert.ok(parentQuickStart, 'Onboarding renders QuickStartCard in connect step')
const renderedCard = cardHarness.render(() => RealCardForParent(parentQuickStart.props))
cardHarness.flush()
const parentCta = find(renderedCard, (node) => node.props?.['data-testid'] === 'quickstart-cta')
assert.ok(parentCta, 'QuickStartCard renders enabled Start Chatting CTA')
assert.equal(parentCta.props.disabled, false)
await parentCta.props.onClick()
await settle()
assert.equal(savedSettings.length, 1)
assert.equal(savedSettings[0].activeProviderId, 'tensorfold')
assert.equal(savedSettings[0].activeModel, 'mlx-community/Qwen3.5-2B-MLX-4bit')
assert.deepEqual(desktopModeCalls, [['full', true]], 'Start Chatting persists setup completion')
assert.equal(draftCalls.length, 1, 'Start Chatting opens an idle first-answer draft')
assert.equal(doneCount, 1, 'Start Chatting completes onboarding into chat')
assert.equal(sendMessageCalls.length, 0, 'Setup never sends a chat message')
cardHarness.cleanup()
parentHarness.cleanup()

console.log('PASS v2 QuickStart admission limits, real parent chat transition, delayed cancel focus, and EN/ES localization')
