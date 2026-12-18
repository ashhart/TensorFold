import assert from 'node:assert/strict'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as onboardingModel from '../onboarding-model'
import * as firstModel from './first-answer/model'
import * as agentConnectModel from './agentConnectModel'
import { engineBaseUrl, engineCurl } from '../../lib/engine-workspace'
import { flowTextFor } from '../../lib/preferences/flow-catalogue'
import { find, harness, jsx, load, settle } from '../reading/reading-test-harness'

const Button = ({ children, icon: _icon, iconRight: _iconRight, variant: _v, size: _s, ...props }: any) => (
  React.createElement('button', props, children)
)

async function testEngineApiPanelWiring() {
  const hook = harness()
  const cardHook = harness()
  const clipboard: string[] = []
  let connectionCalls = 0
  let learningState: any = null
  let engineState: any = { status: { state: 'ready', port: 8080, model: 'mlx-community/Qwen3.5-2B-MLX-4bit' } }
  let clipboardImpl = async (value: string) => { clipboard.push(value); return { ok: true } }

  const { AgentConnectCard } = load('src/components/onboarding/AgentConnectCard.tsx', {
    react: cardHook.hooks, 'react/jsx-runtime': jsx, clsx: (...v: unknown[]) => v.filter(Boolean).join(' '),
    '../../lib/icons': { Icon: () => null },
    '../../lib/preferences/useFlowText': { useFlowText: () => flowTextFor('en') },
    '../ui': { Button }, './agentConnectModel': agentConnectModel,
  })
  const { EngineApiPanel } = load('src/components/models/EngineApiPanel.tsx', {
    react: hook.hooks, 'react/jsx-runtime': jsx,
    '../../lib/ipc': {
      api: {
        engineConnection: async () => { connectionCalls++; return { apiKey: 'synthetic-session-key', baseUrl: 'http://127.0.0.1:8080/v1', model: 'mlx-community/Qwen3.5-2B-MLX-4bit' } },
        writeClipboard: (value: string) => clipboardImpl(value),
      },
    },
    '../ui': { Button },
    '../../lib/store': { useStore: { getState: () => ({ setView: () => {} }) } },
    '../../lib/engine': { useEngine: () => ({ snapshot: engineState }) },
    '../../lib/learning': { useLearning: () => ({ snapshot: learningState }) },
    '../../lib/engine-workspace': { engineBaseUrl, engineCurl },
    '../../lib/desktop-mode': { changeDesktopMode: async () => {} },
    '../onboarding/AgentConnectCard': { AgentConnectCard },
  })

  const renderPanel = () => hook.render(() => EngineApiPanel({ onModels: () => {} }))
  const readyTree = renderPanel()
  hook.flush()
  const cardEl = find(readyTree, (node) => node.type === AgentConnectCard)
  assert.ok(cardEl, 'EngineApiPanel renders AgentConnectCard when API sharing is enabled')
  assert.equal(cardEl.props.baseUrl, 'http://127.0.0.1:8080/v1')
  assert.equal(cardEl.props.model, 'mlx-community/Qwen3.5-2B-MLX-4bit')
  assert.equal(cardEl.props.serverReady, true)

  const html = renderToStaticMarkup(React.createElement(AgentConnectCard, cardEl.props))
  assert.match(html, /data-testid="agent-connect-card"/)
  for (const id of ['claude-code', 'codex', 'cursor', 'opencode', 'continue', 'cline']) {
    assert.match(html, new RegExp(`data-testid="agent-connect-row-${id}"`))
  }
  assert.match(html, /Local server ready/)
  assert.doesNotMatch(html, /\/v1\/v1/)
  assert.doesNotMatch(html, /synthetic-session-key/)

  const copiedOk = await cardEl.props.onCopyCommand('tensorfold setup claude-code --url http://127.0.0.1:8080/v1 --model mlx-community/Qwen3.5-2B-MLX-4bit', 'claude-code')
  assert.equal(copiedOk, true)
  assert.equal(connectionCalls, 0, 'Copying coding-agent setup never fetches live session API keys')
  assert.deepEqual(clipboard, ['tensorfold setup claude-code --url http://127.0.0.1:8080/v1 --model mlx-community/Qwen3.5-2B-MLX-4bit'])

  clipboardImpl = async () => { throw new Error('Clipboard IPC unavailable') }
  assert.equal(await cardEl.props.onCopyCommand('tensorfold setup codex', 'codex'), false, 'Throwing clipboard IPC returns false safely')

  engineState = { status: { state: 'stopped', port: 0, model: 'stale/model' } }
  const stoppedCard = find(renderPanel(), (node) => node.type === AgentConnectCard)
  assert.ok(stoppedCard, 'AgentConnectCard stays previewable before a model is loaded')
  assert.equal(stoppedCard.props.baseUrl, null)
  assert.equal(stoppedCard.props.model, null, 'Stopped engine does not forward stale model IDs')
  assert.equal(stoppedCard.props.serverReady, false)

  learningState = { enabled: true, active: false }
  const privateCard = find(renderPanel(), (node) => node.type === AgentConnectCard)
  assert.equal(privateCard, undefined, 'Living Weights private learning hides AgentConnectCard')
  hook.cleanup()
}

async function testOnboardingGuideWiring() {
  const clipboard: string[] = []
  const runCase = async (opts: {
    mode: 'minimal' | 'full'
    activeProviderId: string | null
    activeModel: string | null
    engineStatus: any
  }) => {
    const h = harness()
    const settings = {
      desktopMode: opts.mode, desktopOnboardingComplete: false,
      providers: opts.activeProviderId ? [{ id: opts.activeProviderId, name: 'Provider', models: opts.activeModel ? [opts.activeModel] : [] }] : [],
      activeProviderId: opts.activeProviderId, activeModel: opts.activeModel, uiPreferences: { locale: 'en' },
    }
    const storeState = { settings, threads: [], view: { name: 'home' }, saveSettings: async () => {}, setView() {}, setNotice() {}, setFullWorkspaceLayout() {}, newChat: async () => {} }
    const useStore = Object.assign((sel: any) => sel(storeState), { getState: () => storeState, setState() {} })
    const CardStub = (props: any) => React.createElement('div', { 'data-testid': 'wired-agent-connect', ...props })

    const { Onboarding } = load('src/components/Onboarding.tsx', {
      react: h.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
      '../lib/preferences/useFlowText': { useFlowText: () => flowTextFor('en') },
      '../lib/store': { useStore, requestSettingsSection() {} },
      '../lib/ipc': {
        api: {
          getModelReadiness: async () => ({ ready: true }),
          writeClipboard: async (value: string) => { clipboard.push(value); return { ok: true } },
        },
      },
      '../lib/icons': { Icon: () => null }, '../lib/brand': { BrandIcon: () => null, providerBrand: () => 'fixture' },
      './ui': { Button, Input: (p: any) => React.createElement('input', p) },
      './settings/shared': { CLOUD_PROVIDER_PRESETS: [], LOCAL_RUNTIME_PRESETS: [], newProviderId: () => 'p', providerPresetNeedsApiKey: () => true },
      './onboarding-model': { ...onboardingModel, readOnboardingDraft: () => ({ mode: opts.mode, step: 'guide' }), saveOnboardingDraft() {} },
      './models/EngineChoice': { EngineChoice: () => null }, './onboarding/Field': { Field: () => null },
      './onboarding/QuickStartCard': { QuickStartCard: () => null }, './onboarding/AgentConnectCard': { AgentConnectCard: CardStub },
      './BrandMark': { BrandMark: () => null },
      '../lib/engine': { ENGINE_PROVIDER_ID: 'tensorfold', formatBytes: () => '16.0 GB', useEngine: () => ({ snapshot: { status: opts.engineStatus, installed: [], pulls: [] } }) },
      '../lib/engine-workspace': { engineBaseUrl },
      '../lib/full-workspace-layout': { savedFullWorkspaceLayout: () => 'chat', fullLayoutPreferenceReadable: () => true },
      '../lib/onboarding-landing': { finishOnboardingLanding: async () => {} },
      './onboarding/first-answer/FirstAnswerStep': { FirstAnswerStep: () => null },
      './onboarding/first-answer/MinimalSetupGuide': { MinimalSetupGuide: () => null },
      './onboarding/first-answer/model': firstModel, './onboarding/first-answer/transition': { openFirstAnswerDraft: async () => ({ preservedExistingDraft: false }) },
      '../lib/conversation-drafts': { conversationDraftsFor: () => ({}) }, '../lib/desktop-drafts': { desktopDraftPort: null },
    })

    const tree = h.render(() => Onboarding({ onDone() {} }))
    h.flush()
    await settle()
    const card = find(tree, (node) => node.type === CardStub)
    h.cleanup()
    return card
  }

  const minimalCard = await runCase({
    mode: 'minimal', activeProviderId: 'tensorfold', activeModel: 'mlx-community/Qwen3.5-2B-MLX-4bit',
    engineStatus: { state: 'ready', port: 9191, model: 'mlx-community/Qwen3.5-2B-MLX-4bit' },
  })
  assert.ok(minimalCard, 'Minimal onboarding guide renders AgentConnectCard')
  assert.equal(minimalCard.props.baseUrl, 'http://127.0.0.1:9191/v1')
  assert.equal(minimalCard.props.model, 'mlx-community/Qwen3.5-2B-MLX-4bit')
  assert.equal(minimalCard.props.serverReady, true)
  assert.equal(await minimalCard.props.onCopyCommand('tensorfold setup cursor --url http://127.0.0.1:9191/v1'), true)
  assert.deepEqual(clipboard, ['tensorfold setup cursor --url http://127.0.0.1:9191/v1'])

  for (const mode of ['minimal', 'full'] as const) {
    const mismatchCard = await runCase({
      mode,
      activeProviderId: 'tensorfold',
      activeModel: 'mlx-community/gemma-4-31B-it-4bit',
      engineStatus: { state: 'ready', port: 9191, model: 'mlx-community/Qwen3.5-2B-MLX-4bit' },
    })
    assert.ok(mismatchCard, `${mode} onboarding guide renders AgentConnectCard on selected/running mismatch`)
    assert.equal(mismatchCard.props.serverReady, false, `${mode} mode must not advertise ready when selected model differs from running model`)
    assert.equal(mismatchCard.props.baseUrl, null, `${mode} mode must not pair a different running endpoint URL with unselected running model`)
    assert.equal(mismatchCard.props.model, 'mlx-community/gemma-4-31B-it-4bit', `${mode} mode keeps the selected model in preview mode`)
  }

  const cloudWithRunningEngine = await runCase({
    mode: 'full',
    activeProviderId: 'cloud-provider-1',
    activeModel: 'remote-cloud-model-id',
    engineStatus: { state: 'ready', port: 9191, model: 'mlx-community/Qwen3.5-2B-MLX-4bit' },
  })
  assert.ok(cloudWithRunningEngine, 'Full mode with cloud active still reflects a running local engine cleanly')
  assert.equal(cloudWithRunningEngine.props.serverReady, true)
  assert.equal(cloudWithRunningEngine.props.baseUrl, 'http://127.0.0.1:9191/v1')
  assert.equal(cloudWithRunningEngine.props.model, 'mlx-community/Qwen3.5-2B-MLX-4bit')

  const cloudFullCard = await runCase({
    mode: 'full', activeProviderId: 'cloud-provider-1', activeModel: 'remote-cloud-model-id',
    engineStatus: { state: 'stopped', port: 0, model: null },
  })
  assert.ok(cloudFullCard, 'Full onboarding guide renders AgentConnectCard')
  assert.equal(cloudFullCard.props.baseUrl, null)
  assert.equal(cloudFullCard.props.model, null, 'Cloud provider model is never leaked into local setup --model')
  assert.equal(cloudFullCard.props.serverReady, false)
}

await testEngineApiPanelWiring()
await testOnboardingGuideWiring()
console.log('PASS EngineApiPanel and Onboarding live AgentConnectCard wiring')
