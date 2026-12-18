import assert from 'node:assert/strict'
import * as onboarding from './onboarding-model'
import * as firstModel from './onboarding/first-answer/model'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

const saved: any[] = [], discovered: unknown[][] = [], fetched: any[] = []
const settings = { desktopMode: 'full', providers: [], activeProviderId: null, activeModel: null, uiPreferences: { locale: 'en' } }
const state = { settings, saveSettings: async (next: unknown) => { saved.push(next) }, setView() {} }
const useStore = Object.assign((selector: (input: typeof state) => unknown) => selector(state), { getState: () => ({ ...state, threads: [] }), setState() {} })
const api = {
  discoverLocalProvider: async (...args: unknown[]) => { discovered.push(args); return { found: true, models: ['qwen-local'] } },
  fetchModels: async (provider: any) => { fetched.push({ ...provider }); return [] },
  getModelReadiness: async () => ({ ready: false }),
}
const hooks = harness()
const { Onboarding } = load('src/components/Onboarding.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../lib/preferences/useFlowText': { useFlowText: () => ({ t: (key: string) => key, authored: (value: string) => value, known: () => true, locale: 'en' }) },
  '../lib/store': { useStore, requestSettingsSection() {} }, '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' },
  '../lib/brand': { BrandIcon: 'brand', providerBrand: () => 'fixture' }, './ui': { Button: 'button', Input: 'input' },
  './settings/shared': { CLOUD_PROVIDER_PRESETS: [], LOCAL_RUNTIME_PRESETS: [], newProviderId: () => 'local-new', providerPresetNeedsApiKey: () => true },
  './onboarding-model': { ...onboarding, readOnboardingDraft: () => ({ mode: 'full', step: 'connect' }), saveOnboardingDraft() {} },
  './models/EngineChoice': { EngineChoice: 'engine-choice' }, './onboarding/Field': { Field: 'field' }, './onboarding/QuickStartCard': { QuickStartCard: 'quick-start-card' }, './onboarding/AgentConnectCard': { AgentConnectCard: 'agent-connect-card' }, '../lib/engine-workspace': { engineBaseUrl: () => null }, './BrandMark': { BrandMark: 'brand-mark' },
  '../lib/engine': { ENGINE_PROVIDER_ID: 'tensorfold', formatBytes: () => '0 B', useEngine: () => ({ snapshot: null }) },
  '../lib/full-workspace-layout': { savedFullWorkspaceLayout: () => 'chat', fullLayoutPreferenceReadable: () => true }, '../lib/onboarding-landing': { finishOnboardingLanding() {} },
  './onboarding/first-answer/FirstAnswerStep': { FirstAnswerStep: 'first-answer' }, './onboarding/first-answer/MinimalSetupGuide': { MinimalSetupGuide: 'minimal-guide' },
  './onboarding/first-answer/model': firstModel, './onboarding/first-answer/transition': { openFirstAnswerDraft() {} },
  '../lib/conversation-drafts': { conversationDraftsFor() {} }, '../lib/desktop-drafts': { desktopDraftPort: null },
})
const step = () => { const tree = hooks.render(() => Onboarding({ onDone() {} })); hooks.flush(); const node = find(tree, (entry) => typeof entry.props?.onPickLocal === 'function'); assert.ok(node, 'connect step is rendered'); return node.props }
const cloud = { key: 'cloud', label: 'Cloud', desc: 'Cloud API', auth: 'api-key', provider: { name: 'Cloud', transport: 'chat-completions', baseUrl: 'https://cloud.invalid/v1', models: ['cloud-model'] } }
const ollama = { key: 'ollama', label: 'Ollama', desc: 'Local', defaultPort: '11434', defaultApiKey: 'ollama', defaultModels: ['fallback-model'], source: 'ollama' }

step().onPickCloud(cloud)
step().onApiKeyChange('typed-cloud-key')
assert.equal(step().apiKey, 'typed-cloud-key')
step().onPickLocal(ollama)
await settle()
assert.deepEqual(discovered, [['ollama', undefined, undefined]], 'Automatic local discovery does not send the cloud key typed earlier')
const local = step()
assert.equal(local.mode, 'local'); assert.equal(local.apiKey, '', 'The hidden key field is cleared for a local runtime')
local.onConnect()
await settle()
assert.equal(fetched.length, 1)
assert.equal(fetched[0].apiKey, 'ollama', 'The local model list is requested with the runtime default key')
assert.equal(saved.length, 1)
const provider = saved[0].providers[0]
assert.equal(provider.kind, 'local'); assert.equal(provider.baseUrl, 'http://127.0.0.1:11434/v1')
assert.equal(provider.apiKey, 'ollama', 'The saved local provider keeps the runtime default key, not the cloud key')
assert.deepEqual(provider.models, ['qwen-local'])
console.log('PASS choosing a local runtime after typing a cloud key neither probes nor saves the local provider with that key')
