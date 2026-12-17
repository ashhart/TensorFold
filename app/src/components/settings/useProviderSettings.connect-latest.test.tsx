import assert from 'node:assert/strict'
import { harness, load, settle } from '../reading/reading-test-harness'

const provider = (id: string, models: string[], discoveredModels?: string[]) => ({ id, name: id, transport: 'chat-completions', auth: 'api-key', baseUrl: `https://${id}.example.test/v1`, apiKey: '', models, kind: 'local', ...(discoveredModels ? { discoveredModels } : {}) })

function mount() {
  const hooks = harness()
  const replies = new Map<string, (models: string[]) => void>()
  const saves: any[] = []
  let draft: any = { providers: [provider('node-a', ['alpha-1'], ['alpha-1']), provider('node-b', ['beta-1'], ['beta-1'])], defaultCwd: '/fixture/start' }
  const fetchModels = (p: any) => new Promise<string[]>((resolve) => replies.set(p.id, resolve))
  const { useProviderSettings } = load('src/components/settings/useProviderSettings.ts', {
    react: hooks.hooks, '../../lib/ipc': { api: { fetchModels } }, '../../lib/store': { useStore: { getState: () => ({ settings: null }) } },
    '../../lib/provider-discovery': {}, '../../lib/provider-setup-save': {},
    './shared': {
      CLOUD_PROVIDER_PRESETS: [{ key: 'fixture-cloud', provider: { name: 'Fixture' } }], LOCAL_RUNTIME_PRESETS: [{ key: 'fixture-local', label: 'Fixture' }],
      DEFAULT_PROVIDER_SETUP: { transportType: 'http', cloudKey: 'fixture-cloud', localRuntime: 'fixture-local' },
      newProviderId: () => 'fixture-new', patchSpendBudget: (current: unknown) => current, providerPresetNeedsApiKey: () => false,
    },
  })
  const commit = (next: any) => { draft = next; saves.push(next) }
  const setDraft = (next: any) => { draft = typeof next === 'function' ? next(draft) : next }
  const render = () => hooks.render(() => useProviderSettings({ draft, editDraft: setDraft, setDraft, commit, patch: (p: any) => commit({ ...draft, ...p }) }))
  return { replies, saves, render, get draft() { return draft }, set draft(next: any) { draft = next } }
}
const models = (draft: any, id: string) => draft.providers.find((p: any) => p.id === id)?.models

const both = mount()
let api = both.render()
const first = api.connect(both.draft.providers[0])
const second = api.connect(both.draft.providers[1])
both.replies.get('node-b')!(['beta-1', 'beta-2'])
await second; await settle(); api = both.render()
assert.deepEqual(models(both.draft, 'node-b'), ['beta-1', 'beta-2'])
both.replies.get('node-a')!(['alpha-1', 'alpha-2'])
await first; await settle(); api = both.render()
assert.deepEqual(models(both.draft, 'node-a'), ['alpha-1', 'alpha-2'])
assert.deepEqual(models(both.draft, 'node-b'), ['beta-1', 'beta-2'], 'A later Connect keeps the models another Connect saved')
assert.equal(api.conn['node-a'].state, 'ok')

const catalogue = (draft: any, id: string) => draft.providers.find((p: any) => p.id === id)?.discoveredModels
for (const order of [['node-a', 'node-b'], ['node-b', 'node-a']]) {
  const racing = mount()
  api = racing.render()
  const started = racing.draft.providers.map((p: any) => api.connect(p))
  const lists: Record<string, string[]> = { 'node-a': ['alpha-1', 'alpha-4'], 'node-b': ['beta-1', 'beta-4'] }
  for (const id of order) racing.replies.get(id)!(lists[id])
  await Promise.all(started); await settle(); api = racing.render()
  const saved = racing.saves[racing.saves.length - 1]
  for (const id of order) {
    const note = `Both replies before a render, ${order.join(' then ')}: ${id} keeps its update`
    assert.deepEqual(models(racing.draft, id), lists[id], note)
    assert.deepEqual(catalogue(racing.draft, id), lists[id], note)
    assert.deepEqual(models(saved, id), lists[id], `${note} in the final saved snapshot`)
    assert.deepEqual(catalogue(saved, id), lists[id], `${note} in the final saved snapshot`)
    assert.equal(api.conn[id].state, 'ok')
  }
}

const edited = mount()
api = edited.render()
const pending = api.connect(edited.draft.providers[0])
edited.draft = { ...edited.draft, defaultCwd: '/fixture/changed', providers: edited.draft.providers.map((p: any) => p.id === 'node-b' ? { ...p, apiKey: 'fixture-key' } : p) }
api = edited.render()
edited.replies.get('node-a')!(['alpha-1', 'alpha-3'])
await pending; await settle()
assert.equal(edited.draft.defaultCwd, '/fixture/changed', 'Settings changed during Connect are not reverted')
assert.equal(edited.draft.providers[1].apiKey, 'fixture-key', 'Another provider edited during Connect keeps its edit')
assert.deepEqual(models(edited.draft, 'node-a'), ['alpha-1', 'alpha-3'])

const removed = mount()
api = removed.render()
const leaving = api.connect(removed.draft.providers[0])
removed.draft = { ...removed.draft, providers: removed.draft.providers.filter((p: any) => p.id !== 'node-a') }
api = removed.render()
removed.replies.get('node-a')!(['alpha-1'])
await leaving; await settle()
assert.deepEqual(removed.draft.providers.map((p: any) => p.id), ['node-b'], 'A provider removed during Connect is not restored')

const empty = mount()
api = empty.render()
const none = api.connect(empty.draft.providers[0])
empty.replies.get('node-a')!([])
await none; await settle(); api = empty.render()
assert.equal(empty.saves.length, 0, 'An empty model list saves nothing')
assert.equal(api.conn['node-a'].state, 'error')
console.log('Provider Connect merges its model list into the latest settings draft')
