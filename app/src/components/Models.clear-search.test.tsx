import assert from 'node:assert/strict'
import * as hubFailure from '../../shared/hub-failure'
import { orderFavoritesFirst } from '../lib/favorite-models'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

const snapshot = { status: { state: 'idle', available: true, model: null, totalMemoryBytes: 1e11, memoryLimitBytes: 7e10 }, installed: [], pulls: [], hubCache: '/synthetic/cache', suggestions: [] }
const searches: Array<{ query: string; resolve: (hits: unknown) => void; reject: (error: Error) => void }> = []
const api = { engineSearch: (query: string) => new Promise((resolve, reject) => { searches.push({ query, resolve, reject }) }), enginePreflight: async () => ({ verdict: 'ready' }) }
const state = { view: { name: 'models' }, settings: { desktopOnboardingComplete: true, uiPreferences: { locale: 'en' } }, threads: [], status: {}, setNotice: () => {}, newChat: async () => {} }
const useStore = Object.assign((select: (value: typeof state) => unknown) => select(state), { getState: () => state })
const panels = ['EngineRuntimePanel', 'EngineApiPanel', 'LearningPanel', 'WorkersPanel', 'ModelRecommendationPanel', 'ModelDetailsDrawer', 'ModelComparisonPanel', 'ModelsDrawer', 'DownloadCentre']
const hooks = harness()
const { Models } = load('src/components/Models.tsx', {
  ...Object.fromEntries(panels.map((name) => [`./models/${name}`, { [name]: name }])),
  react: { ...hooks.hooks, useCallback: (callback: unknown) => callback }, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../../shared/hub-failure': hubFailure, './clusters/ClusterWorkspace': { ClusterWorkspace: 'cluster' }, '../lib/store': { useStore }, '../lib/ipc': { api },
  '../lib/engine': { ENGINE_PROVIDER_ID: 'tensorfold', useEngine: () => ({ snapshot }), refreshEngine: async () => {}, loadEngineModel: async () => ({}) },
  '../lib/favorite-models': { useFavoriteModels: () => ({ favorites: [], ready: true, error: null, isFavorite: () => false, toggle: () => true }), orderFavoritesFirst },
  './ui': { Button: 'button', Input: 'input' }, '../lib/icons': { Icon: 'icon' }, './models/ModelRows': { HubRow: 'hub', InstalledRow: 'installed' },
  '../lib/learning': { useLearning: () => ({ snapshot: {} }), learningBusy: () => false }, './models/workers': { isLocalWorker: () => false },
  '../lib/model-recommendation': { recommendEngineModel: () => ({ status: 'ready', hardwareLabel: 'Synthetic Mac', selected: null }) }, './onboarding-model': { shouldShowOnboarding: () => false },
  './models/download-display': { isDownloadPending: () => false, downloadStateLabel: () => '' }, './settings/ModelFoldersSettings': { ModelFoldersSettings: 'folders' },
  '../lib/turn-stats-line': { repoDisplayName: (name: string) => name }, './models/benchmark/ModelBenchmarkDrawer': { ModelBenchmarkDrawer: 'benchmark' },
})
const render = () => { const tree = hooks.render(() => { const outer = Models({}); return outer.type(outer.props) }); hooks.flush(); return tree }
const panel = () => find(render(), (node) => node.props?.id === 'local-panel-Discover')
async function search(query: string) {
  find(panel(), (node) => node.type === 'input' && node.props['aria-label'] === 'Search Hugging Face').props.onChange({ target: { value: query } })
  find(panel(), (node) => node.type === 'form').props.onSubmit({ preventDefault() {} }); await settle()
}
const results = (tree: unknown) => find(tree, (node) => typeof node.props?.title === 'string' && node.props.title.startsWith('Results for'))
const hits = (tree: unknown) => String(results(tree)?.props.title ?? '')
const clear = () => { const action = results(panel()).props.action; assert.equal(text(action), 'Clear search'); action.props.onClick() }
render(); await settle()
await search('qwen'); searches[0].resolve([{ repo: 'fixture/qwen' }]); await settle()
assert.match(hits(render()), /Results for “qwen”/)
await search('llama'); clear()
searches[1].resolve([{ repo: 'fixture/llama' }]); await settle()
let tree = render()
assert.equal(hits(tree), '', 'A search that finishes after Clear search does not bring its results back')
assert.equal(find(tree, (node) => node.type === 'hub'), undefined)
assert.equal(find(tree, (node) => node.props?.role === 'alert'), undefined)
await search('gemma'); searches[2].resolve([{ repo: 'fixture/gemma' }]); await settle()
assert.match(hits(render()), /Results for “gemma”/, 'a search that is not cleared still shows its results')
await search('mistral'); clear()
searches[3].reject(new Error('Synthetic hub failure')); await settle()
tree = render()
assert.equal(find(tree, (node) => node.props?.role === 'alert'), undefined, 'nor does a cleared search report its late failure')
assert.equal(hits(tree), '')
assert.deepEqual(searches.map((entry) => entry.query), ['qwen', 'llama', 'gemma', 'mistral'])
console.log('PASS Clear search stays cleared when an earlier Hugging Face search answers late')
