import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { load, settle } from '../components/reading/reading-test-harness'
import type { EngineEvent, EngineSnapshot } from './types'
import type { EngineView } from './engine'

type Deferred = { resolve: (value: EngineSnapshot) => void; reject: (error: Error) => void }
type Engine = { useEngine: () => EngineView; refreshEngine: (hard?: boolean) => Promise<void> }

const installed = (...repos: string[]) => repos.map((repo) => ({ repo })) as EngineSnapshot['installed']
const snapshot = (repos: string[], state: string, hubCache = '/fixture/hub') => ({
  status: { state, model: null }, performance: null, installed: installed(...repos), pulls: [], suggestions: [], hubCache,
}) as unknown as EngineSnapshot

// Fresh engine module per scenario: controlled snapshot requests, captured push callback, in-memory store.
function fixture() {
  const requests: Array<Deferred & { kind: string }> = []
  const request = (kind: string) => new Promise<EngineSnapshot>((resolve, reject) => { requests.push({ kind, resolve, reject }) })
  let push: (event: EngineEvent) => void = () => assert.fail('the engine did not subscribe to pushes')
  const other = { id: 'fixture-other', models: ['fixture-other-model'] }
  let state: any = { settings: { providers: [{ id: 'tensorfold', models: ['Fixture/Old'] }, other] } }
  const useStore = { getState: () => state, setState: (next: any) => { state = { ...state, ...(typeof next === 'function' ? next(state) : next) } } }
  const engine = load(fileURLToPath(new URL('./engine.ts', import.meta.url)), {
    react: { useSyncExternalStore: (_subscribe: unknown, getSnapshot: () => unknown) => getSnapshot() },
    './ipc': { api: { engineSnapshot: () => request('snapshot'), engineRefresh: () => request('refresh'), onEngineEvent: (callback: typeof push) => { push = callback } } },
    './store': { useStore },
    './engine-format': { VERDICT_BADGES: {}, canDownload: () => false, engineStateLabel: () => '', formatBytes: () => '', pullPercent: () => 0 },
  }) as Engine
  const models = () => state.settings.providers.find((p: { id: string }) => p.id === 'tensorfold').models
  const otherIsUnchanged = () => assert.equal(state.settings.providers.find((p: { id: string }) => p.id === other.id), other)
  return { engine, requests, push: (event: EngineEvent) => push(event), models, otherIsUnchanged }
}

async function hydrated() {
  const f = fixture()
  assert.equal(f.engine.useEngine().snapshot, null)
  f.requests[0].resolve(snapshot(['Fixture/Old'], 'starting'))
  await settle()
  assert.deepEqual(f.engine.useEngine().snapshot?.installed, installed('Fixture/Old'), 'initial hydration publishes')
  assert.deepEqual(f.models(), ['Fixture/Old'])
  return f
}

// engine_refresh_cannot_roll_back_newer_push_or_refresh: pushes during a refresh outlive its older response.
{
  const f = await hydrated()
  const refresh = f.engine.refreshEngine()
  f.push({ kind: 'installed', installed: installed('Fixture/New') })
  f.push({ kind: 'status', status: { state: 'ready', model: 'Fixture/New' } } as EngineEvent)
  f.requests[1].resolve(snapshot(['Fixture/Old'], 'starting', '/fixture/hub-refreshed'))
  await refresh
  const view = f.engine.useEngine()
  assert.deepEqual(view.snapshot?.installed, installed('Fixture/New'))
  assert.equal(view.snapshot?.status.state, 'ready')
  assert.equal(view.snapshot?.hubCache, '/fixture/hub-refreshed', 'fields nobody pushed still come from the refresh')
  assert.deepEqual(f.models(), ['Fixture/New'])
  f.otherIsUnchanged()
}

// A newer refresh wins whichever response arrives last, and a stale failure never marks its view.
for (const stale of ['resolve', 'reject'] as const) {
  const f = await hydrated()
  const older = f.engine.refreshEngine()
  const newer = f.engine.refreshEngine()
  f.requests[2].resolve(snapshot(['Fixture/B'], 'ready'))
  await newer
  if (stale === 'resolve') f.requests[1].resolve(snapshot(['Fixture/A'], 'stopped'))
  else f.requests[1].reject(new Error('Synthetic stale refresh failure'))
  await older
  const view = f.engine.useEngine()
  assert.deepEqual(view.snapshot?.installed, installed('Fixture/B'), `stale ${stale}`)
  assert.equal(view.snapshot?.status.state, 'ready')
  assert.equal(view.error, null)
  assert.deepEqual(f.models(), ['Fixture/B'])
  f.otherIsUnchanged()
}

// Controls: ordinary and hard refreshes publish, a current failure is visible, and pushes stay observable.
{
  const f = await hydrated()
  const ordinary = f.engine.refreshEngine()
  f.requests[1].resolve(snapshot(['Fixture/Old', 'Fixture/Two'], 'ready'))
  await ordinary
  assert.deepEqual(f.engine.useEngine().snapshot?.installed, installed('Fixture/Old', 'Fixture/Two'))
  assert.deepEqual(f.models(), ['Fixture/Old', 'Fixture/Two'])
  const hard = f.engine.refreshEngine(true)
  assert.equal(f.requests[2].kind, 'refresh')
  f.requests[2].resolve(snapshot(['Fixture/Three'], 'stopped'))
  await hard
  assert.deepEqual(f.engine.useEngine().snapshot?.installed, installed('Fixture/Three'))
  assert.deepEqual(f.models(), ['Fixture/Three'])
  const failing = f.engine.refreshEngine()
  f.requests[3].reject(new Error('Synthetic current failure'))
  await failing
  assert.equal(f.engine.useEngine().error, 'Synthetic current failure')
  assert.deepEqual(f.engine.useEngine().snapshot?.installed, installed('Fixture/Three'))
  f.push({ kind: 'performance', performance: { tokensPerSecond: 7 } } as unknown as EngineEvent)
  f.push({ kind: 'pull', pull: { repo: 'Fixture/Pull', state: 'downloading' } } as unknown as EngineEvent)
  assert.deepEqual(f.engine.useEngine().snapshot?.performance, { tokensPerSecond: 7 })
  assert.deepEqual(f.engine.useEngine().snapshot?.pulls, [{ repo: 'Fixture/Pull', state: 'downloading' }])
  f.otherIsUnchanged()
}

// Control: download progress during a refresh keeps its pulls, while the refreshed installed list still applies.
{
  const f = await hydrated()
  const refresh = f.engine.refreshEngine()
  f.push({ kind: 'pull', pull: { repo: 'Fixture/Pull', state: 'downloading' } } as unknown as EngineEvent)
  f.requests[1].resolve(snapshot(['Fixture/Old', 'Fixture/Folder'], 'starting'))
  await refresh
  assert.deepEqual(f.engine.useEngine().snapshot?.pulls, [{ repo: 'Fixture/Pull', state: 'downloading' }])
  assert.deepEqual(f.engine.useEngine().snapshot?.installed, installed('Fixture/Old', 'Fixture/Folder'))
  assert.deepEqual(f.models(), ['Fixture/Old', 'Fixture/Folder'])
}

console.log('engine refresh: older responses never roll back newer pushes or newer refreshes')
