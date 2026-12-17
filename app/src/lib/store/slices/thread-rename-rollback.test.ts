import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision } from '../shared/proxy-state'

// Mounts the real threads slice on a minimal store; only the host rename call is a fake.
function mount(rename: (id: string, title: string) => Promise<unknown>) {
  const unused = new Proxy({}, { get: (_target, name) => () => { throw new Error(`not used: ${String(name)}`) } })
  const { threadsSlice } = load('src/lib/store/slices/threadsSlice.ts', {
    '../../../../shared/thread-memory-policy': unused, '../../ipc': { api: { renameThread: rename } }, '../../provider-accounts': unused,
    '../shared/app-actions': unused, '../shared/remote-host': unused, '../shared/merge': unused, '../shared/model-policy': unused,
    '../shared/proxy-state': { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision }, '../types': unused,
  })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  state = { ...threadsSlice(set, () => state), threads: [{ id: 't', title: 'Saved title', updatedAt: 1, timeline: [] }], notice: null }
  return { state: () => state, title: () => state.threads[0].title }
}

// The host refuses renames for archived threads and non-operators, and then sends no thread update.
{
  const store = mount(async () => { throw new Error('Restore the archived thread before renaming it.') })
  await assert.rejects(store.state().renameThread('t', '  New title  '), /archived thread/)
  assert.equal(store.title(), 'Saved title', 'a refused rename puts the saved title back')
}

// A newer title that arrives while the refused save is in flight is kept.
{
  let fail!: (error: Error) => void
  const store = mount(() => new Promise((_resolve, reject) => { fail = reject }))
  const pending = store.state().renameThread('t', 'First try')
  assert.equal(store.title(), 'First try', 'the new title shows while it saves')
  store.state().threads[0] = { ...store.state().threads[0], title: 'Pushed title' }
  fail(new Error('refused'))
  await assert.rejects(pending, /refused/)
  assert.equal(store.title(), 'Pushed title')
}

// Accepted renames keep the trimmed title, and an empty title still saves as Untitled.
{
  const saved: string[] = []
  const store = mount(async (_id, title) => { saved.push(title) })
  await store.state().renameThread('t', '  Renamed  ')
  assert.equal(store.title(), 'Renamed')
  await store.state().renameThread('t', '   ')
  assert.equal(store.title(), 'Untitled')
  assert.deepEqual(saved, ['Renamed', 'Untitled'])
}

console.log('threads: a refused rename restores the saved title')
