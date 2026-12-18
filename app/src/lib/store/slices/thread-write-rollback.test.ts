import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision } from '../shared/proxy-state'

// Mounts the real threads slice on a minimal store; host calls are fakes held open until the test refuses them.
function mount() {
  let fail!: (error: Error) => void
  const held = () => new Promise<never>((_resolve, reject) => { fail = reject })
  const unused = new Proxy({}, { get: (_target, name) => () => { throw new Error(`not used: ${String(name)}`) } })
  const { threadsSlice } = load('src/lib/store/slices/threadsSlice.ts', {
    '../../../../shared/thread-memory-policy': unused, '../../provider-accounts': unused,
    '../../ipc': { api: { setThreadWorkspace: held, patchThread: held, setThreadProject: held } },
    '../shared/app-actions': unused, '../shared/remote-host': unused, '../shared/merge': unused,
    '../shared/model-policy': { projectDefaults: (project: any) => ({ cwd: project?.cwd ?? '', workspace: project?.workspace ?? null }) },
    '../shared/proxy-state': { projectedHostId, projectionOriginsMatch, quarantineProjectionCollision }, '../types': unused,
  })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  state = { ...threadsSlice(set, () => state), notice: null, settings: { defaultCwd: '' },
    projects: [{ id: 'p2', name: 'Other', cwd: '/projects/other', workspace: null }],
    threads: [{ id: 't', title: 'Task', cwd: '/projects/app', workspace: null, projectId: 'p1', pinned: false, status: 'running', updatedAt: 1,
      timeline: [{ id: 'a', kind: 'assistant', text: 'Work' }] }] }
  // A streamed delta and a new item land on the thread while the write is in flight, as agent events do.
  const stream = () => {
    const t = state.threads[0]
    state = { ...state, threads: [{ ...t, updatedAt: 2, timeline: [{ ...t.timeline[0], text: 'Working on it' }, { id: 'b', kind: 'tool', state: 'running' }] }] }
  }
  return { state: () => state, thread: () => state.threads[0], stream, refuse: (message: string) => fail(new Error(message)) }
}

const streamedKept = (thread: any, label: string) => {
  assert.deepEqual(thread.timeline.map((item: any) => item.id), ['a', 'b'], `${label}: the streamed item stays`)
  assert.equal(thread.timeline[0].text, 'Working on it', `${label}: the streamed text stays`)
  assert.equal(thread.updatedAt, 2)
}

// The host refuses a workspace switch while the thread runs, which is when its events are streaming.
{
  const store = mount()
  const pending = store.state().setThreadWorkspace('t', null, '/projects/app-worktree')
  assert.equal(store.thread().cwd, '/projects/app-worktree')
  store.stream(); store.refuse('Stop the running thread before changing its workspace.')
  await assert.rejects(pending, /Stop the running thread/)
  streamedKept(store.thread(), 'workspace')
  assert.equal(store.thread().cwd, '/projects/app', 'the refused folder is put back')
}

// A refused pin (archived thread, non-operator) is undone the same way.
{
  const store = mount()
  const pending = store.state().patchThread('t', { pinned: true })
  store.stream(); store.refuse('refused')
  await assert.rejects(pending, /refused/)
  streamedKept(store.thread(), 'patch')
  assert.equal(store.thread().pinned, false)
}

// A refused project move puts the project and its folder back.
{
  const store = mount()
  const pending = store.state().setThreadProject('t', 'p2')
  assert.equal(store.thread().cwd, '/projects/other')
  store.stream(); store.refuse('refused')
  await assert.rejects(pending, /refused/)
  streamedKept(store.thread(), 'project')
  assert.equal(store.thread().projectId, 'p1')
  assert.equal(store.thread().cwd, '/projects/app')
}

// A value the host pushed while the write was in flight is not overwritten by the rollback.
{
  const store = mount()
  const pending = store.state().patchThread('t', { pinned: true })
  store.state().threads[0] = { ...store.thread(), pinned: false, title: 'Pushed' }
  store.refuse('refused')
  await assert.rejects(pending, /refused/)
  assert.equal(store.thread().title, 'Pushed')
  assert.equal(store.thread().pinned, false)
}

console.log('threads: a refused workspace, patch or project write keeps the events streamed while it was in flight')
