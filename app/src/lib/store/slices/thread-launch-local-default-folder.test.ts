import assert from 'node:assert/strict'
import { load } from '../../../components/reading/reading-test-harness'
import { assertThreadMemoryTransport, parseThreadMemoryPolicy } from '../../../../shared/thread-memory-policy'
import { modelDisplayName, resolveProviderModel } from '../../provider-accounts'
import { owningRemoteHostIdForTicket, remoteHostIdForProject, remoteHostIdForThread } from '../shared/remote-host'
import { mergeThreadEventPatch, mergeThreadLists, mergeThreadRecord } from '../shared/merge'
import { clearPendingAgentEvents, drainPendingAgentEvents, projectedHostId, projectionOriginsMatch, quarantineProjectionCollision, queuePendingAgentEvent } from '../shared/proxy-state'
import { BUSY_RUN, threadStatusFromRun } from '../types'

const provider = { id: 'local-api', kind: 'local', name: 'Local API', models: ['fixture'], baseUrl: 'http://127.0.0.1:9/v1', apiKey: '' }
const remoteProject = { id: 'remote-project', name: 'Remote', cwd: '/srv/remote-app', executionTarget: 'orchestrator', orchestratorId: 'studio', createdAt: 1, updatedAt: 1 }
const ssh = { kind: 'ssh', hostId: 'build-box', path: '/srv/app' }
const noop = () => {}

// Mounts the real threads slice on a minimal store; only the host calls are fakes.
function mount() {
  const api = { configureThread: async () => {}, setThreadWorkspace: async () => ({}), setThreadMemoryPolicy: async () => ({}) }
  const { threadsSlice } = load('src/lib/store/slices/threadsSlice.ts', {
    '../../../../shared/thread-memory-policy': { assertThreadMemoryTransport, parseThreadMemoryPolicy },
    '../../ipc': { api },
    '../../provider-accounts': { modelDisplayName, resolveProviderModel },
    '../shared/app-actions': {
      addInflightAppAction: noop, cancelThreadRunApi: noop, deleteInflightAppAction: noop, guideThreadRunApi: noop, isInflightAppAction: noop,
      isAppActionApplied: noop, markAppActionApplied: noop, startThreadRunApi: async () => ({ runId: 'run-1' }),
      createThreadForProject: async (_get: unknown, cwd: string, kind: string, projectId: string | null) => {
        const remoteHostId = projectId ? 'studio' : null
        return { thread: { id: `thread-${cwd}`, title: '', kind, cwd, projectId, timeline: [], apiMessages: [], createdAt: 1, updatedAt: 1 }, remoteHostId }
      },
    },
    '../shared/remote-host': { owningRemoteHostIdForTicket, remoteHostIdForProject, remoteHostIdForThread },
    '../shared/merge': { mergeThreadEventPatch, mergeThreadLists, mergeThreadRecord },
    '../shared/model-policy': { applyProjectModel: noop, projectDefaults: noop, runErrorMessage: String, selectedAccountId: () => null },
    '../shared/proxy-state': { clearPendingAgentEvents, drainPendingAgentEvents, projectedHostId, projectionOriginsMatch, quarantineProjectionCollision, queuePendingAgentEvent },
    '../types': { BUSY_RUN, threadStatusFromRun },
  })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  const get = () => state
  state = {
    settings: { providers: [provider], defaultCwd: '/work/local-app', remoteOrchestrators: [{ id: 'studio', enabled: true, name: 'Studio' }] },
    projects: [remoteProject], threads: [], status: {},
    saveSettings: async (next: any) => { state = { ...state, settings: next } },
  }
  Object.assign(state, threadsSlice(set, get))
  return { launch: (input: any) => state.launch({ text: 'Fix the build', providerId: provider.id, model: 'fixture', approvalMode: 'suggest', ...input }), state: () => state }
}

// An SSH launch runs in a folder on the SSH host; the local default folder stays as it was.
const overSsh = mount()
assert.equal((await overSsh.launch({ cwd: ssh.path, workspace: ssh })).ok, true)
assert.equal(overSsh.state().settings.defaultCwd, '/work/local-app')
assert.equal(overSsh.state().settings.activeModel, 'fixture', 'the chosen model is still remembered')

// A launch in an Orchestrator project runs in that host's project folder.
const onOrchestrator = mount()
assert.equal((await onOrchestrator.launch({ cwd: remoteProject.cwd, projectId: remoteProject.id })).ok, true)
assert.equal(onOrchestrator.state().settings.defaultCwd, '/work/local-app')

// A local launch still remembers its folder.
const local = mount()
assert.equal((await local.launch({ cwd: '/work/other' })).ok, true)
assert.equal(local.state().settings.defaultCwd, '/work/other')
assert.equal((await local.launch({ cwd: '/work/third', workspace: { kind: 'local', path: '/work/third' } })).ok, true)
assert.equal(local.state().settings.defaultCwd, '/work/third')

console.log('threads slice: SSH and Orchestrator launches keep the local default folder')
