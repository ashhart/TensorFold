import assert from 'node:assert/strict'
import { harness, load, settle } from '../reading/reading-test-harness'

type Deferred = { promise: Promise<any>; resolve(value: unknown): void }
function deferred(): Deferred {
  let resolve!: (value: unknown) => void
  const promise = new Promise<any>((yes) => { resolve = yes })
  return { promise, resolve }
}
const initial = () => ({
  defaultExecutionTarget: 'local',
  controller: { enabled: false, lastError: null },
  remoteControl: { enabled: false, serverName: 'Desk', allowLan: false, bindHost: '127.0.0.1', port: 8765, lastStartedAt: null, lastClientAt: null, lastError: null },
  remoteClient: { serverUrl: 'https://orchestrator.example.test/', authToken: 'pairing-a', lastConnectedAt: null, lastError: null },
  remoteOrchestrators: [] as any[],
})

function mount() {
  const hooks = harness(), commits: any[] = [], tests: { input: any; result: Deferred }[] = [], enables: Deferred[] = []
  let draft: any = initial()
  const api = {
    getControllerStatus: async () => null, getSecurityControls: async () => null, getRemoteStatus: async () => null,
    testRemoteClient: (input: unknown) => { const result = deferred(); tests.push({ input, result }); return result.promise },
    enableController: () => { const result = deferred(); enables.push(result); return result.promise },
  }
  const { useRemoteSecurity } = load('src/components/settings/useRemoteSecurity.ts', { react: hooks.hooks, '../../lib/ipc': { api } })
  let view: any
  const render = () => { view = hooks.render(() => useRemoteSecurity({ draft, commit }, async () => ({}))); hooks.flush(); return view }
  function commit(next: unknown) { commits.push(next); draft = next; render() }
  const edit = (patch: Record<string, unknown>) => commit({ ...draft, ...patch })
  render()
  return { hooks, commits, tests, enables, render, edit, draft: () => draft, view: () => view }
}

const toggled = mount()
const testing = toggled.view().testRemoteClient()
assert.equal(toggled.tests[0].input.serverUrl, 'https://orchestrator.example.test/')
toggled.edit({ defaultExecutionTarget: 'orchestrator' })
toggled.tests[0].result.resolve({ ok: true, snapshot: { serverName: 'Lab orchestrator' } }); await testing; await settle()
const saved = toggled.commits.at(-1)
assert.equal(saved.defaultExecutionTarget, 'orchestrator', 'A change made during the connection test is not reverted')
assert.equal(saved.remoteOrchestrators.length, 1, 'The tested Orchestrator is still saved')
assert.equal(saved.remoteOrchestrators[0].serverUrl, 'https://orchestrator.example.test')
assert.equal(saved.remoteOrchestrators[0].authToken, 'pairing-a')
assert.equal(typeof saved.remoteClient.lastConnectedAt, 'number', 'The tested client records its connection')
assert.equal(toggled.view().remoteTest?.ok, true, 'An unchanged client shows its successful test')
toggled.hooks.cleanup()

const added = mount()
const addedTest = added.view().testRemoteClient()
const other = { id: 'orch_other', name: 'Other', serverUrl: 'https://other.example.test', authToken: 'pairing-b', enabled: true, lastConnectedAt: null, lastError: null, createdAt: 1, updatedAt: 1 }
added.edit({ remoteOrchestrators: [other] })
added.tests[0].result.resolve({ ok: true }); await addedTest; await settle()
assert.deepEqual(added.commits.at(-1).remoteOrchestrators.map((host: any) => host.serverUrl), ['https://other.example.test', 'https://orchestrator.example.test'], 'An Orchestrator added during the test is kept')
added.hooks.cleanup()

const retargeted = mount()
const retargetedTest = retargeted.view().testRemoteClient()
retargeted.edit({ remoteClient: { ...retargeted.draft().remoteClient, serverUrl: 'https://typed-later.example.test' } })
retargeted.tests[0].result.resolve({ ok: false, error: 'Synthetic unreachable host' }); await retargetedTest; await settle()
const kept = retargeted.commits.at(-1).remoteClient
assert.equal(kept.serverUrl, 'https://typed-later.example.test', 'A URL typed during the test is kept')
assert.equal(kept.lastError, null, 'The old URL result is not recorded against the new URL')
assert.equal(retargeted.view().remoteTest, null, 'The old URL failure is not shown under the new URL')
retargeted.hooks.cleanup()

// An old success must not appear under a URL or token typed while it was pending.
for (const field of ['serverUrl', 'authToken'] as const) {
  const moved = mount()
  const movedTest = moved.view().testRemoteClient()
  moved.edit({ remoteClient: { ...moved.draft().remoteClient, [field]: field === 'serverUrl' ? 'https://typed-later.example.test' : 'pairing-new' } })
  moved.tests[0].result.resolve({ ok: true, snapshot: { serverName: 'Old orchestrator', activeThreadIds: [] } }); await movedTest; await settle()
  assert.equal(moved.view().remoteTest, null, `An old success is not shown after ${field} changed`)
  assert.equal(moved.commits.at(-1).remoteClient.lastConnectedAt, null, `An old success is not recorded after ${field} changed`)
  moved.hooks.cleanup()
}

const failed = mount()
const failedTest = failed.view().testRemoteClient()
failed.tests[0].result.resolve({ ok: false, error: 'Synthetic unreachable host' }); await failedTest; await settle()
assert.equal(failed.commits.at(-1).remoteClient.lastError, 'Synthetic unreachable host', 'An unchanged client still records its failure')
assert.equal(failed.view().remoteTest?.error, 'Synthetic unreachable host', 'An unchanged client shows its failed test')
failed.edit({ remoteClient: { ...failed.draft().remoteClient, authToken: 'pairing-new' } })
assert.equal(failed.view().remoteTest, null, 'A shown result is withdrawn once the token it tested is replaced')
const retest = failed.view().testRemoteClient()
failed.tests[1].result.resolve({ ok: true }); await retest; await settle()
assert.equal(failed.view().remoteTest?.ok, true, 'Testing the new token shows its own result')
failed.hooks.cleanup()

const enabled = mount()
const enabling = enabled.view().enableController()
enabled.edit({ defaultExecutionTarget: 'orchestrator' })
enabled.enables[0].resolve({ canCapture: true, message: '' }); await enabling; await settle()
assert.equal(enabled.commits.at(-1).defaultExecutionTarget, 'orchestrator', 'Enabling the Controller does not revert newer settings')
assert.equal(enabled.commits.at(-1).controller.enabled, true)
enabled.hooks.cleanup()
console.log('Remote client tests and Controller enablement commit onto the newest settings draft')
