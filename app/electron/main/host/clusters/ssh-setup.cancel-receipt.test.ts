// Run: node electron/main/host/clusters/ssh-setup.cancel-receipt.test.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { createClusterSshSetup, type ClusterBootstrapRecord } from './ssh-setup'
import { ClusterWorkspaceStore, emptyClusterState } from './store'

const bytes = Buffer.from('module.exports = { synthetic: true };')
const bundle = { bytes, sha256: createHash('sha256').update(bytes).digest('hex'), version: '1' as const, entry: 'cluster-node.js' as const }
const report = {
  platform: 'linux', arch: 'arm64', home: '/synthetic-root/user', uid: 1001, nodePath: '/synthetic-root/bin/node', nodeVersion: '22.23.2',
  enginePath: '/synthetic-root/bin/tensorfold-native', engineVersion: 'TensorFold 1.0.12', supervisor: 'systemd-user', serviceReady: true,
  lingering: true, homeOwned: true, serviceExists: false, unsafeExisting: false, existing: null,
}
const host: any = { id: 'synthetic-host', hostName: 'synthetic.example.invalid', port: 22, user: 'synthetic', identityFiles: [], origin: 'manual', createdAt: 1, updatedAt: 1 }

async function cancelDuringStartWrite() {
  let data: any = emptyClusterState()
  const store = new ClusterWorkspaceStore({ profile: '/synthetic-root/profile', assertCurrent() {}, read: async () => structuredClone(data), write: async (next) => { data = structuredClone(next) } })
  const controller = new AbortController(), mutations: string[] = []
  const session: any = {
    host: structuredClone(host), onClosed: () => () => {}, forwardLoopback: async () => { throw new Error('No forwarding in setup tests') },
    exec: async (command: string, options: any = {}) => { if (options.input !== undefined) mutations.push(command); return { code: 0, stdout: JSON.stringify(report), stderr: '' } },
  }
  const setup = createClusterSshSetup({
    profileRoot: () => '/synthetic-root/profile', getSshHost: async () => host, sessionForHost: async () => session, agentBundle: async () => bundle,
    now: () => 1_000, newId: () => 'synthetic-preview', delay: async () => {},
    persistPreview: record => store.savePreview(record.preview, record as unknown as Record<string, unknown>),
    loadPreview: async id => (await store.getPreview(id))?.internal as unknown as ClusterBootstrapRecord ?? null,
    markApplied: async (id, commandId, result) => { await store.markPreview(id, commandId, result); if (result.state === 'applying') controller.abort() },
    verifyAgent: async () => { throw new Error('No enrollment in this test') },
  })
  const preview = await setup.preview({ sshHostId: host.id, port: 8766 })
  await assert.rejects(setup.apply({ previewId: preview.id, digest: preview.digest, commandId: 'synthetic-command-0001', signal: controller.signal }), /cancellation/)
  assert.deepEqual(mutations, [], 'a cancelled setup never reaches the remote install')
  const receipt = data.previews.find((row: any) => row.public.id === preview.id)
  // The preview's review window is long over, so a later preview prunes every receipt that has an outcome.
  await store.savePreview({ ...preview, id: 'later-preview', sshHostId: 'other-host', expiresAt: Date.now() + 600_000 }, {})
  return { state: receipt.state, kept: data.previews.some((row: any) => row.public.id === preview.id) }
}

const cancelled = await cancelDuringStartWrite()
assert.equal(cancelled.state, 'needs-review', 'a cancel during the durable start write still records an outcome')
assert.equal(cancelled.kept, false, 'the settled receipt no longer holds one of the limited preview slots')

console.log('PASS cluster SSH setup: a cancel during the durable start write leaves a reviewable receipt, not one stuck applying')
