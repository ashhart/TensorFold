import assert from 'node:assert/strict'
import { ClusterWorkspaceStore, emptyClusterState } from './store'
import { ClusterManager } from './manager'
import type { ClusterNodeSnapshot } from '../../../../shared/cluster-workspace'

const token = 'synthetic_management_credential_'.repeat(3), revision = 'a'.repeat(40)
const profile: any = { id: 'single', title: 'Synthetic single profile', mode: 'single', platform: 'darwin', arch: 'arm64', ranks: 1, transports: ['tcp'],
  modelTypes: ['qwen3_5'], poolsWeights: false, requiresFabric: false, engineVersion: '1.0.12' }
const node: ClusterNodeSnapshot = { protocol: 1, nodeId: 'node-a', version: '1', platform: 'darwin', arch: 'arm64', observedAt: Date.now(),
  totalMemoryBytes: 10000, freeMemoryBytes: 8000, engine: { available: true, version: '1.0.12', profiles: [profile], reason: null },
  models: [{ repo: 'Example/Model', revision, modelType: 'qwen3_5', weightsBytes: 1024, memoryFloorBytes: 2048 }], links: [], active: null }
let data = emptyClusterState()
data.hosts = [{ id: 'host-a', revision: 1, label: 'Synthetic A', role: 'headless', connection: { kind: 'endpoint', url: 'https://synthetic.example.invalid' },
  token, sshStamp: null, nodeId: 'node-a', hasCredential: true, snapshot: structuredClone(node), state: 'ready', lastError: null, createdAt: 1, updatedAt: 1 } as any]
let hold: Promise<void> | null = null
let release = () => {}
let refuse = false
let sent = 0
const client: any = { baseUrl: 'https://synthetic.example.invalid',
  status: async () => { if (hold) await hold; if (refuse) throw new Error('Synthetic machine unreachable'); return structuredClone(node) },
  admission: async () => ({ allowed: true, nodeId: 'node-a', requiredBytes: 2048, budgetBytes: 8000, reason: 'Synthetic fits', cached: true, profile }),
  start: async () => { sent++; throw new Error('nothing may be sent') }, ensure: async () => { sent++; throw new Error('nothing may be sent') },
  job: async () => undefined, jobs: async () => [] }
const store = new ClusterWorkspaceStore({ profile: '/synthetic-root/profile', assertCurrent() {}, read: async () => structuredClone(data),
  write: async (next, guard) => { guard(); data = structuredClone(next) } })
const manager = new ClusterManager({ store, assertCurrent() {}, client: async () => client, sshStamp: async () => 'b'.repeat(64), invalidate: async () => {},
  reserve: () => ({ release() {} }), useEndpoint: async () => ({ providerId: 'synthetic-managed-provider' }), delay: async () => {} })
const plan = await manager.plan({ name: 'Synthetic plan', model: { repo: 'Example/Model', revision }, profileId: 'single',
  generation: { contextTokens: 8192, maxOutputTokens: 1024, temperature: 0.1 }, members: [{ hostId: 'host-a', hostRevision: 1, nodeId: 'node-a', rank: 0 }], transport: 'tcp' } as any)

// The cancel lands while the run waits for fresh admission, before any remote step is recorded.
for (const kind of ['ensure-model', 'activate'] as const) {
  hold = new Promise<void>((resolve) => { release = resolve })
  await manager.begin(kind, { planId: plan.id, digest: plan.digest, commandId: `synthetic-cancel-${kind}` })
  const id = data.jobs.find((job) => job.commandId === `synthetic-cancel-${kind}`)!.id
  const cancelling = manager.cancel(id)
  for (let tick = 0; tick < 20; tick++) await Promise.resolve()
  hold = null; release()
  await cancelling
  const job = data.jobs.find((row) => row.id === id)!
  assert.equal(job.phase, 'cancelled', `the ${kind} job cancelled before sending anything ends cancelled, not failed`)
  assert.equal(job.message, 'Cancelled before remote work was sent.')
  assert.equal(data.remote.some((row) => row.jobId === id), false)
}
assert.equal(sent, 0, 'no remote work was sent')

refuse = true
await manager.begin('activate', { planId: plan.id, digest: plan.digest, commandId: 'synthetic-refused-activate' }); await manager.settle()
const refused = data.jobs.find((job) => job.commandId === 'synthetic-refused-activate')!
assert.equal(refused.phase, 'failed', 'a run refused by fresh validation still fails')
await manager.reconcile({ jobId: refused.id })
const reconciled = data.jobs.find((job) => job.id === refused.id)!
assert.equal(reconciled.phase, 'failed', 'reconciling a job that was never cancelled and sent nothing still fails it')
assert.equal(reconciled.message, 'No remote step was recorded; inspect and review a fresh plan.')
console.log('PASS cluster operations: a job cancelled before any remote step stays cancelled')
