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
const remote = new Map<string, any>()
const effect = async (kind: string, input: any) => {
  if (kind === 'start') node.active = { id: input.deploymentId, commandId: input.commandId, state: 'ready', model: { repo: 'Example/Model', revision }, rank: 0,
    profileId: 'single', startedAt: 1, error: null, endpointReady: false, canaryPassed: false } as any
  if (kind === 'canary') Object.assign(node.active!, { canaryPassed: true, endpointReady: true })
  const row = { id: 'remote-' + kind, commandId: input.commandId, kind, phase: 'completed', step: 'finished', message: 'Synthetic receipt', createdAt: 1, updatedAt: 2 }
  remote.set(input.commandId, row)
  return row
}
const client: any = { baseUrl: 'https://synthetic.example.invalid', status: async () => structuredClone(node),
  admission: async () => ({ allowed: true, nodeId: 'node-a', requiredBytes: 2048, budgetBytes: 8000, reason: 'Synthetic fits', cached: true, profile }),
  start: (input: any) => effect('start', input), canary: (input: any) => effect('canary', input), stop: (input: any) => effect('stop', input),
  credentials: async () => ({ apiKey: 'synthetic_inference_credential', model: 'Example/Model' }),
  job: async (id: string) => [...remote.values()].find((row) => row.id === id), jobs: async () => [...remote.values()] }
const store = new ClusterWorkspaceStore({ profile: '/synthetic-root/profile', assertCurrent() {}, read: async () => structuredClone(data),
  write: async (next, guard) => { guard(); data = structuredClone(next) } })
const manager = new ClusterManager({ store, assertCurrent() {}, client: async () => client, sshStamp: async () => 'b'.repeat(64), invalidate: async () => {},
  reserve: () => ({ release() {} }), useEndpoint: async () => ({ providerId: 'synthetic-managed-provider' }), delay: async () => {} })
const plan = await manager.plan({ name: 'Synthetic plan', model: { repo: 'Example/Model', revision }, profileId: 'single',
  generation: { contextTokens: 8192, maxOutputTokens: 1024, temperature: 0.1 }, members: [{ hostId: 'host-a', hostRevision: 1, nodeId: 'node-a', rank: 0 }], transport: 'tcp' } as any)
await manager.begin('activate', { planId: plan.id, digest: plan.digest, commandId: 'synthetic-activate-command' }); await manager.settle()
const deploymentId = data.deployments[0].id
assert.equal(data.deployments[0].state, 'ready')

manager.options.client = async () => { throw new Error('Synthetic machine unreachable') }
await manager.begin('stop', { commandId: 'synthetic-stop-command', deploymentId }); await manager.settle()
assert.equal(data.jobs.find((job) => job.kind === 'stop')!.phase, 'failed', 'the stop job itself failed')
assert.equal(data.remote.some((row) => row.kind === 'stop'), false, 'no stop was sent')
assert.equal(data.deployments[0].state, 'ready', 'a stop that sent nothing leaves the deployment running')
assert.equal(data.deployments[0].endpoint?.ready, true)
assert.equal(await manager.idle(), false, 'the still-running deployment keeps its machines busy')
console.log('PASS cluster operations: a stop that never reached a machine does not mark its deployment failed')
