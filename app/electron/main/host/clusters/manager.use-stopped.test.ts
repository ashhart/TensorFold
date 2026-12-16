import assert from 'node:assert/strict'
import { ClusterManager } from './manager'

const revision = 'a'.repeat(40)
const deployment: any = {
  id: 'dep-1', name: 'Synthetic endpoint', state: 'ready', endpoint: { ready: true, baseUrl: 'https://synthetic.example.invalid/v1' },
  plan: { model: { repo: 'Example/Model', revision }, profileId: 'single', members: [{ hostId: 'host-a', rank: 0 }] },
}
let data: any = { hosts: [{ id: 'host-a' }], deployments: [deployment] }
const active = { id: 'dep-1', canaryPassed: true, state: 'ready', model: { repo: 'Example/Model', revision }, rank: 0, profileId: 'single', endpointReady: true }
let onCredentials = () => {}
const client: any = {
  baseUrl: 'https://synthetic.example.invalid',
  status: async () => ({ active }),
  credentials: async () => { onCredentials(); return { apiKey: 'synthetic-inference-key', model: 'Example/Model' } },
}
const promoted: any[] = []
const manager = new ClusterManager({
  store: { get: async () => structuredClone(data) } as any, assertCurrent() {}, client: async () => client,
  sshStamp: async () => '', invalidate: async () => {}, reserve: () => ({ release() {} }),
  useEndpoint: async (value) => { promoted.push(value); return { providerId: 'cluster:dep-1' } },
})

// A stop job settles while the remote credentials are being read.
onCredentials = () => { data = { ...data, deployments: [{ ...deployment, state: 'stopped', endpoint: null }] } }
await assert.rejects(() => manager.use('dep-1'), /Reconcile and pass its inference canary/)
assert.equal(promoted.length, 0, 'a stopped deployment is never promoted to a provider')

// The deployment is removed during the same window.
data = { hosts: [{ id: 'host-a' }], deployments: [deployment] }
onCredentials = () => { data = { ...data, deployments: [] } }
await assert.rejects(() => manager.use('dep-1'), /Reconcile and pass its inference canary/)
assert.equal(promoted.length, 0)

data = { hosts: [{ id: 'host-a' }], deployments: [deployment] }
onCredentials = () => {}
assert.deepEqual(await manager.use('dep-1'), { providerId: 'cluster:dep-1' })
assert.deepEqual(promoted, [{ id: 'dep-1', label: 'Synthetic endpoint', baseUrl: 'https://synthetic.example.invalid/v1', apiKey: 'synthetic-inference-key', model: 'Example/Model' }])

console.log('cluster manager use: an endpoint that stopped or vanished during the credential read is not promoted')
