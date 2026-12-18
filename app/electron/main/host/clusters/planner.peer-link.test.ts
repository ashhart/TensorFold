import assert from 'node:assert/strict'
import { buildClusterPlan } from './planner'

const now = 100_000
const revision = 'a'.repeat(40)
const profile: any = { id: 'replicated', title: 'Synthetic replica profile', mode: 'replicated-speed-up', platform: 'darwin', arch: 'arm64', ranks: 4, transports: ['tcp', 'thunderbolt-rdma'], modelTypes: ['qwen3_5'], poolsWeights: false, requiresFabric: false, engineVersion: '1.0.12', formats: ['mlx-q4g64'], settingsSchema: 1, admission: 'native-json-v1', checkpoint: 'immutable-manifest-v1', linkDiagnostics: 'native-json-v1', health: 'native-json-v1' }
const names = ['a', 'b', 'c', 'd']
const peerOf = [1, 0, 3, 2]
const ports = [[8700, 8701], [8701, 8700], [8702, 8703], [8703, 8702]]
// Four ranks paired 0<->1 and 2<->3 over one RDMA device per machine.
const input: any = { name: 'Synthetic paired plan', model: { repo: 'Example/Model', revision }, profileId: profile.id, generation: { contextTokens: 8192, maxOutputTokens: 1024, temperature: 0.1 }, transport: 'thunderbolt-rdma',
  members: names.map((name, rank) => ({ hostId: `host-${name}`, hostRevision: 1, nodeId: `node-${name}`, rank, link: { peer: peerOf[rank], device: 'rdma0', via: `10.1.1.${peerOf[rank] + 1}`, port: ports[rank][0], peerPort: ports[rank][1], name: rank < 2 ? 'pair-01' : 'pair-23' } })) }
const hosts: any[] = input.members.map((member: any) => ({ id: member.hostId, revision: 1, nodeId: member.nodeId, state: 'ready', token: 'synthetic_management_credential_'.repeat(3), label: member.hostId, role: 'headless' }))
const proof = (peer: string, devices = ['rdma0']) => ({ transport: 'thunderbolt-rdma', available: true, verified: true, checkedAt: now - 10, devices, message: 'Synthetic byte receipt', proof: { id: `proof-${peer}`, peerNodeId: `node-${peer}`, bytes: 4096, matched: true, generation: 'synthetic' } })
const nodes: any[] = input.members.map((member: any, rank: number) => ({ protocol: 1, nodeId: member.nodeId, version: '1', platform: 'darwin', arch: 'arm64', observedAt: now, totalMemoryBytes: 10_000, freeMemoryBytes: 8000, engine: { available: true, version: '1.0.12', profiles: [structuredClone(profile)], reason: null }, models: [], links: [proof(names[peerOf[rank]])], active: null }))
const options = { hosts, now: () => now, client: async (host: any) => {
  const index = hosts.indexOf(host)
  return { status: async () => structuredClone(nodes[index]), admission: async () => ({ allowed: true, nodeId: host.nodeId, requiredBytes: 4096, budgetBytes: 8000, reason: 'Synthetic fits', cached: true, profile: structuredClone(profile) }) } as any
} }
const linkBlocked = (plan: any) => plan.blockers.some((value: string) => value.includes('verify the selected data link'))

let plan = await buildClusterPlan(input, options)
assert.deepEqual(plan.blockers, [])
assert.equal(plan.stageAllowed, true)

// Rank 0 selected rank 1 as its peer, but its only byte proof is with rank 2.
nodes[0].links = [proof('c')]
plan = await buildClusterPlan(input, options)
assert.equal(linkBlocked(plan), true, 'a proof to a different member does not verify the selected link')
assert.equal(plan.stageAllowed, false)

// A proof to the selected peer on the selected device is accepted even when another link is listed first.
nodes[0].links = [proof('b', ['rdma9']), proof('b')]
plan = await buildClusterPlan(input, options)
assert.deepEqual(plan.blockers, [])
assert.equal(plan.stageAllowed, true)

// The selected peer on another device only is still refused.
nodes[0].links = [proof('b', ['rdma9'])]
plan = await buildClusterPlan(input, options)
assert.equal(linkBlocked(plan), true)

console.log('PASS cluster planner: each rank needs a data-link proof to its own selected peer on its selected device')
