import assert from 'node:assert/strict'
import { reconcileClusterOperation } from '../../../electron/main/host/clusters/operations'
import { createClusterClient } from './client'
import { clusterMembersMatch, clusterPhaseLabel, newClusterCommand, shortDigest } from './display'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const empty = { revision: 1, hosts: [], plans: [], jobs: [], deployments: [] }
const reconciles: unknown[] = []
const api = { clusterReconcile: async (input: unknown) => { reconciles.push(input); return empty }, clusterStop: async () => empty }
const client = createClusterClient({ clusterWorkspace: async () => empty })
const hooks = harness()
const cards = load('src/components/clusters/ClusterCards.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../ui': { Button: 'button' }, '../../lib/ipc': { api },
  '../../lib/engine': { formatBytes: (value: number) => `${value} bytes` }, './display': { clusterMembersMatch, clusterPhaseLabel, newClusterCommand, shortDigest },
})
const plan = { id: 'plan', members: [{ hostId: 'host', hostRevision: 1, nodeId: 'node', rank: 0 }] }

function host(deploymentState: string, phase: string, running: boolean) {
  const state: any = { ...structuredClone(empty), remote: [], plans: [plan],
    jobs: [{ id: 'job', commandId: 'command', kind: 'activate', phase, hostIds: ['host'], planId: 'plan', deploymentId: 'deployment', step: 'start', message: '', createdAt: 1, updatedAt: 1, cancelRequested: false }],
    deployments: [{ id: 'deployment', name: 'Synthetic deployment', plan, state: deploymentState, endpoint: null, createdAt: 1, updatedAt: 1, error: null }] }
  const manager: any = { running: new Map(running ? [['job', {}]] : []), options: { store: { get: async () => state, transaction: async (change: (value: unknown) => void) => change(state) } } }
  return { state, refusal: reconcileClusterOperation(manager, { deploymentId: 'deployment' }).then(() => null, (error: Error) => error.message) }
}
const card = (state: string) => hooks.render(() => cards.ClusterDeploymentCard({ deployment: { id: 'deployment', name: 'Synthetic deployment', state, endpoint: null, error: null }, client, busy: false }))
const reconcile = (tree: unknown) => find(tree, (node) => node.type === 'button' && text(node) === 'Reconcile')

for (const [state, phase, running] of [['ready', 'completed', false], ['failed', 'failed', false], ['preparing', 'running', true], ['starting', 'running', true]] as const) {
  assert.match(await host(state, phase, running).refusal ?? '', /reconcile|settle/, `the host refuses to reconcile a ${state} deployment`)
  assert.equal(reconcile(card(state)), undefined, `Reconcile is not offered for a ${state} deployment, which the host always refuses`)
}

const review = host('needs-review', 'needs-review', false)
assert.equal(await review.refusal, null, 'the host reconciles a deployment that needs review')
assert.equal(review.state.deployments[0].state, 'failed')
await reconcile(card('needs-review')).props.onClick()
await settle()
assert.deepEqual(reconciles, [{ deploymentId: 'deployment' }], 'a deployment that needs review can still be reconciled')
assert.ok(find(card('ready'), (node) => node.type === 'button' && text(node) === 'Stop'), 'a ready deployment still offers Stop')
console.log('Deployment Reconcile is offered only when the host can reconcile it')
