// Run: node electron/cluster-node/runtime.cancel-stop.test.ts
import assert from 'node:assert/strict'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { DiskNodeJournal } from './journal'
import { ClusterNodeRuntime } from './runtime'
import { FakeEngine, deferred, model, until } from './testing/fixture'

const root = await realpath(await mkdtemp(path.join(os.tmpdir(), 'cluster-node-cancel-stop-')))
try {
  const engine = new FakeEngine()
  engine.cached.add(engine.key(model))
  const runtime = new ClusterNodeRuntime(new DiskNodeJournal(root), engine)
  await runtime.initialize()
  const nodeId = (await runtime.state()).nodeId
  const launch = (deploymentId: string, commandId: string) => ({ deploymentId, commandId, expectedNodeId: nodeId, model, profileId: 'single-native', role: 'headless',
    generation: { contextTokens: 4096, maxOutputTokens: 64, temperature: 0 }, transport: 'tcp', rank: 0, worldSize: 1, links: [] })
  const finished = async (id: string) => {
    await until(async () => !['queued', 'running', 'reconciling'].includes((await runtime.state()).jobs.find(job => job.id === id)!.phase), `job ${id}`)
    return (await runtime.state()).jobs.find(job => job.id === id)!
  }

  const start = await runtime.accept('start', launch('deployment-one', 'start-command-one'))
  assert.equal((await finished(start.id)).phase, 'completed')

  const drain = deferred()
  engine.requestDrain = drain
  const stop = await runtime.accept('stop', { commandId: 'stop-command-one', expectedNodeId: nodeId, deploymentId: 'deployment-one' })
  await until(() => engine.stopCalls === 1, 'the owned process stop')
  await runtime.cancel(stop.id, { commandId: 'cancel-stop-command', expectedNodeId: nodeId })
  drain.resolve()
  engine.requestDrain = null

  const settled = await finished(stop.id)
  const state = await runtime.state()
  assert.equal(settled.phase, 'completed', 'a stop that stopped the process is not left for review by a late cancel')
  assert.equal(state.active?.state, 'stopped')

  const restart = await runtime.accept('start', launch('deployment-two', 'start-command-two'))
  assert.equal((await finished(restart.id)).phase, 'completed', 'the node still accepts a new deployment')
  await runtime.close()
} finally {
  await rm(root, { recursive: true, force: true })
}
console.log('PASS cluster node runtime: cancelling a stop that already stopped the process keeps the node usable')
