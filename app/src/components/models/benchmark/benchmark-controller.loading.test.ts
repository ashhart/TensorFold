import assert from 'node:assert/strict'
import { createBenchmarkController, type BenchmarkPort } from './benchmark-controller'
import { fixtureRun } from './benchmark-test-fixtures'

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>((done) => { resolve = done }); return { promise, resolve } }
type Run = ReturnType<typeof fixtureRun>
const finished = fixtureRun({ id: 'benchmark_finished_fixture', state: 'complete', revision: 5 })
let statusWait: ReturnType<typeof deferred<Run | null>> | null = null
let copyOk = true
const calls: string[] = []
const port: BenchmarkPort = {
  status: async () => { calls.push('status'); return statusWait ? statusWait.promise : null },
  history: async () => { calls.push('history'); return [finished] },
  start: async () => { throw new Error('not used') },
  cancel: async () => false,
  export: async () => { calls.push('export'); return { saved: true } },
  copy: async () => { calls.push('copy'); return { ok: copyOk } },
}

for (const act of ['copy', 'export', 'failed copy'] as const) {
  const published: boolean[] = []
  const controller = createBenchmarkController(port, (state) => published.push(state.loading))
  await controller.refresh()
  assert.equal(controller.snapshot().selected?.id, finished.id, 'the saved result is open with no active run')
  assert.equal(controller.snapshot().loading, false)
  statusWait = deferred<Run | null>()
  const refreshing = controller.refresh()
  assert.equal(controller.snapshot().loading, true, 'Refresh results starts loading')
  copyOk = act !== 'failed copy'
  await (act === 'export' ? controller.export() : controller.copy())
  assert.equal(calls.at(-1), act === 'export' ? 'export' : 'copy', `${act} runs while the refresh is pending`)
  statusWait.resolve(fixtureRun({ id: finished.id, state: 'complete', revision: 1 })); statusWait = null
  await refreshing
  assert.equal(controller.snapshot().loading, false, `${act} during a refresh does not leave the drawer loading`)
  assert.equal(published.at(-1), false, `${act} publishes the cleared loading state to the drawer`)
  assert.equal(controller.snapshot().selected?.revision, finished.revision, 'the superseded read still cannot publish its stale status')
  assert.equal(controller.snapshot().action, null)
  if (act === 'failed copy') assert.match(controller.snapshot().error, /benchmark action failed/)
  const reads = calls.filter((call) => call === 'status').length
  await controller.refresh()
  assert.equal(calls.filter((call) => call === 'status').length, reads + 1, 'Refresh results works again afterwards')
  assert.equal(controller.snapshot().loading, false)
  assert.equal(controller.snapshot().error, '')
  controller.dispose()
}

copyOk = true
const idle = createBenchmarkController(port, () => {})
await idle.refresh()
await idle.copy()
assert.equal(idle.snapshot().loading, false, 'an action with no pending refresh leaves loading cleared')
assert.match(idle.snapshot().notice, /copied/)
idle.dispose()
console.log('Copy or export during a benchmark refresh no longer leaves the drawer stuck loading.')
