// Run: node electron/main/host/job-mission-core.archive-wait.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as jobs from '../../agent/jobs'

const options = { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true } }
const source = (name: string) => ts.transpileModule(readFileSync(fileURLToPath(new URL(name, import.meta.url)), 'utf8'), options).outputText
const unused = new Proxy({}, { get: (_target, name) => name === '__esModule' ? false : () => { throw new Error(`unexpected call to ${String(name)}`) } })

function load(code: string, modules: Record<string, unknown>, fallback?: unknown): any {
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', code)((id: string) => {
    if (id in modules) return modules[id]
    if (fallback) return fallback
    throw new Error(`Unexpected import ${id}`)
  }, module, module.exports)
  return module.exports
}

// mission-runtime's graph needs packages this harness lacks; its archive helpers are pure, so stub the rest.
const missionRuntime = load(source('./mission-runtime.ts'), {}, unused)
const store = {
  missions: [
    { id: 'paused-earlier', projectId: 'project-a', threadId: null },
    { id: 'live', projectId: null, threadId: 'thread-a' },
    { id: 'other-project', projectId: 'project-b', threadId: null },
  ],
  threads: [{ id: 'thread-a', projectId: 'project-a' }],
}
const { createJobMissionCore } = load(source('./job-mission-core.ts'), {
  '../../agent/jobs': jobs,
  './mission-runtime': missionRuntime,
  '../state': { store },
})
const core = createJobMissionCore({ persistJobs() {}, emitJob() {} })
const controllers = new Map<string, AbortController>()
for (const mission of store.missions) {
  const controller = new AbortController()
  controllers.set(mission.id, controller)
  core.runningMissions.add(mission.id)
  core.missionAborters.set(mission.id, controller)
}
// Pause aborted this mission before the archive; its executor is still unwinding and can still write.
controllers.get('paused-earlier')!.abort()

let settled = false
const archived = core.abortAndWaitMissionsForArchive({ projectId: 'project-a' }).then(() => { settled = true })
assert.equal(controllers.get('live')!.signal.aborted, true, 'the archive aborts the live mission it owns')
assert.equal(controllers.get('other-project')!.signal.aborted, false, 'another project keeps its mission')
core.runningMissions.delete('live')
await new Promise(resolve => setTimeout(resolve, 60))
assert.equal(settled, false, 'the archive waits for an already-aborted mission that is still running')
core.runningMissions.delete('paused-earlier')
await archived
assert.equal(settled, true)

let unrelatedSettled = false
await core.abortAndWaitMissionsForArchive({ threadId: 'thread-missing' }).then(() => { unrelatedSettled = true })
assert.equal(unrelatedSettled, true, 'an archive that owns no running mission returns at once')
core.runningMissions.delete('other-project')
console.log('PASS job-mission-core: an archive waits for every running mission it owns, aborted earlier or now')
