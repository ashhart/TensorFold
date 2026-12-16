import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import * as missions from '../../agent/missions'

const output = ts.transpileModule(readFileSync(new URL('./job-control-runtime.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const stub: any = new Proxy(function () {}, { get: (_target, key) => key === '__esModule' ? false : stub, apply: () => stub })
const imports: Record<string, unknown> = {
  'node:crypto': await import('node:crypto'),
  '../../agent/missions': missions,
  '../state': { store: {} },
  './audit': { requireSecurityRole() {}, auditEvent: async () => {} },
  './local-pr-runtime': { createLocalPrRuntime: () => ({}) },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? stub, loaded, loaded.exports)

let mission: any = missions.createMission({ title: 'Synthetic', objective: 'Synthetic objective', projectId: null })
mission = { ...mission, status: 'running' }
const controller = new AbortController(), finished: string[] = []
const runtime = loaded.exports.createJobControlRuntime({
  handle: () => {},
  getMission: () => mission,
  replaceMission: (next: any) => { mission = next; return next },
  activeJob: () => ({ id: 'job-1' }),
  finishJob: (_job: unknown, status: string) => { finished.push(status) },
  missionAborters: new Map([[mission.id, controller]]),
})

const failed = await runtime.setMissionStatusLocal(mission.id, 'failed', 'Operator marked it failed.')
assert.equal(failed.status, 'failed')
assert.deepEqual(finished, ['failed'])
assert.equal(controller.signal.aborted, true, 'a mission marked failed stops its running pass, like paused, cancelled and completed')

console.log('job control: marking a running mission failed aborts its live controller')
