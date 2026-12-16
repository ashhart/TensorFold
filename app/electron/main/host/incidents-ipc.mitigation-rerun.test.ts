// Run: node electron/main/host/incidents-ipc.mitigation-rerun.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as missions from '../../agent/missions'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./incidents-ipc.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const unused = (...names: string[]) => Object.fromEntries(names.map(name => [name, () => { throw new Error(`unexpected call to ${name}`) }]))
const store: any = {
  incidents: [], missions: [],
  settings: { providers: [], activeProviderId: null, activeModel: 'model-a', uiPreferences: {} },
}
const handlers = new Map<string, (...args: any[]) => Promise<any>>()
const modules: Record<string, unknown> = {
  '../../agent/response-language': unused('selectedResponseLocale'),
  'node:crypto': { randomUUID },
  '../../agent/loop': unused('runAgent'),
  '../../agent/missions': missions,
  '../../agent/security': unused('assertProviderEndpoint', 'auditPreview'),
  './provider-runtime': { selectedProviderAccountId: () => null },
  '../state': { store },
  './audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  './ipc': { handle: (channel: string, fn: (...args: any[]) => Promise<any>) => { handlers.set(channel, fn) } },
  './persistence': { persistIncidents() {}, persistMissions() {} },
  './workspace': unused('resolveWorkspaceCwd'),
  './public-config-policy': unused('sanitizeIncidentCreate', 'sanitizeIncidentPatch'),
}
const module = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => {
  if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
  return modules[id]
}, module, module.exports)

let outcome: (mission: any) => any = () => { throw new Error('no outcome') }
const replaceMission = (next: any) => {
  store.missions = store.missions.map((mission: any) => mission.id === next.id ? next : mission)
  return next
}
module.exports.registerIncidentIpc({
  effectiveContextLimit: () => 100_000,
  fullToolContext: () => ({}),
  applyEventToThread() {},
  replaceMission,
  getMission: (id: string) => store.missions.find((mission: any) => mission.id === id),
  runMission: async (mission: any) => { replaceMission(outcome(mission)) },
  emitIncident() {},
})
const execute = handlers.get('incidents:executeMitigation')!
const flush = () => new Promise(resolve => setImmediate(resolve))
const incident = (id: string) => ({
  id, title: 'Synthetic outage', severity: 'high', status: 'investigating', cwd: '/synthetic-root', summary: '', createdAt: 1, updatedAt: 1,
  scan: { status: 'done' }, timeline: [] as any[], mitigations: [{ id: 'mitigation-a', text: 'Restart the synthetic worker.', status: 'approved' }],
})

store.incidents = [incident('failed-incident'), incident('cancelled-incident'), incident('paused-incident'), incident('applied-incident')]
const mitigation = (id: string) => store.incidents.find((item: any) => item.id === id).mitigations[0]

outcome = (mission) => missions.failMission(mission, 'Synthetic step failed.')
await execute(null, 'failed-incident', 'mitigation-a')
await flush()
assert.equal(mitigation('failed-incident').missionId, undefined, 'a failed mission frees the mitigation')
outcome = (mission) => missions.completeMission(mission, 'Synthetic change applied.')
await execute(null, 'failed-incident', 'mitigation-a')
await flush()
assert.equal(mitigation('failed-incident').status, 'applied', 'the user can run the mitigation again after a failure')

outcome = (mission) => missions.cancelMission(mission)
await execute(null, 'cancelled-incident', 'mitigation-a')
await flush()
assert.equal(mitigation('cancelled-incident').missionId, undefined, 'a cancelled mission frees the mitigation')

outcome = (mission) => missions.pauseMission(mission, 'Synthetic pause.')
await execute(null, 'paused-incident', 'mitigation-a')
await flush()
assert.ok(mitigation('paused-incident').missionId, 'a paused mission can still resume, so it keeps the mitigation')
await assert.rejects(() => execute(null, 'paused-incident', 'mitigation-a'), /already being executed/)

outcome = (mission) => missions.completeMission(mission, 'Synthetic change applied.')
await execute(null, 'applied-incident', 'mitigation-a')
await flush()
assert.equal(mitigation('applied-incident').status, 'applied')
console.log('PASS incidents-ipc: a failed or cancelled mitigation mission can be run again')
