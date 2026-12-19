// Run: node electron/main/host/reconcile-after-restart.waiting-mitigation.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import * as jobs from '../../agent/jobs'
import * as missions from '../../agent/missions'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./reconcile-after-restart.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const store: any = { jobs: [], missions: [], incidents: [] }
let eventIds = 0
const modules: Record<string, unknown> = {
  '../../agent/jobs': jobs,
  '../../agent/missions': missions,
  './incidents-ipc': { newIncidentEventId: () => `synthetic-event-${++eventIds}` },
  '../state': { store },
}
const module = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => {
  if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
  return modules[id]
}, module, module.exports)
const { reconcileJobsAndMissionsAfterRestart, reconcileIncidentsAfterRestart } = module.exports

const mission = (title: string) => missions.startMission(missions.createMission({
  title, objective: 'Apply the approved synthetic mitigation.', cwd: '/synthetic-root', providerId: null, model: 'model-a',
  destructiveApprovalRequired: true, metadata: { allowMutations: true },
}))
const waiting = missions.requestMissionApproval(mission('Mitigate: waiting'), { callId: 'synthetic-call', title: 'Edit config', summary: 'Edit the synthetic config.' })
assert.equal(waiting.status, 'waiting_approval')
const running = mission('Mitigate: running')
const done = missions.completeMission(mission('Mitigate: done'))
store.missions = [waiting, running, done]

const mitigation = (id: string, missionId: string) => ({ id, text: `Synthetic mitigation ${id}.`, status: 'approved', missionId })
store.incidents = [{
  id: 'incident-a', title: 'Synthetic outage', severity: 'high', status: 'mitigating', cwd: '/synthetic-root', createdAt: 1, updatedAt: 1,
  scan: { status: 'done' }, timeline: [],
  mitigations: [mitigation('waiting', waiting.id), mitigation('running', running.id), mitigation('done', done.id)],
}]

let missionSaves = 0, incidentSaves = 0
reconcileJobsAndMissionsAfterRestart({ persistJobs() {}, persistMissions() { missionSaves++ } })
const byId = (id: string) => store.missions.find((item: any) => item.id === id)
assert.equal(byId(waiting.id).status, 'waiting_approval', 'precondition: the mission pass keeps a mission awaiting its approval')
assert.equal(byId(running.id).status, 'paused')
assert.equal(missionSaves, 1)

reconcileIncidentsAfterRestart({ persistIncidents() { incidentSaves++ } })
const [kept, interrupted, applied] = store.incidents[0].mitigations
assert.equal(kept.missionId, waiting.id, 'a mitigation whose mission still awaits its durable approval stays linked')
assert.equal(kept.status, 'approved')
assert.equal(interrupted.missionId, undefined, 'a mitigation whose mission was paused by the restart is freed to run again')
assert.equal(applied.status, 'applied')
const notes = store.incidents[0].timeline.map((event: any) => event.text)
assert.equal(notes.length, 1, 'only the interrupted mitigation gets the re-run note')
assert.match(notes[0], /interrupted by a restart/)
assert.equal(incidentSaves, 1)

console.log('PASS reconcile-after-restart: a mitigation mission awaiting its durable approval keeps its link after a restart')

// Resume the durable approval through the real launcher and shared mission replacement path.
store.threads = []
store.projects = []
store.settings = { providers: [], activeProviderId: null, activeModel: 'model-a' }
const handlers = new Map<string, (...args: any[]) => Promise<any>>()
const emitted: any[] = []
const never = new Proxy({}, { get: (_target, name) => () => { throw new Error(`Unexpected call ${String(name)}`) } })
const shared: Record<string, any> = {
  'node:crypto': await import('node:crypto'),
  '../../agent/jobs': jobs, '../../agent/missions': missions, '../state': { store },
  '../../store': never, '../../agent/security': never, '../../agent/secret-rotation': never,
  '../../agent/incognito': never, '../../agent/event-spine-host': never, '../../agent/trace': never,
  '../../agent/observer-hooks': never, './webhooks': never, './orchestration-events': never,
  './renderer-events': { fanOutHostEvent() {}, sendToRenderer: (_channel: string, inc: any) => emitted.push(structuredClone(inc)) },
  './persistence': { persistMissions() {}, persistIncidents: () => { incidentSaves++ } },
  '../../agent/response-language': never, '../../agent/loop': never,
  './provider-runtime': { selectedProviderAccountId: () => null },
  './audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  './ipc': { handle: (channel: string, fn: (...args: any[]) => Promise<any>) => handlers.set(channel, fn) },
  './workspace': never, './public-config-policy': never,
  '../../agent/provider-accounts': never,
  '../../agent/approval-policy': { approvalPolicyScope: () => ({}), requiresSavedApprovalPolicy: () => false },
  '../../agent/tools': never, './local-pr-runtime': { createLocalPrRuntime: () => ({}) },
  './mission-runtime': { assertMissionWorkspaceSupported() {} },
  './workspace-mutation-guard': { lexicalLocalWorkspaceKey: () => 'synthetic', canonicalLocalWorkspaceKey: async () => 'synthetic' },
  './job-control-approval-data': {
    assertRestoredApprovalOwnership() {}, restoredApprovalWorkspace: () => null, workspaceIdentity: () => 'synthetic',
    appendRestoredToolMessage: (thread: any, approval: any, output: string) => thread.apiMessages.push({ tool_call_id: approval.callId, content: output }),
  },
}
function loadHost(file: string) {
  const compiled = ts.transpileModule(readFileSync(new URL(file, import.meta.url), 'utf8'), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
  }).outputText
  const loaded = { exports: {} as any }
  new Function('require', 'module', 'exports', compiled)((id: string) => {
    if (!(id in shared)) throw new Error(`Unexpected import ${id}`)
    return shared[id]
  }, loaded, loaded.exports)
  return loaded.exports
}
const emitter = loadHost('./emit-helpers.ts').createEmitHelpers({
  remoteServer: () => ({ publish() {} }), spineHost: () => null, observerHub: () => ({}), persistMissions() {},
})
let finish!: () => void
let launched = 0
let terminal: (mission: any) => any = missions.completeMission
const runMission = async (mission: any) => {
  launched++
  await new Promise<void>(resolve => { finish = resolve })
  emitter.replaceMission(terminal(emitter.getMission(mission.id)))
}
loadHost('./incidents-ipc.ts').registerIncidentIpc({
  ...emitter, runMission, effectiveContextLimit: () => 1000, fullToolContext: () => ({}), applyEventToThread() {},
})
const execute = handlers.get('incidents:executeMitigation')!
const runtime = loadHost('./job-control-runtime.ts').createJobControlRuntime({
  ...emitter, handle() {}, runMission, aborters: new Map(), persistThreads() {}, persistMissions() {},
  workspaceMutationGuard: { reserveStart: () => ({ addWorkspaceKeys() {}, release() {} }) },
  executeTool: async () => ({ ok: true, output: 'Synthetic approved result.' }),
  isHighRiskTool: () => false, fullToolContext: () => ({}),
  resolvePersistedJobApproval: (callId: string, decision: any) => {
    const job = store.jobs.find((item: any) => item.pendingApprovals.some((a: any) => a.callId === callId))
    const mission = emitter.getMission(job.missionId)
    emitter.replaceMission(missions.resolveMissionApproval(mission, callId, decision))
    job.pendingApprovals = []
    return job
  },
})
const flush = () => new Promise(resolve => setImmediate(resolve))
for (const outcome of ['completed', 'failed', 'cancelled'] as const) {
  const resumed = missions.requestMissionApproval(mission(`Mitigate: ${outcome}`), { callId: outcome, title: 'Edit', summary: 'Synthetic edit.' })
  const inc: any = {
    id: `incident-${outcome}`, title: 'Synthetic incident', severity: 'high', status: 'mitigating', cwd: '/synthetic-root',
    createdAt: 1, updatedAt: 1, timeline: [], scan: { status: 'done' }, mitigations: [mitigation('mitigation-a', resumed.id)],
  }
  store.incidents = [inc]
  store.missions = [resumed]
  store.threads = [{ id: 'thread-a', cwd: '/synthetic-root', timeline: [], apiMessages: [] }]
  store.jobs = [{
    id: `job-${outcome}`, kind: 'mission', missionId: resumed.id,
    pendingApprovals: [{ callId: outcome, threadId: 'thread-a', tool: 'write_file', policy: { explanation: 'Synthetic edit.' } }],
  }]
  terminal = outcome === 'completed' ? missions.completeMission
    : outcome === 'failed' ? m => missions.failMission(m, 'Synthetic failure.') : missions.cancelMission
  reconcileJobsAndMissionsAfterRestart({ persistJobs() {}, persistMissions() {} })
  reconcileIncidentsAfterRestart({ persistIncidents() {} })
  await assert.rejects(() => execute(null, inc.id, 'mitigation-a'), /already being executed/)
  const before = launched
  assert.equal(await runtime.resolveDurableApprovalAfterRestart(outcome, 'allow'), true)
  assert.equal(launched, before + 1)
  assert.equal(emitter.getMission(resumed.id).status, 'running')
  await assert.rejects(() => execute(null, inc.id, 'mitigation-a'), /already being executed/)
  const saves: number = incidentSaves, sends = emitted.length
  emitter.replaceMission(missions.pauseMission(emitter.getMission(resumed.id)))
  assert.equal(inc.mitigations[0].missionId, resumed.id, 'paused missions retain the link for resume')
  assert.equal(incidentSaves, saves)
  assert.equal(emitted.length, sends)
  emitter.replaceMission(missions.startMission(emitter.getMission(resumed.id)))
  finish()
  await flush()
  assert.equal(incidentSaves, saves + 1, `${outcome} persists the incident`)
  assert.equal(emitted.length, sends + 1, `${outcome} emits the incident`)
  assert.equal(inc.mitigations[0].status, outcome === 'completed' ? 'applied' : 'approved')
  assert.equal(inc.mitigations[0].missionId, outcome === 'completed' ? resumed.id : undefined)
  assert.equal(inc.timeline.length, 1, 'one terminal note is recorded')
  emitter.replaceMission(emitter.getMission(resumed.id))
  assert.equal(incidentSaves, saves + 1, 'repeated terminal updates are idempotent')
  inc.mitigations[0].missionId = 'replacement-mission'
  inc.mitigations[0].status = 'approved'
  emitter.replaceMission(emitter.getMission(resumed.id))
  assert.equal(inc.mitigations[0].missionId, 'replacement-mission', 'stale outcomes preserve the new association')
  assert.equal(inc.mitigations[0].status, 'approved')
  assert.equal(incidentSaves, saves + 1)
  if (outcome !== 'completed') {
    inc.mitigations[0].missionId = undefined
    await execute(null, inc.id, 'mitigation-a')
    assert.notEqual(inc.mitigations[0].missionId, resumed.id, 'retry starts a new mission')
    finish()
    await flush()
  }
}
console.log('PASS restored mitigation: approval resumes once; completed, failed and cancelled missions settle durably')
