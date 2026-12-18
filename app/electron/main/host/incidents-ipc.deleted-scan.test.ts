// Run: node electron/main/host/incidents-ipc.deleted-scan.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./incidents-ipc.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const unused = (...names: string[]) => Object.fromEntries(names.map(name => [name, () => { throw new Error(`unexpected call to ${name}`) }]))
const provider = { id: 'provider-a', name: 'Provider A', kind: 'openai', baseUrl: 'https://provider.invalid', models: ['model-a'] }
const store: any = {
  incidents: [], missions: [],
  settings: { providers: [provider], activeProviderId: 'provider-a', activeModel: 'model-a', uiPreferences: {} },
}
let release: () => void = () => {}
const handlers = new Map<string, (...args: any[]) => Promise<any>>()
const modules: Record<string, unknown> = {
  '../../agent/response-language': { selectedResponseLocale: () => 'en' },
  'node:crypto': { randomUUID },
  '../../agent/loop': {
    runAgent: async (opts: any) => {
      await new Promise<void>(resolve => { release = resolve })
      opts.thread.timeline.push({ id: 'answer', kind: 'assistant', text: 'Synthetic findings.' })
    },
  },
  '../../agent/missions': unused('createMission', 'startMission'),
  '../../agent/security': { assertProviderEndpoint() {}, auditPreview: (value: string) => value },
  './provider-runtime': { selectedProviderAccountId: () => null },
  '../state': { store },
  './audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  './ipc': { handle: (channel: string, fn: (...args: any[]) => Promise<any>) => { handlers.set(channel, fn) } },
  './persistence': { persistIncidents() {}, persistMissions() {} },
  './workspace': { resolveWorkspaceCwd: async (cwd: string) => cwd },
  './public-config-policy': unused('sanitizeIncidentCreate', 'sanitizeIncidentPatch'),
}
const module = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => {
  if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
  return modules[id]
}, module, module.exports)

const emitted: string[] = []
module.exports.registerIncidentIpc({
  effectiveContextLimit: () => 100_000,
  fullToolContext: () => ({}),
  applyEventToThread() {},
  replaceMission: unused('replaceMission').replaceMission,
  getMission: unused('getMission').getMission,
  runMission: unused('runMission').runMission,
  emitIncident: (incident: any) => { emitted.push(incident.id) },
})
const incident = (id: string) => ({
  id, title: 'Synthetic outage', severity: 'sev2', status: 'investigating', cwd: '/synthetic-root', summary: '',
  createdAt: 1, updatedAt: 1, scan: { status: 'idle' }, timeline: [] as any[], mitigations: [] as any[],
})
const flush = () => new Promise(resolve => setImmediate(resolve))

async function outlivesDelete(channel: string) {
  store.incidents = [incident('gone'), incident('kept')]
  emitted.length = 0
  const pending = handlers.get(channel)!(null, 'gone')
  const settled = pending.then(() => 'resolved', (error: any) => String(error?.message ?? error))
  await flush()
  await handlers.get('incidents:delete')!(null, 'gone')
  const before = emitted.length
  release()
  assert.equal(await settled, 'Incident not found.', `${channel} reports the deleted incident instead of returning it`)
  assert.equal(emitted.length, before, `${channel} does not push the deleted incident back to the renderer`)
  assert.deepEqual(store.incidents.map((item: any) => item.id), ['kept'])
}

await outlivesDelete('incidents:scan')
await outlivesDelete('incidents:postmortem')

store.incidents = [incident('live')]
emitted.length = 0
const scan = handlers.get('incidents:scan')!(null, 'live')
await flush()
release()
const scanned = await scan
assert.equal(scanned.scan.status, 'done')
assert.equal(scanned.scan.findings, 'Synthetic findings.')
assert.deepEqual(emitted, ['live', 'live'], 'a live scan still emits its start and its result')

const postmortem = handlers.get('incidents:postmortem')!(null, 'live')
await flush()
release()
assert.equal((await postmortem).postmortem, 'Synthetic findings.')
assert.equal(store.incidents[0].postmortem, 'Synthetic findings.')
console.log('PASS incidents-ipc: a scan or postmortem that outlives its incident does not bring it back')
