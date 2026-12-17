import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(new URL('./controller-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const store = { settings: { activeModel: 'model-a', controller: { enabled: false, lastError: null } } as any }
const handlers = new Map<string, Function>(), events: string[] = []
const refreshes: Array<{ channel: string; settings: any }> = []
const modules: Record<string, unknown> = {
  '../../../agent/controller': { buildControllerStatus: () => ({}), captureControllerSnapshot: async () => ({}), requestControllerAccess: () => ({ supported: true, canCapture: true, accessibilityTrusted: true, message: '' }) },
  '../../../agent/connector-spine': { recordConnectorInteraction: (value: unknown) => value },
  '../../../agent/security': { auditPreview: String, redactSettings: (settings: unknown) => JSON.parse(JSON.stringify(settings)) },
  '../../../store': { saveSettings: async () => { events.push('save') } },
  '../../state': { store },
  '../audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  '../ipc': { handle: (name: string, action: Function) => handlers.set(name, action) },
  '../persistence': { persistSettings() {} },
  '../renderer-events': { sendToRenderer: (channel: string, settings: unknown) => { events.push('refresh'); refreshes.push({ channel, settings }) } },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id], loaded, loaded.exports)
loaded.exports.registerControllerIpc({ appName: 'TFQ', rememberConnectorEvents() {} })

await handlers.get('controller:enable')!({})
assert.equal(store.settings.controller.enabled, true)
assert.deepEqual(events, ['save', 'refresh'], 'the renderer is refreshed after the enable is saved')
assert.equal(refreshes[0].channel, 'desktop:modeChanged')
assert.equal(refreshes[0].settings.controller.enabled, true, 'the renderer settings now carry the enabled Controller')
assert.equal(refreshes[0].settings.activeModel, 'model-a')
console.log('PASS controller:enable refreshes renderer settings so a later full save keeps Controller enabled')
