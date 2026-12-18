import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(new URL('./core-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const host = { id: 'host-1', label: 'Build box', hostName: 'build.example.test', user: 'dev', port: 22, identityFiles: [], origin: 'manual', createdAt: 1, updatedAt: 1 }
const key = { host: 'build.example.test', port: 22, keyType: 'ssh-ed25519', fingerprint: 'SHA256:synthetic', addedAt: 1 }
const base = { providers: [], activeModel: 'model-a', agentPresets: [], approvalRules: [], remoteControl: { enabled: false }, botControl: { telegram: { remote: null } }, whatsapp: {}, sshHosts: [] as unknown[], trustedSshHostKeys: [] as unknown[] }
const store = { settings: { ...base, sshHosts: [host], trustedSshHostKeys: [key] } as any, threads: [] as unknown[] }
const saved: any[] = [], handlers = new Map<string, Function>()
const same = <T>(value: T) => value
const modules: Record<string, unknown> = {
  '../state': { store },
  '../../store': { saveSettings: async (next: unknown) => { saved.push(next) }, vontraHomeDir: () => '/synthetic-root/profile', vontraPath: () => '/synthetic-root/profile', makeRemoteControlToken: () => 'token' },
  './ipc': { handle: (name: string, action: Function) => handlers.set(name, action) },
  '../../agent/serial-task-queue': { createSerialTaskQueue: () => ({ run: (_key: string, action: () => unknown) => action() }) },
  '../../agent/security': { mergeSettingsSecrets: (next: object) => ({ ...next }), redactSettings: same, auditPreview: String, isSecretMask: () => false, assertLocalProviderDiscoveryUrl() {} },
  '../../agent/settings-save': { assertDedicatedWhatsAppSourceRemoval() {}, assertChangedLocalTtsBaseUrl: async () => {}, normalizeWhatsAppSettingsForSave: (next: any) => next.whatsapp },
  '../../../shared/context-limit-choices': { normalizeContextLimitChoices: () => ({}) },
  './clusters/provider': { preserveManagedComputeProviders: same },
  '../../store/model-helper-defaults': { normalizeStoredHelperDefaults: same },
  '../../store/ui-preferences': { normalizeStoredUiPreferences: same },
  '../../../shared/bot-policy': { normalizeAgentPresets: same },
  './desktop-mode': { normalizeDesktopMode: same },
  '../../agent/secret-rotation': { stampSettingsSecretRotations: same },
}
const stub: any = new Proxy(function () {}, { get: (_target, prop) => (prop === 'then' ? undefined : stub), apply: () => stub })
const nodeRequire = createRequire(import.meta.url)
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? (id.startsWith('node:') ? nodeRequire(id) : stub), loaded, loaded.exports)
const deps = new Proxy({ remoteServer: stub, workspaceMutationGuard: { reserveStart: () => ({ release() {} }) }, normalizeRemoteOrchestratorDestinations: async (next: unknown) => next, aborters: new Map() }, {
  get: (target: any, prop) => (prop in target ? target[prop] : async () => {}),
})
loaded.exports.registerCoreIpc(deps)

// The renderer loaded its settings before the host was saved and the key trusted, then switched model.
await handlers.get('settings:save')!({}, { ...base, activeModel: 'model-b' })
assert.equal(saved.length, 1)
assert.equal(saved[0].activeModel, 'model-b', 'the renderer edit is saved')
assert.deepEqual(saved[0].sshHosts, [host], 'a stale renderer snapshot keeps the saved SSH host')
assert.deepEqual(saved[0].trustedSshHostKeys, [key], 'a stale renderer snapshot keeps the trusted host key')
assert.deepEqual(store.settings.sshHosts, [host])
assert.deepEqual(store.settings.trustedSshHostKeys, [key])
console.log('PASS settings:save keeps SSH hosts and trusted host keys owned by their dedicated IPC')
