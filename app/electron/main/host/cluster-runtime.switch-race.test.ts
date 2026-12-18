import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(new URL('./cluster-runtime.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
let root = '/synthetic-root/one', gate: Promise<void> | null = null
const managers: FakeManager[] = [], networks: Array<{ root: string; closed: boolean }> = [], handlers = new Map<string, Function>()
class FakeManager {
  closed = false
  running = new Map()
  constructor(readonly options: unknown, readonly root: string) { managers.push(this) }
  async close() { this.closed = true; await gate }
  async snapshot() { return { root: this.root } }
}
const modules: Record<string, unknown> = {
  '../../store': { vontraHomeDir: () => root, saveSettings: async () => {} }, '../state': { store: { settings: { providers: [] } } }, './audit': { requireSecurityRole() {} },
  './ipc': { handle: (name: string, action: Function) => handlers.set(name, action) }, './renderer-events': { sendToRenderer() {} },
  './clusters/store': { ClusterWorkspaceStore: class { async recover() {} } },
  './clusters/manager': { ClusterManager: class extends FakeManager { constructor(options: unknown) { super(options, root) } } },
  './clusters/network': { createClusterNetwork: () => { const network = { root, closed: false, async close() { network.closed = true } }; networks.push(network); return network } },
  './clusters/discovery': { createClusterDiscovery: () => ({ cancel() {}, settle: async () => {} }) }, './clusters/ssh-setup': { createClusterSshSetup: () => ({}) },
  '../../agent/managed-compute-transport': { configureManagedComputeTransport() {} },
}
const nodeRequire = createRequire(import.meta.url)
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? (id.startsWith('node:') ? nodeRequire(id) : {}), loaded, loaded.exports)
loaded.exports.registerClusterRuntime({ sshManager: {}, workspaceMutationGuard: { reserveStart: () => ({ release() {} }) }, serializeSettings: (operation: () => unknown) => operation(), bundlePath: () => '/synthetic-root/bundle' })
const workspace = () => handlers.get('cluster:workspace')!({}, undefined)
let release!: () => void

assert.deepEqual(await workspace(), { root: '/synthetic-root/one' })
gate = new Promise((resolve) => { release = resolve })
root = '/synthetic-root/two'
const first = workspace(), second = workspace()
release(); gate = null
assert.deepEqual(await Promise.all([first, second]), [{ root: '/synthetic-root/two' }, { root: '/synthetic-root/two' }], 'two calls during a profile switch share one runtime')
assert.equal(managers.length, 2, 'the new profile gets one runtime, not one per waiting call')
assert.deepEqual(networks.map((network) => network.closed), [true, false])

gate = new Promise((resolve) => { release = resolve })
const quiesced = loaded.exports.quiesceClusterWorkspace()
root = '/synthetic-root/three'
const late = workspace()
release(); gate = null
await quiesced
await late.then(() => {}, () => {})
assert.deepEqual(managers.map((manager) => manager.closed), managers.map(() => true), 'quiesce closes every runtime it finds, including one built meanwhile')
assert.deepEqual(networks.map((network) => [network.root, network.closed]), networks.map((network) => [network.root, true]), 'no runtime keeps its connections open')
console.log('PASS cluster runtime: concurrent profile switches build one runtime and quiesce closes every runtime')
