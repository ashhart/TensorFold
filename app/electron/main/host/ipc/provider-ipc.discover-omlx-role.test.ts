import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./provider-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true } }).outputText
const handlers = new Map<string, Function>(), audits: string[] = []
let role = 'viewer', discoveries = 0
const stub: any = new Proxy(function () {}, { get: (_target, key) => key === '__esModule' ? false : stub, apply: () => stub, construct: () => stub })
const imports: Record<string, unknown> = {
  '../ipc': { handle: (name: string, action: Function) => handlers.set(name, action) },
  '../audit': { auditEvent: async (kind: string) => { audits.push(kind) }, requireSecurityRole: (required: string, action: string) => { if (role !== required) throw new Error(`Current TensorFold role "${role}" cannot ${action}; requires ${required}.`) } },
  '../../../agent/local-providers': { discoverLocalProvider: async (kind: string) => { discoveries++; return { kind, found: true, baseUrl: 'http://127.0.0.1:8000/v1', models: ['synthetic'], apiKey: 'synthetic-omlx-key' } } },
  '../../../agent/security': { assertLocalProviderDiscoveryUrl: async () => {}, auditPreview: (value: unknown) => value },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? stub, loaded, loaded.exports)
loaded.exports.registerProviderIpc()
const call = (channel: string, ...args: unknown[]) => Promise.resolve().then(() => handlers.get(channel)!({}, ...args))

await assert.rejects(call('provider:discoverLocal', 'omlx'), /requires operator/)
await assert.rejects(call('provider:discoverOmlx'), /requires operator/)
assert.equal(discoveries, 0, 'a viewer cannot read the local oMLX API key')
assert.deepEqual(audits, [])
role = 'operator'
assert.equal((await call('provider:discoverOmlx')).apiKey, 'synthetic-omlx-key')
assert.equal(discoveries, 1); assert.deepEqual(audits, ['provider.discover_omlx'])
console.log('PASS provider:discoverOmlx needs the operator role, like provider:discoverLocal')
