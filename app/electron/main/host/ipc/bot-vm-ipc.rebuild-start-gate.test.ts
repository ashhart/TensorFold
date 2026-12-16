import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(new URL('./bot-vm-ipc.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const handlers = new Map<string, Function>(), calls: string[] = []
let startable = false, leases = 0
const imports: Record<string, unknown> = {
  electron: { BrowserWindow: {}, dialog: {} },
  '../ipc': { handle: (name: string, action: Function) => handlers.set(name, action) },
  '../audit': { requireSecurityRole() {} },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', output)((name: string) => { assert.ok(name in imports, `unexpected import ${name}`); return imports[name] }, loaded, loaded.exports)
const host = new Proxy({}, { get: (_target, method: string) => async (botId: string) => { calls.push(`${method}:${botId}`); return { state: 'running' } } })
loaded.exports.registerBotVmIpc(host, {
  authorizeBot() {},
  authorizeBotStart(id: string) { if (!startable) throw new Error(`Choose a saved VM bot in this local desktop app (${id}).`) },
  cancelBotRuns(id: string) { calls.push(`cancel:${id}`) },
  reserveOperation: () => { leases++; return { release() { leases-- } } },
})
const call = (channel: string, id: string) => Promise.resolve().then(() => handlers.get(channel)!({}, id))

// Rebuild deletes the VM and provisions it again, so it needs the same start check as provision and start.
for (const channel of ['botVm:provision', 'botVm:start', 'botVm:rebuild']) {
  await assert.rejects(() => call(channel, 'synthetic_bot'), /saved VM bot/, `${channel} refuses a bot that may not start a VM`)
}
assert.deepEqual(calls, [], 'a refused rebuild neither cancels runs nor touches the VM')
assert.equal(leases, 0)

startable = true
await call('botVm:rebuild', 'synthetic_bot')
assert.deepEqual(calls, ['cancel:synthetic_bot', 'rebuild:synthetic_bot'])
calls.length = 0
startable = false
await call('botVm:stop', 'synthetic_bot')
assert.deepEqual(calls, ['cancel:synthetic_bot', 'stop:synthetic_bot'], 'stopping a VM still needs only the saved-bot check')
assert.equal(leases, 0)
console.log('PASS botVm:rebuild runs the start authorization that provision and start use')
