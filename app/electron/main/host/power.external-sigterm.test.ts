// Run: node electron/main/host/power.external-sigterm.test.ts
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { mock } from 'node:test'
import ts from 'typescript'

const output = ts.transpileModule(readFileSync(fileURLToPath(new URL('./power.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
}).outputText

class FakeCaffeinate extends EventEmitter {
  signals: string[] = []
  get killed() { return this.signals.length > 0 }
  kill(signal: string) { this.signals.push(signal); return true }
}

const store = { settings: { power: { keepComputerAlive: true, lastError: null as string | null } } }
const children: FakeCaffeinate[] = []
const writes: Array<{ key: string; lastError: string | null }> = []
const imports: Record<string, unknown> = {
  'node:child_process': { spawn: () => { const child = new FakeCaffeinate(); children.push(child); return child } },
  '../state': { store },
  './persistence': { persistSettings: (key: string) => { writes.push({ key, lastError: store.settings.power.lastError }) } },
}
const power: any = {}
new Function('require', 'exports', 'process', output)((id: string) => {
  if (!(id in imports)) throw new Error(`Unexpected import ${id}`)
  return imports[id]
}, power, { platform: 'darwin' })

mock.timers.enable({ apis: ['setTimeout'] })
try {
  power.applyPowerSettings()
  assert.equal(children.length, 1)
  // Another process (killall, a cleanup tool) terminates the helper while the user still wants the Mac awake.
  children[0].emit('exit', null, 'SIGTERM')
  assert.deepEqual(writes.at(-1), { key: 'power.lastError', lastError: 'caffeinate exited: SIGTERM' }, 'an outside SIGTERM is reported')
  mock.timers.tick(2000)
  assert.equal(children.length, 2, 'an outside SIGTERM respawns the helper after the backoff')

  power.stopCaffeinate()
  power.applyPowerSettings()
  assert.equal(children.length, 3, 'turning keep-alive off and on starts a new helper')
  const savedWrites = writes.length
  children[1].emit('exit', null, 'SIGTERM')
  mock.timers.tick(2000)
  assert.equal(children.length, 3, 'the helper the app stopped is not respawned')
  assert.equal(writes.length, savedWrites, 'the helper the app stopped records no error')

  power.stopCaffeinate()
  children[2].emit('exit', null, 'SIGTERM')
  mock.timers.tick(2000)
  assert.equal(children.length, 3, 'a deliberate stop does not respawn')
  assert.equal(writes.length, savedWrites)
  console.log('PASS power: an outside SIGTERM respawns caffeinate; a helper the app stopped does not')
} finally {
  power.stopCaffeinate()
  mock.timers.reset()
}
