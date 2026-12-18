import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { createRequire } from 'node:module'

// The native QA fixture host, run as its own process from a private folder; it binds loopback only.
const require = createRequire(import.meta.url)
const jitiCli = path.join(path.dirname(require.resolve('jiti/package.json')), 'lib', 'jiti-cli.mjs')
const script = path.resolve('mobile/scripts/smoke-host.ts')
const scratch = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'tensorfold-smoke-host-')))
const actions = path.join(scratch, '.expo/native-smoke/actions.json')
const child = spawn(process.execPath, [jitiCli, script], { cwd: scratch, stdio: ['pipe', 'pipe', 'pipe'] })
let output = ''
child.stdout.on('data', chunk => { output += chunk }); child.stderr.on('data', chunk => { output += chunk })
const exited = new Promise(resolve => child.once('close', resolve))
const state = () => { try { return JSON.parse(fs.readFileSync(actions, 'utf8')) } catch { return null } }
async function until(test, message, ms = 10_000) {
  for (const end = Date.now() + ms; Date.now() < end;) { if (test()) return; await new Promise(resolve => setTimeout(resolve, 50)) }
  assert.fail(`${message}\n${output}`)
}
try {
  await until(() => output.includes('Native UI fixture ready'), 'The fixture host did not start', 60_000)
  await until(() => state()?.role === 'operator' && state()?.engineState === 'ready', 'The fixture host saved no starting state')
  child.stdin.write('viewer\nmodel-stopped\n')
  await until(() => state()?.role === 'viewer' && state()?.engineState === 'stopped', 'Two commands sent in one write must both apply')
  child.stdin.write('model-re')
  await new Promise(resolve => setTimeout(resolve, 300))
  child.stdin.write('ady\noperator\n')
  await until(() => state()?.role === 'operator' && state()?.engineState === 'ready', 'A command split across two writes must apply once complete')
} finally {
  child.kill('SIGTERM')
  setTimeout(() => child.kill('SIGKILL'), 10_000).unref()
  await exited
  fs.rmSync(scratch, { recursive: true, force: true })
}
console.log('mobile smoke host: stdin commands are read line by line')
