import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { NativeSession } from './native-session'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-native-stop-retry-')), keyFile = path.join(root, '.engine-synthetic.token')
const realTimeout = globalThis.setTimeout
let exited!: () => void
const child = Object.assign(new EventEmitter(), { pid: undefined, exitCode: null, signalCode: null })
const session: NativeSession = Object.assign(Object.create(NativeSession.prototype), { child, ended: false, stopping: null, keyFile, closed: new Promise<void>(resolve => { exited = resolve }) })
try {
  await fs.writeFile(keyFile, 'synthetic-key\n', { mode: 0o600 })
  globalThis.setTimeout = ((action: () => void, ms?: number) => realTimeout(action, Math.min(ms ?? 0, 10))) as typeof setTimeout
  await assert.rejects(session.stop(), /not physically exited/)
  assert.ok(await fs.stat(keyFile), 'An engine that may still run keeps its credential')
  Object.assign(session, { ended: true }); exited()
  await session.stop()
  await assert.rejects(fs.stat(keyFile), /ENOENT/, 'A retried stop after the exit removes the credential')
  console.log('PASS a native stop that timed out can be retried once the engine has exited')
} finally { globalThis.setTimeout = realTimeout; await fs.rm(root, { recursive: true, force: true }) }
