import assert from 'node:assert/strict'
import { mkdirSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const tmpHome = path.join(os.tmpdir(), `vontra-update-roles-${Date.now()}-${Math.random().toString(16).slice(2)}`)
mkdirSync(tmpHome, { recursive: true, mode: 0o700 })
const prevHome = process.env.VONTRA_HOME
const prevRole = process.env.VONTRA_SECURITY_ROLE
process.env.VONTRA_HOME = tmpHome

const { store } = await import('../state')
const { flushAuditEvents } = await import('./audit')
const { createJobControlRuntime } = await import('./job-control-runtime')

const handlers = new Map()
let reads = 0
let checks = 0
const status = { state: 'available' }
const prevDesc = Object.getOwnPropertyDescriptor(store, 'updateStatus')

try {
  Object.defineProperty(store, 'updateStatus', {
    configurable: true,
    enumerable: true,
    get: () => { reads++; return status },
  })
  createJobControlRuntime({
    handle: (name, handler) => { handlers.set(name, handler) },
    checkForAppUpdate: async () => { checks++; return status },
    openUpdateDownload: async () => {},
  })
  for (const name of ['updates:get', 'updates:check']) {
    assert.equal(typeof handlers.get(name), 'function', `${name} handler must be registered`)
  }
  process.env.VONTRA_SECURITY_ROLE = 'viewer'
  for (const name of ['updates:get', 'updates:check']) {
    await assert.rejects(() => handlers.get(name)(), /requires operator/, `${name} must refuse viewers`)
  }
  assert.equal(reads, 0, 'a denied status request must not read the status')
  assert.equal(checks, 0, 'a denied check must not contact the feed')
  for (const role of ['operator', 'owner']) {
    process.env.VONTRA_SECURITY_ROLE = role
    assert.equal(await handlers.get('updates:get')(), status)
    assert.equal(await handlers.get('updates:check')(), status)
  }
  assert.equal(reads, 2)
  assert.equal(checks, 2)
  await flushAuditEvents()
  console.log('update-read roles: viewer denied before effects; operator and owner allowed')
} finally {
  if (prevDesc) Object.defineProperty(store, 'updateStatus', prevDesc)
  else delete store.updateStatus
  if (prevRole === undefined) delete process.env.VONTRA_SECURITY_ROLE
  else process.env.VONTRA_SECURITY_ROLE = prevRole
  if (prevHome === undefined) delete process.env.VONTRA_HOME
  else process.env.VONTRA_HOME = prevHome
  rmSync(tmpHome, { recursive: true, force: true })
}
