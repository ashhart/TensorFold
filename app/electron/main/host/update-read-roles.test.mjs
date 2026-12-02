import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'

const source = readFileSync(new URL('./job-control-runtime.ts', import.meta.url), 'utf8')
const begin = source.indexOf("  handle('updates:get',")
const end = source.indexOf('  async function resolveToolApproval(', begin)
assert.ok(begin >= 0 && end > begin, 'the production update-read registrations must be present')
const handlers = new Map()
let role = 'viewer', reads = 0, checks = 0
const status = { state: 'available' }
const store = Object.defineProperty({}, 'updateStatus', { get: () => { reads++; return status } })
const script = new vm.Script(source.slice(begin, end), { filename: 'production-update-read-handlers' })
script.runInNewContext({
  handle: (name, handler) => handlers.set(name, handler),
  store,
  checkForAppUpdate: async () => { checks++; return status },
  openUpdateDownload: async () => {},
  requireSecurityRole: (required, action) => {
    assert.equal(required, 'operator')
    assert.ok(action.length > 0)
    if (role === 'viewer') throw new Error('requires operator')
  },
})
for (const name of ['updates:get', 'updates:check']) {
  assert.equal(typeof handlers.get(name), 'function')
  await assert.rejects(() => handlers.get(name)(), /requires operator/, `${name} must refuse viewers`)
}
assert.equal(reads, 0, 'a denied status request must not read the status')
assert.equal(checks, 0, 'a denied check must not contact the feed')
for (role of ['operator', 'owner']) {
  assert.equal(await handlers.get('updates:get')(), status)
  assert.equal(await handlers.get('updates:check')(), status)
}
assert.equal(reads, 2)
assert.equal(checks, 2)
console.log('update-read roles: viewer denied before effects; operator and owner allowed')
